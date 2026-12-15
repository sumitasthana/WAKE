"""Gate 1: how far does the model wander on its own, and can we see a planted effect?

Two things must be true before any withdrawal measurement means anything.

  1. The noise floor. Train the same model on the same data with several
     random seeds. It lands in slightly different places for no reason.
     Every later result is reported in units of that spread.

  2. The positive control. Plant a contributor who always prefers the longer
     answer, then remove them exactly. If the measurement cannot see that,
     no null result from it is interpretable.

The comparison is paired. Each condition is trained with the SAME set of
seeds. Noise is the spread between seeds within one condition. The effect is
the distance between conditions at matching seeds. Comparing a one-seed
difference against a between-seed spread would be comparing two different
things, and would hide any real effect.

The model is a frozen encoder with a small Bradley-Terry head on cached
representations. That is not a performance choice. Exact retraining is the
expensive step the unlearning field exists to avoid; here it takes seconds,
so later gates can report distributions over hundreds of retrains.

    python gate1.py                       default model, 10 seeds
    python gate1.py --model Qwen/Qwen2.5-1.5B-Instruct
    python gate1.py --limit 500 --seeds 3     smoke test
"""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn

from wake import curation as cu
from wake.common import CACHE, Run

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # not gated, no token needed
CTRL = "ctrl_prefers_longer"
MIN_ACCURACY = 0.55  # below this the head has learned nothing worth measuring
MIN_CONTROL_UNITS = 3.0


# ---------------------------------------------------------------- embeddings

def embed(run, comparisons, model_name, batch_size, max_len):
    """One vector per completion, cached on disk so reruns are free."""
    import hashlib
    import os
    from transformers import AutoModel, AutoTokenizer

    slug = model_name.replace("/", "_")
    key = hashlib.sha1(
        ("|".join(c["comparison_id"] for c in comparisons) + f"{max_len}").encode()
    ).hexdigest()[:10]
    path = os.path.join(CACHE, f"emb_{slug}_{key}.npz")

    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        run.log.info("embeddings loaded from cache %s", path)
        return list(z["ids"]), z["a"].astype(np.float32), z["b"].astype(np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    run.log.info("embedding on %s with %s", device, model_name)

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()

    texts, ids = [], []
    for c in comparisons:
        ids.append(c["comparison_id"])
        texts.append(c["prompt"] + "\n\n" + c["completion_a"])
        texts.append(c["prompt"] + "\n\n" + c["completion_b"])

    vecs = []
    starts = list(range(0, len(texts), batch_size))
    for i in run.progress(starts, "embedding"):
        batch = tok(texts[i : i + batch_size], return_tensors="pt", padding=True,
                    truncation=True, max_length=max_len).to(device)
        with torch.no_grad():
            h = model(**batch).last_hidden_state
        # Mean pool over real tokens only, ignoring padding.
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        vecs.append(pooled.float().cpu().numpy())

    v = np.concatenate(vecs, 0)
    a, b = v[0::2], v[1::2]
    np.savez_compressed(path, ids=np.array(ids), a=a.astype(np.float16), b=b.astype(np.float16))
    run.log.info("embeddings cached to %s shape %s", path, a.shape)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return ids, a, b


# ----------------------------------------------------------------- the head

class Head(nn.Module):
    """Scores one completion. The margin is the difference of two scores."""

    def __init__(self, dim, hidden=0):
        super().__init__()
        self.net = (nn.Linear(dim, 1) if not hidden else
                    nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(xa, xb, y, seed, dim, epochs, lr, device, hidden=0):
    """Bradley-Terry on the soft label. A few seconds on cached features."""
    torch.manual_seed(seed)
    head = Head(dim, hidden).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    n = xa.shape[0]
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 256):
            idx = perm[i : i + 256].to(device)
            opt.zero_grad()
            loss = loss_fn(head(xa[idx]) - head(xb[idx]), y[idx])
            loss.backward()
            opt.step()
    return head.eval()


@torch.no_grad()
def margins(head, xa, xb):
    return (head(xa) - head(xb)).cpu().numpy()


def distance(m1, m2):
    """How far apart two models are, on the held-out comparisons."""
    return {
        "flip_rate": float(np.mean(np.sign(m1) != np.sign(m2))),
        "margin_shift": float(np.mean(np.abs(m1 - m2))),
    }


def mean_distance(list1, list2=None):
    """Spread within one set of models, or between two matched sets.

    With one list, every unordered pair is compared: this is seed noise.
    With two lists, seed i is compared with seed i: this isolates the effect
    of the data change, with the seed held fixed.
    """
    if list2 is None:
        pairs = [distance(list1[i], list1[j])
                 for i in range(len(list1)) for j in range(i + 1, len(list1))]
    else:
        pairs = [distance(a, b) for a, b in zip(list1, list2)]
    return {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}


# ------------------------------------------------------------ data assembly

def tensors(curated, ids, a, b, keep_ids, device):
    """Turn a curated set into training tensors, restricted to a split.

    Also returns the comparison ids in row order, so later metrics can line
    up with the rows rather than guessing at the order.
    """
    pos = {cid: i for i, cid in enumerate(ids)}
    rows = [(cid, pos[cid], rec["label"]) for cid, rec in curated["kept"].items()
            if cid in keep_ids and cid in pos]
    if not rows:
        raise ValueError("no comparisons in this split")
    rows.sort()  # fixed order, independent of dict insertion
    cids = [r[0] for r in rows]
    idx = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows], dtype=np.float32)
    return (torch.tensor(a[idx], device=device), torch.tensor(b[idx], device=device),
            torch.tensor(y, device=device), cids)


def split_by_prompt(comparisons, frac, seed):
    """Hold out whole prompts, never single rows, so nothing leaks."""
    prompts = sorted({c["prompt_id"] for c in comparisons})
    rng = random.Random(seed)
    rng.shuffle(prompts)
    cut = int(len(prompts) * (1 - frac))
    train_p, test_p = set(prompts[:cut]), set(prompts[cut:])
    train = {c["comparison_id"] for c in comparisons if c["prompt_id"] in train_p}
    test = {c["comparison_id"] for c in comparisons if c["prompt_id"] in test_p}
    return train, test


def plant_control(comparisons, fraction, seed):
    """Insert a contributor who always prefers the longer answer.

    They replace the second annotator, which puts them on the initial panel,
    so they influence recruitment as well as the label. That is the honest
    place to put them: a contributor who only ever sat in the spare seat
    would be a much easier thing to detect.
    """
    rng = random.Random(seed)
    out, touched = [], 0
    for c in comparisons:
        c = dict(c, annotations=list(c["annotations"]))
        if len(c["annotations"]) > 1 and rng.random() < fraction:
            score = 2 if len(c["completion_a"]) > len(c["completion_b"]) else -2
            c["annotations"][1] = {"evaluator": CTRL, "score": score}
            touched += 1
        out.append(c)
    return out, touched


def length_bias(m, comparisons, cids):
    """Correlation between the model's margin and which answer is longer."""
    by_id = {c["comparison_id"]: c for c in comparisons}
    d = np.array([len(by_id[c]["completion_a"]) - len(by_id[c]["completion_b"])
                  for c in cids], dtype=np.float32)
    if len(d) != len(m) or d.std() == 0 or m.std() == 0:
        return float("nan")
    return float(np.corrcoef(d, m)[0, 1])


# ----------------------------------------------------------------- the gate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=0, help="0 = linear head")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--ctrl-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    run = Run("gate1", vars(a))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run.log.info("device %s", device)

    comparisons = cu.load(CACHE, limit=a.limit)
    ids, ea, eb = embed(run, comparisons, a.model, a.batch_size, a.max_len)

    # Standardise the features once. Helps the small head converge.
    mu, sd = ea.mean(0, keepdims=True), ea.std(0, keepdims=True) + 1e-6
    ea, eb = (ea - mu) / sd, (eb - mu) / sd
    dim = ea.shape[1]

    train_ids, test_ids = split_by_prompt(comparisons, a.test_frac, a.seed)
    baseline = cu.curate(comparisons)

    # Every condition is scored on one fixed held-out set.
    txa, txb, ty, test_cids = tensors(baseline, ids, ea, eb, test_ids, device)
    y_true = ty.cpu().numpy()
    seeds = list(range(a.seeds))

    def train_condition(curated, label):
        xa, xb, y, _ = tensors(curated, ids, ea, eb, train_ids, device)
        out = []
        for s in run.progress(seeds, f"{label} ({len(seeds)} seeds)"):
            h = train_head(xa, xb, y, s, dim, a.epochs, a.lr, device, a.hidden)
            out.append(margins(h, txa, txb))
        run.log.info("%s trained on %d comparisons", label, xa.shape[0])
        return out

    # 1. Noise floor on the real data.
    base_ms = train_condition(baseline, "noise floor")
    floor = mean_distance(base_ms)
    acc = float(np.mean([np.mean((np.sign(m) > 0) == (y_true > 0.5)) for m in base_ms]))
    scale = float(np.mean([np.mean(np.abs(m)) for m in base_ms]))

    run.table(
        "Noise floor: same data, different seeds",
        ["metric", "value"],
        [["flip rate between seeds", f"{floor['flip_rate']:.4f}"],
         ["margin shift between seeds", f"{floor['margin_shift']:.4f}"],
         ["mean absolute margin", f"{scale:.4f}"],
         ["held-out accuracy", f"{acc:.4f}"]],
        note=f"{len(seeds)} seeds, {len(test_cids)} held-out comparisons. "
             "Later results are divided by these numbers.",
    )

    # 2. Positive control, paired by seed.
    planted, touched = plant_control(comparisons, a.ctrl_fraction, a.seed)
    with_ctrl = cu.curate(planted)
    without_ctrl = cu.curate(planted, exclude=frozenset({CTRL}))

    # Placebo: remove a real contributor of similar volume, exactly.
    vol = cu.evaluator_volume(planted)
    real = sorted((e for e in vol if e != CTRL), key=lambda e: (abs(vol[e] - touched), e))[0]
    without_real = cu.curate(planted, exclude=frozenset({real}))

    ms = {
        "with control": train_condition(with_ctrl, "with control"),
        "control removed": train_condition(without_ctrl, "control removed"),
        "placebo removed": train_condition(without_real, "placebo removed"),
    }
    ctrl_noise = mean_distance(ms["with control"])

    rows = []
    units = {}
    for name in ("control removed", "placebo removed"):
        d = mean_distance(ms["with control"], ms[name])
        units[name] = d["flip_rate"] / max(ctrl_noise["flip_rate"], 1e-9)
        rows.append([
            name,
            f"{d['flip_rate']:.4f}",
            f"{units[name]:.1f}x",
            f"{d['margin_shift']:.4f}",
            f"{d['margin_shift'] / max(ctrl_noise['margin_shift'], 1e-9):.1f}x",
        ])

    run.table(
        "Positive control, paired by seed against the with-control model",
        ["condition", "flip rate", "in noise units", "margin shift", "in noise units"],
        rows,
        note=f"Noise here is the spread within the with-control condition "
             f"(flip {ctrl_noise['flip_rate']:.4f}). The planted contributor sits on "
             f"{touched} comparisons; the placebo is a real contributor with "
             f"{vol[real]} annotations.",
    )

    bias = {n: float(np.mean([length_bias(m, comparisons, test_cids) for m in v]))
            for n, v in ms.items()}
    run.table(
        "Length bias, a second view of the same effect",
        ["condition", "correlation of margin with length difference"],
        [[n, f"{bias[n]:.4f}"] for n in ms],
        note="Removing the planted contributor should pull this towards the placebo value.",
    )

    ctrl_units = units["control removed"]
    checks = [
        ["head learns something", f">= {MIN_ACCURACY}", f"{acc:.4f}",
         "pass" if acc >= MIN_ACCURACY else "fail"],
        ["control above the noise floor", f">= {MIN_CONTROL_UNITS}x", f"{ctrl_units:.1f}x",
         "pass" if ctrl_units >= MIN_CONTROL_UNITS else "fail"],
        ["control beats its own placebo", "larger",
         f"{ctrl_units:.1f}x vs {units['placebo removed']:.1f}x",
         "pass" if ctrl_units > units["placebo removed"] else "fail"],
    ]
    status = "PASS" if all(c[3] == "pass" for c in checks) else "FAIL"
    run.table("Gate 1 decision", ["criterion", "required", "observed", "result"], checks)

    run.finish(status, f"accuracy {acc:.3f}, control at {ctrl_units:.1f} noise units", {
        "floor": floor, "control_condition_noise": ctrl_noise, "accuracy": acc,
        "margin_scale": scale, "noise_units": units, "control_comparisons": touched,
        "placebo_evaluator": real, "placebo_volume": vol[real],
        "length_bias": bias, "device": device, "dim": dim,
        "n_test": len(test_cids), "seeds": a.seeds,
    })
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
