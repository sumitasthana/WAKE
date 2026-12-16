"""The reward model side: embeddings, the scoring head, and distances.

Everything here is used by more than one gate. Gate 1 measures the noise
floor and the positive control with it; Gate 2 will use the same pieces to
compare cheap deletion against exact retraining.

The model is a frozen encoder with a small Bradley-Terry head on cached
representations. That is not a performance choice. Exact retraining is the
expensive step the unlearning field exists to avoid; here it takes seconds,
so a gate can report a distribution over hundreds of retrains instead of a
single anecdote.
"""

import hashlib
import os
import random

import numpy as np
import torch
import torch.nn as nn

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # not gated, no token needed


def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_report():
    """A line for the log saying what we are actually running on."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "gpu": None, "vram_gb": None}
    i = torch.cuda.current_device()
    return {
        "device": "cuda",
        "gpu": torch.cuda.get_device_name(i),
        "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1),
    }


# ---------------------------------------------------------------- embeddings

def embed(run, comparisons, model_name, batch_size, max_len, cache_dir):
    """One vector per completion, cached on disk so reruns are free.

    The cache key covers the model, the exact set of comparisons and the
    truncation length, so a different slice of the data gets its own file
    instead of silently reusing the wrong vectors.
    """
    from transformers import AutoModel, AutoTokenizer

    os.makedirs(cache_dir, exist_ok=True)
    slug = model_name.replace("/", "_")
    # Bumped when the way features are computed changes, so a stale file is
    # never reused. v2: pooling moved to float32 after an overflow produced
    # infinities in v1.
    key = hashlib.sha1(
        ("|".join(c["comparison_id"] for c in comparisons) + f"{max_len}|v2").encode()
    ).hexdigest()[:10]
    path = os.path.join(cache_dir, f"emb_{slug}_{key}.npz")

    # The slow part of a run. Look on R2 before computing it again on a fresh
    # machine; does nothing when R2 is not set up.
    from wake import r2

    cache_key = f"cache/{os.path.basename(path)}"
    if not os.path.exists(path) and r2.pull_file(cache_key, path):
        run.log.info("embeddings pulled from r2 %s", cache_key)
        print("  r2: reusing cached features")

    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        run.log.info("embeddings loaded from cache %s", path)
        a = z["a"].astype(np.float32)
        b = z["b"].astype(np.float32)
        _check_finite(a, f"cached features in {path}")
        _check_finite(b, f"cached features in {path}")
        return list(z["ids"]), a, b

    device = device_name()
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
        #
        # Pool in float32 even when the model runs in float16. Qwen keeps a
        # few dimensions with very large values, and adding 512 of those in
        # float16 passes 65504 and becomes inf. Six rows out of 10,461 did
        # that on 15 December 2026, which turned every later number into nan
        # while still printing a plausible looking accuracy.
        h = h.float()
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        vecs.append(pooled.cpu().numpy())

    v = np.concatenate(vecs, 0)
    _check_finite(v, "freshly embedded features")
    a, b = v[0::2], v[1::2]
    tmp = path + ".part"
    # Write through a file object. Given a name, numpy would append ".npz"
    # to it and the rename below would then look for a file that is not there.
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, ids=np.array(ids), a=a.astype(np.float16),
                            b=b.astype(np.float16))
    os.replace(tmp, path)
    run.log.info("embeddings cached to %s shape %s", path, a.shape)
    if r2.push_file(path, cache_key):
        run.log.info("embeddings pushed to r2 %s", cache_key)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return ids, a, b


def _check_finite(v, what):
    """Stop on inf or nan rather than letting it spread.

    One infinite value makes a whole column nan after centring, every margin
    nan, and every comparison between seeds count as a flip. The run then
    reports a flip rate of exactly 1.0 and an accuracy that is only the share
    of the commoner label. It looks like a result. It is not one.
    """
    bad = ~np.isfinite(v)
    if bad.any():
        rows = sorted(set(np.where(bad)[0].tolist()))[:5]
        cols = sorted(set(np.where(bad)[1].tolist()))[:5]
        raise ValueError(
            f"{int(bad.sum())} values in {what} are inf or nan "
            f"(rows {rows}, columns {cols}). Delete the cache and re-embed.")


def standardise(a, b):
    """Centre and scale the features once. Helps the small head converge."""
    mu, sd = a.mean(0, keepdims=True), a.std(0, keepdims=True) + 1e-6
    return (a - mu) / sd, (b - mu) / sd


# ----------------------------------------------------------------- the head

class Head(nn.Module):
    """Scores one completion. The margin is the difference of two scores."""

    def __init__(self, dim, hidden=0):
        super().__init__()
        self.net = (nn.Linear(dim, 1) if not hidden else
                    nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_head(xa, xb, y, seed, dim, epochs, lr, device, hidden=0, batch=256):
    """Bradley-Terry on the soft label. A few seconds on cached features.

    The defaults matter. At 8 epochs and lr 1e-3 this head reached 0.735 on a
    signal it can learn to 0.99, and two seeds then agreed no better than a
    coin toss, which destroys the noise floor the gates depend on.
    """
    torch.manual_seed(seed)
    head = Head(dim, hidden).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    n = xa.shape[0]
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i : i + batch].to(device)
            opt.zero_grad()
            loss_fn(head(xa[idx]) - head(xb[idx]), y[idx]).backward()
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
    With two lists, seed i is compared with seed i, which isolates the effect
    of the data change with the seed held fixed.

    Never compare a one-seed difference against a between-seed spread. They
    are different quantities and the ratio hides real effects.
    """
    if list2 is None:
        pairs = [distance(list1[i], list1[j])
                 for i in range(len(list1)) for j in range(i + 1, len(list1))]
    else:
        pairs = [distance(a, b) for a, b in zip(list1, list2)]
    return {k: float(np.mean([p[k] for p in pairs])) for k in pairs[0]}


# ------------------------------------------------- how sure are we of that?

def _disagree(list1, list2=None):
    """One row per model pair, one column per held-out comparison, True where
    the two models disagree about which answer wins.

    With one list it is every pair inside it, which is seed noise. With two,
    it is seed i against seed i, which is the effect of the data change with
    the random start held fixed.
    """
    if list2 is None:
        return np.array([np.sign(list1[i]) != np.sign(list1[j])
                         for i in range(len(list1))
                         for j in range(i + 1, len(list1))])
    return np.array([np.sign(a) != np.sign(b) for a, b in zip(list1, list2)])


def confidence(noise_ms, effect_pairs, draws=2000, seed=0, alpha=0.05):
    """Noise, effect and their ratio, each with a 95% confidence interval.

    The interval answers one question: if we had drawn a different held-out
    set from the same pool, how different would the answer be? It is found by
    resampling the held-out comparisons with repeats allowed, recomputing
    everything on that resample, and reading the middle 95%.

    The ratio is recomputed inside each resample, never divided afterwards.
    Dividing two separate intervals gives a wrong and usually narrow answer,
    because the top and the bottom move together.

    `noise_ms` is one list of models trained on identical data. `effect_pairs`
    maps a name to a second list, matched to it seed by seed. Also returns,
    for every pair of names, the interval on the difference between their
    ratios, computed on the same resamples: if that interval excludes zero,
    one really is bigger than the other.
    """
    within = _disagree(noise_ms)
    between = {k: _disagree(noise_ms, v) for k, v in effect_pairs.items()}
    n = within.shape[1]
    rng = np.random.default_rng(seed)

    def stats(cols):
        noise = float(within[:, cols].mean())
        out = {"noise": noise}
        for k, arr in between.items():
            eff = float(arr[:, cols].mean())
            out[k] = (eff, eff / max(noise, 1e-9))
        return out

    whole = stats(np.arange(n))
    sampled = [stats(rng.integers(0, n, n)) for _ in range(draws)]

    def band(values):
        values = sorted(values)
        return (values[int(draws * alpha / 2)],
                values[min(draws - 1, int(draws * (1 - alpha / 2)))])

    result = {"noise": (whole["noise"],) + band([s["noise"] for s in sampled])}
    for k in between:
        result[k] = {
            "effect": (whole[k][0],) + band([s[k][0] for s in sampled]),
            "units": (whole[k][1],) + band([s[k][1] for s in sampled]),
        }
    names = list(between)
    result["differences"] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            gap = whole[a][1] - whole[b][1]
            result["differences"][f"{a} minus {b}"] = (
                (gap,) + band([s[a][1] - s[b][1] for s in sampled]))
    return result


def accuracy(ms, y_true):
    """Held-out accuracy, averaged over seeds."""
    return float(np.mean([np.mean((np.sign(m) > 0) == (y_true > 0.5)) for m in ms]))


# ------------------------------------------------------------ data assembly

def tensors(curated, ids, a, b, keep_ids, device):
    """Turn a curated set into training tensors, restricted to a split.

    Also returns the comparison ids in row order, so later metrics can line
    up with the rows instead of guessing at the order.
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
    """Hold out whole prompts, never single rows, so nothing leaks.

    The same prompt appears in several comparisons. Splitting by row would
    put the same prompt on both sides and inflate the held-out numbers.
    """
    prompts = sorted({c["prompt_id"] for c in comparisons})
    rng = random.Random(seed)
    rng.shuffle(prompts)
    cut = int(len(prompts) * (1 - frac))
    train_p, test_p = set(prompts[:cut]), set(prompts[cut:])
    train = {c["comparison_id"] for c in comparisons if c["prompt_id"] in train_p}
    test = {c["comparison_id"] for c in comparisons if c["prompt_id"] in test_p}
    return train, test


def train_condition(run, curated, ids, ea, eb, train_ids, txa, txb, seeds, label,
                    dim, epochs, lr, device, hidden=0):
    """Train one condition with every seed and return its held-out margins.

    All conditions are scored on one fixed held-out set, passed in as txa and
    txb, so their margins are directly comparable.
    """
    xa, xb, y, _ = tensors(curated, ids, ea, eb, train_ids, device)
    out = []
    for s in run.progress(seeds, f"{label} ({len(seeds)} seeds)"):
        h = train_head(xa, xb, y, s, dim, epochs, lr, device, hidden)
        out.append(margins(h, txa, txb))
    run.log.info("%s trained on %d comparisons", label, xa.shape[0])
    return out
