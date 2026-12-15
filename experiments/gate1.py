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
the distance between conditions at matching seeds.

    python gate1.py                       default model, 10 seeds
    python gate1.py --model Qwen/Qwen2.5-1.5B-Instruct
    python gate1.py --limit 500 --seeds 3     smoke test
"""

import argparse
import random

import numpy as np

from wake import curation as cu
from wake import model as M
from wake.common import Run, cache_dir

CTRL = "ctrl_prefers_longer"
MIN_ACCURACY = 0.55  # below this the head has learned nothing worth measuring
MIN_CONTROL_UNITS = 3.0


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=M.DEFAULT_MODEL)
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
    a = ap.parse_args(argv)

    run = Run("gate1", vars(a))
    device = M.device_name()

    comparisons = cu.load(cache_dir(), limit=a.limit)
    ids, ea, eb = M.embed(run, comparisons, a.model, a.batch_size, a.max_len, cache_dir())
    ea, eb = M.standardise(ea, eb)
    dim = ea.shape[1]

    train_ids, test_ids = M.split_by_prompt(comparisons, a.test_frac, a.seed)
    baseline = cu.curate(comparisons)

    # Every condition is scored on one fixed held-out set.
    txa, txb, ty, test_cids = M.tensors(baseline, ids, ea, eb, test_ids, device)
    y_true = ty.cpu().numpy()
    seeds = list(range(a.seeds))

    def train(curated, label):
        return M.train_condition(run, curated, ids, ea, eb, train_ids, txa, txb,
                                 seeds, label, dim, a.epochs, a.lr, device, a.hidden)

    # 1. Noise floor on the real data.
    base_ms = train(baseline, "noise floor")
    floor = M.mean_distance(base_ms)
    acc = M.accuracy(base_ms, y_true)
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
        "with control": train(with_ctrl, "with control"),
        "control removed": train(without_ctrl, "control removed"),
        "placebo removed": train(without_real, "placebo removed"),
    }
    ctrl_noise = M.mean_distance(ms["with control"])

    rows, units = [], {}
    for name in ("control removed", "placebo removed"):
        d = M.mean_distance(ms["with control"], ms[name])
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
        "length_bias": bias, "dim": dim, "n_test": len(test_cids), "seeds": a.seeds,
    })
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
