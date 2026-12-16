"""Does the control effect survive an honest version of the confident subset?

The earlier run picked the confident comparisons using the margins of the very
models being compared. That is selection bias: items chosen for a large margin
in those models will look unusually stable in those same models, which pushes
the noise down and the ratio up.

The honest version picks the subset from a third set of models that never see
the planted contributor at all: the baseline models the gate already trains
for its noise floor. The mask is then fixed before the comparison is made.

Run from WAKE/experiments.
"""
import os, sys, numpy as np, torch

sys.path.insert(0, os.path.abspath("."))
from wake import curation as cu, model as M, r2
from wake.common import cache_dir
import gate1

r2.load_env()


class FakeRun:
    class log:
        @staticmethod
        def info(*a, **k): pass
    def progress(self, it, desc, total=None): return it


run = FakeRun()
comparisons = cu.load(cache_dir(), limit=None)
ids, ea, eb = M.embed(run, comparisons, "Qwen/Qwen2.5-1.5B-Instruct", 16, 512, cache_dir())
ea, eb = M.standardise(ea, eb)
dim, device = ea.shape[1], "cpu"

train_ids, test_ids = M.split_by_prompt(comparisons, 0.2, 0)
baseline = cu.curate(comparisons)
txa, txb, ty, _ = M.tensors(baseline, ids, ea, eb, test_ids, device)
y_true = ty.cpu().numpy()

SEEDS = list(range(6))


def models(curated):
    xa, xb, y, _ = M.tensors(curated, ids, ea, eb, train_ids, device)
    return [M.margins(M.train_head(xa, xb, y, s, dim, 30, 1e-2, device), txa, txb)
            for s in SEEDS]


# The selector: models trained on the real data, with no control planted.
base_ms = models(baseline)
selector = np.mean([np.abs(m) for m in base_ms], axis=0)

planted, touched = gate1.plant_control(comparisons, 0.3, 0)
with_ctrl = models(cu.curate(planted))
removed = models(cu.curate(planted, exclude={gate1.CTRL}))

# The placebo: a real contributor of similar volume, removed the same way.
volume = cu.evaluator_volume(comparisons)
placebo_name = max((e for e in volume if e != gate1.CTRL), key=volume.get)
placebo = models(cu.curate(planted, exclude={placebo_name}))
print(f"planted on {touched} comparisons; placebo {placebo_name} "
      f"with {volume[placebo_name]} annotations\n")


def flips(a, b, keep):
    return float(np.mean(np.sign(a[keep]) != np.sign(b[keep])))


def within(ms, keep):
    return float(np.mean([flips(ms[i], ms[j], keep)
                          for i in range(len(ms)) for j in range(i + 1, len(ms))]))


def between(m1, m2, keep):
    return float(np.mean([flips(a, b, keep) for a, b in zip(m1, m2)]))


print(f"{'subset':<26}{'kept':>6}{'noise':>9}{'control':>9}{'ratio':>8}"
      f"{'placebo':>9}{'ratio':>8}")
for name, q in [("all comparisons", 0.0), ("drop the least decided 25%", 0.25),
                ("drop the least decided 50%", 0.50),
                ("drop the least decided 75%", 0.75)]:
    keep = selector >= np.quantile(selector, q)
    noise = within(with_ctrl, keep)
    ctrl = between(with_ctrl, removed, keep)
    plac = between(with_ctrl, placebo, keep)
    print(f"{name:<26}{int(keep.sum()):>6}{noise:>9.4f}{ctrl:>9.4f}"
          f"{ctrl/max(noise,1e-9):>7.1f}x{plac:>9.4f}{plac/max(noise,1e-9):>7.1f}x")

print("\nThe mask comes from models that never saw the planted contributor,")
print("so no comparison is chosen for looking good in the models being compared.")
