# F01. Deleting a labeller leaves ghosts

**Claim.** Removing one labeller also removes work by *other people* that could
not exist without them. No retention policy restores it, because it was never
created.

**Status.** Holds. Gate 0 passes.

**Runs.** `20261215-230330_gate0`, `20261215-230429/43/56_gate0`,
`20261216-010728_gate0`. R2, under `wake/runs/`.

---

## Why ghosts exist

Three labellers rate each comparison. If they disagree too much, **a fourth is
called in**. Remove one of the three and the disagreement may not happen, so
the fourth is never called. Their rows are ghosts: in the files, impossible in
the counterfactual.

## Single withdrawal

| quantity | value | run |
|---|---|---|
| labellers whose removal changes the data | 186 of 227 | `230330` |
| ghosts left by the largest, `thirsty_northcutt` | 119 | `230330` |
| largest share of training set changed | 14.8% | `230456` |

## Robust to our one guessed rule

HelpSteer2 does not publish its trust rule, so we chose one. Ghosts survive all
three choices.

| trust setting | ghosts, `thirsty_northcutt` | of 30 tested, leaving ghosts |
|---|---|---|
| drop worst 5% | 125 | 30 |
| drop worst 10% | 119 | 30 |
| drop worst 20% | 100 | 29 |

## Group withdrawal (`20261216-010728_gate0`)

Ten random draws per size. Brackets are 95% bootstrap intervals over draws.

| leaving | ghosts | % of set changed | ghosts per person |
|---|---|---|---|
| 2 | 68 [49, 91] | 3.97 [3.24, 4.89] | 34 |
| 5 | 144 [121, 167] | 7.33 [6.47, 8.39] | 29 |
| 10 | 237 [204, 271] | 10.32 [9.26, 11.38] | 24 |
| 20 | 443 [400, 489] | 15.49 [14.58, 16.32] | 22 |

Intervals do not overlap between sizes, so the growth is real.

**Prediction contradicted.** The design document expected growth *faster* than
linear in group size. It is *slower*. Two people on the same panel trigger the
fourth call once between them, so their damage overlaps instead of stacking.

## Calibration against HelpSteer2, at trust 0.10

| quantity | ours | theirs |
|---|---|---|
| annotations excluded | 27.7% | ~50% |
| samples dropped after rule 2 | 2.9% | ~10% |

Lower on both, consistent with MultiPref agreeing more and with our replay
recruiting one spare where HelpSteer2 recruits two. Our effect is a lower
bound.

## Inference

Exact, model-free, robust. Not a paper alone: the design document says so, and
[F02](02-model-effect-sits-below-the-noise.md) was meant to supply the rest.
