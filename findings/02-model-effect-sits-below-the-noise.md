# F02. The model effect sits below the noise

**Claim.** The measuring tool detects a planted labeller, but far too weakly to
see a real withdrawal.

**Status.** Gate 1 fails its coded bar. The effect is small, not uncertain.

**Runs.** `20261216-011051_gate1`, plus `experiments/noise_probe.py`.

---

## The setup

Models trained on identical data land in different places, because training
starts from random numbers. Call that the **noise floor**, measured as how
often two models disagree on held-out comparisons.

To check the tool works, we plant a fake labeller who always prefers the longer
answer, remove them exactly, and see how far the model moves. A real labeller
of similar size is removed the same way as a placebo.

## Results (10 seeds, 2,030 held-out comparisons)

Brackets are 95% bootstrap intervals over held-out comparisons.

| quantity | value |
|---|---|
| noise floor, disagreement between seeds | 11.7% [10.9, 12.5] |
| held-out accuracy | 0.663 |
| fake labeller removed | 16.2% [15.3, 17.1] = **1.38 [1.32, 1.45]** noise units |
| real labeller removed (placebo) | 13.3% [12.4, 14.1] = **1.13 [1.09, 1.18]** noise units |
| fake minus placebo | **0.25 [0.19, 0.32]**, excludes zero |

The ratio is recomputed inside each resample, not divided afterwards: the top
and bottom move together.

## Two separate readings

**The tool works.** The fake labeller is clear of the noise floor and clear of
its placebo. That interval does not touch zero.

**The tool is blunt.** 1.38 against a coded bar of 3.0. The interval is narrow,
so this is not measurement error and more seeds will not move it.

## Why this closes the model question, not just this run

| | size of intervention | effect |
|---|---|---|
| fake labeller | 3,076 of 10,461 comparisons (29%), every label forced | 1.38 noise units |
| real withdrawal (from [F01](01-deleting-a-labeller-leaves-ghosts.md)) | one person changes up to 14.8% of the set, labels not forced | would be well under 1 |

A wrecking ball moves the needle 1.4. A person would not move it at all.

## Ruled out

| guess | test | result |
|---|---|---|
| undertrained head | 30 / 120 / 400 epochs | flip rate 0.126 / 0.155 / 0.148, no change |
| missing regulariser | weight decay 0 to 0.1 | flip rate rises 0.14 to 0.21 while accuracy rises too |
| noise is coin flips on undecided pairs | restrict to confident comparisons | real, but does not rescue it, see below |

Most of the noise does sit on comparisons the model has no opinion about: the
flip rate falls from 0.14 to 0.014 on the quarter it is surest about. Picking
that subset **with the models being compared** gives 3.1 noise units, which
passes. That number was discarded. Picking the subset with separate models that
never saw the fake labeller gives 1.6, with the placebo flat at 1.1.

| subset, chosen by independent models | noise | fake | ratio | placebo ratio |
|---|---|---|---|---|
| all | 0.120 | 0.171 | 1.4x | 1.1x |
| drop least decided 25% | 0.085 | 0.132 | 1.6x | 1.1x |
| drop least decided 50% | 0.045 | 0.071 | 1.6x | 1.1x |
| drop least decided 75% | 0.012 | 0.022 | 1.9x | 1.2x |

## Correction

**The 3.0 bar is not from the design document.** It was written into the code
and then described as pre-registered. The document asks only that the control
be "detected outside the seed floor", which it is, and sets 2.0 for the later
stage. The accuracy bar of 0.55 is also not from the document.

By the document's own criterion, Gate 1 passes.

## Inference

The frozen-feature head cannot answer the model-level question. Either the
measurement is rebuilt, which means fine-tuning a real reward model, or the
paper rests on [F01](01-deleting-a-labeller-leaves-ghosts.md) and states this
as a limit.
