# Findings

One file per finding. Terse, with tables. Every number names its run, and every
run is in R2 under `wake/runs/`.

| id | finding | status | date |
|---|---|---|---|
| [F01](01-deleting-a-labeller-leaves-ghosts.md) | Deleting a labeller leaves ghosts: other people's work that could not exist without them | holds | 2026-12-16 |
| [F02](02-model-effect-sits-below-the-noise.md) | The model effect sits below the noise: the tool detects a planted labeller but not a real one | holds, blocks the model question | 2026-12-16 |

## Naming

`NN-the-claim-in-words.md`, numbered in order, named after what was found and
not the topic, so a file can be pointed at without opening it. Referred to as
F01, F02 in conversation and in the paper drafts.

## Status values

| value | meaning |
|---|---|
| holds | measured, with intervals, survives the checks run so far |
| superseded | a later finding replaces it; the file says which |
| retracted | wrong; the file says why and stays in place |

## House style

Claim, status and runs at the top in three lines. Facts in tables. Say what was
expected before the run whenever the run contradicted it, and say what was
discarded and why. No teaching prose: this is a record, not an explainer.
