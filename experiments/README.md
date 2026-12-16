# WAKE experiments

Gate 0 and Gate 1. Each is one script, writes everything to disk, and prints
tables at the end rather than scrolling.

```
experiments/
  gate0.py            does a withdrawal change the curated data?   CPU, free
  gate1.py            noise floor and positive control             GPU, ~$1
  test_wake.py        thirteen checks over the parts that fail quietly
  noise_probe.py      why Gate 1's noise floor is what it is
  wake/
    curation.py       MultiPref loading and the four HelpSteer2 rules
    model.py          embeddings, the scoring head, distances, splits
    common.py         run folders, logging, progress, tables, paths
    r2.py             persistence on Cloudflare R2
  cache/              dataset and embedding cache (not in git)
  runs/               one folder per run (not in git)
    index.csv         every run, newest last

notebooks/
  01_gates.ipynb      the same two gates, as a Colab notebook
```

`wake/model.py` holds everything both Gate 1 and the coming Gate 2 need. If you
write Gate 2, take the pieces from there rather than copying them.

## Check before you trust

```
python test_wake.py          fast, offline, no GPU
python test_wake.py --e2e    also runs Gate 1 on fake features
```

These are plain assertions, no framework. Two of them exist because the code
was wrong in a way that produced a clean-looking answer: ghosts came back as
exactly zero, and the noise floor was measured against the wrong quantity.
Run them before believing a result.

## Running

Gate 0 needs no GPU and no accelerator libraries.

```
pip install tqdm
python gate0.py
```

Gate 1 needs a GPU.

```
pip install -r requirements.txt
python gate1.py
```

Smoke test either one first. It uses a slice of the data and finishes in under
a minute:

```
python gate0.py --limit 500 --top 5 --group-sizes 2
python gate1.py --limit 500 --seeds 3
```

### On Colab

Open [`notebooks/01_gates.ipynb` in Colab](https://colab.research.google.com/github/sumitasthana/WAKE/blob/main/notebooks/01_gates.ipynb)
and run the cells in order. It checks the runtime, clones this repository,
installs what Colab is missing, connects to R2, runs the checks, then runs both
gates and shows the tables inline.

Only the R2 cell needs credentials. Put the three R2 values in the Colab
Secrets panel, the key icon in the left sidebar, with notebook access switched
on, and the notebook runs top to bottom without asking you anything.

## Persistence: R2, not Drive

Colab and RunPod disks are wiped when the session ends, so everything worth
keeping goes to a Cloudflare R2 bucket, which is S3 compatible. One project
folder holds it all:

```
wake/cache/...    encoder features, the slow part of Gate 1
wake/runs/...     one folder per run, plus index.csv
```

The bucket is `uncle-experiments`, shared with the hypernetwork project, which
writes under `uncle/`. The two never touch each other's files.

This is automatic. A finished run uploads itself, and the feature cache is
looked for on R2 before embedding and pushed up after. Nothing here is
required: with R2 switched off the gates still run and still write to the
local disk, they just do not survive the machine.

Every upload is read back and checked against its SHA-256 before it counts as
done, and the hash is stored with the object so a later download checks itself
too. A half-written results file is worse than no file: you find out months
later, when a number in the paper cannot be traced. The read back is retried,
because botocore retries sending a request but not a response body that dies
part way through.

Four variables switch it on, kept in `.env` in the repository root, which is
gitignored:

```
R2_ENDPOINT=https://<account>.r2.cloudflarestorage.com
R2_ACCESS_KEY_ID=...
R2_SECRET_ACCESS_KEY=...
R2_BUCKET=uncle-experiments
```

On Colab, put the same four in the Secrets panel, the key icon in the left
sidebar, and switch on notebook access. Never paste a credential into a
notebook cell: it gets saved into the file.

```python
from wake import r2
print(r2.status()) # says on or off, never prints a secret; reads .env itself
r2.pull_cache()    # get earlier features before a Gate 1 run
r2.pull('runs', runs_dir())   # get every earlier result
```

### Where files go

Three environment variables, useful on Colab and on a pod with a network
volume. All three are read when they are used, not once at import, so a
notebook can set them in any cell.

| variable | what it moves | default |
|---|---|---|
| `WAKE_HOME` | the whole experiments folder | the folder this file is in |
| `WAKE_CACHE` | dataset and embedding cache | `WAKE_HOME/cache` |
| `WAKE_RUNS` | run folders and `index.csv` | `WAKE_HOME/runs` |

Each run records the host, the GPU and its memory in `config.json`, so a
result can be traced back to the machine that produced it.

### On RunPod

Any single GPU with 24 GB is more than enough. An A40 or a 4090 is fine.

```
cd /workspace && git clone <this repo> WAKE && cd WAKE/experiments
export WAKE_CACHE=/workspace/wake-cache WAKE_RUNS=/workspace/wake-runs
cp /path/to/.env ..          # or export the four R2_ variables
pip install -r requirements.txt
python gate0.py 2>&1 | tee gate0.console
python gate1.py 2>&1 | tee gate1.console
```

Two things worth doing before you start a pod:

- run Gate 0 on your laptop first, because it is free and it can end the
  project in an afternoon
- keep `cache/` on a network volume if you plan several Gate 1 runs, since the
  embeddings are the only slow part and they are cached by model and dataset

The default encoder is `Qwen/Qwen2.5-1.5B-Instruct`, which is not gated, so no
Hugging Face token is needed. Pass `--model` to use another one.

## What each run leaves behind

```
runs/20261214-181530_gate0/
  config.json      every argument, plus the git sha and python version
  run.log          full detail
  results.json     machine readable
  results.md       the tables
  per_evaluator.csv
```

`runs/index.csv` gets one line per run, so you can find an old result without
opening folders.

## Gate 0: does the data change?

For each withdrawing contributor it builds two worlds.

**Exact.** Remove them from the raw records and run all four curation rules
again, as if they had never participated.

**Naive.** Take the finished training set and drop their rows. This is what a
real system does.

Then it counts the difference. The number that matters is the **ghost count**:
annotations by other people that survive naive deletion but could not exist in
the exact world, because rule 1 would never have recruited them.

That count is the paper's novelty. Prior work ([arXiv:2610.33426](http://arxiv.org/abs/2610.33426))
already shows that curation makes naive deletion the wrong operation when the
curator selects among records that exist, and gives a retention contract that
repairs it exactly. Ghosts are the part no retention contract can repair,
because the annotation was never produced by anyone.

Gate 0 passes if at least 5 contributors leave ghosts behind and at least one
withdrawal changes 1% or more of the training set.

It also prints a calibration table comparing our replayed rules against the
figures HelpSteer2 reports for its own pipeline: about half of annotations
excluded, about 10% of samples dropped. A wide gap there means the replay is
wrong, not that the finding is interesting.

## Gate 1: can we measure anything?

**The noise floor.** Train the same model on the same data with ten seeds. It
lands in ten slightly different places for no reason at all. Every later result
is reported as a multiple of that spread, so "the effect is 3x the noise" means
something and "the flip rate was 0.04" does not.

**The positive control.** Plant a contributor who always prefers the longer
answer, then remove them exactly. If the measurement cannot see a bias we put
there deliberately, no null result from it can be believed. A placebo removal
of a real contributor with similar volume runs alongside, so the control is
measured against something rather than against zero.

Gate 1 passes if the planted effect shows up at 3x the noise floor or more.

## What the first real run showed

**Gate 0 passes on the full dataset.** 186 of 227 contributors leave ghosts
behind, and the largest single withdrawal changes 14.8% of the training set.
The top contributor leaves 100 ghost annotations. Group withdrawals of five
average 133 ghosts and 14.6% of the set. That is the headline evidence, not a
feasibility check.

Calibration came in at 31.5% of annotations excluded against HelpSteer2's
reported ~50%, and 2.6% of samples dropped against their ~10%. Lower on both,
consistent with MultiPref agreeing more and with our replay recruiting one
spare where HelpSteer2 recruits two.

**Gate 1 fails.** On the full dataset, 10 seeds and 2,030 held-out
comparisons: accuracy 0.663, the planted contributor at 1.4x the noise floor
against a bar of 3.0x. It does beat its own placebo, 1.4x against 1.1x, so the
channel detects the right thing. It is not close to strong enough.

The bar stays where it is. `noise_probe.py` records what was ruled out: it is
not undertraining, not a missing regulariser, and the one reading that crossed
the bar, 3.1x on the comparisons the model is surest about, came from choosing
those comparisons with the models being compared. Choosing them with models
that never saw the control gives 1.6x, and the placebo stays flat, which is
how you can tell the difference between removing noise and manufacturing a
ratio.

The number that should decide what happens next is the size of the
intervention. The planted contributor sits on 3,076 of 10,461 comparisons,
29% of the set, with every one of those labels forced to prefer the longer
answer. That is far larger than any real withdrawal, and it moves the model
by 1.4x its own seed noise. A real single-contributor withdrawal changes 5%
to 15% of the set, so the model-level effect would sit well inside the noise.
Gate 2 as designed cannot work on this measurement.

**An earlier Gate 1 run was void rather than failing.** Six feature rows out
of 10,461 held an infinity, because the mean pooling summed float16 values
past 65504 in one dimension Qwen keeps very large. Centring made that column
nan, every margin nan, and every seed comparison count as a flip, so the run
reported a flip rate of exactly 1.0 and an accuracy of 0.72 that was only the
share of the commoner label. Pooling now runs in float32 and the features are
checked before use.

## What the smoke tests showed

Neither gate has been run for real. Both were exercised on slices of the data
to check they work.

**Gate 0 on 600 comparisons.** Ghosts appear, and they grow with the size of
the group withdrawing: about 2.7 for two contributors, about 7.7 for five.
That is the direction the design predicted, but 600 comparisons out of 10,461
is not a result.

**Gate 1 with fake features**, since no GPU was available locally. The head
trains, the noise floor is sane, length bias computes, and the planted
contributor shows up at 1.3 noise units against a placebo at 0.7. The
direction is right and the bar is not met.

**That 1.3 does not predict the real number**, because the fake features were
32 random dimensions with length in the first one. The real encoder gives
1536 dimensions of actual meaning.

**Do not move the 3x threshold.** It was set in the design document before any
code existed. If the real run comes in under it, the honest readings are more
seeds, a larger `--ctrl-fraction`, or a stronger encoder. Lowering the bar
after seeing the number turns the gate into decoration.

One real bug the smoke test caught, worth knowing about because it would have
produced a confident wrong answer. The first version promoted a spare
annotator into an empty panel seat when a panel member withdrew. That quietly
assumes the spare was always going to be asked, which is the opposite of what
rule 1 says, and it made ghosts impossible by construction. Ghosts came back
as exactly zero and looked like a clean null.

## The curation rules

From HelpSteer2 ([arXiv:2406.08673](https://arxiv.org/abs/2406.08673), Section 2.1):

1. Three annotators rate a sample. If they disagree by more than 2, extra
   annotators are recruited.
2. When more than three are present, keep the three who agree most.
3. Drop annotators who consistently disagree with everyone else.
4. Drop samples whose kept annotators still disagree by more than 2.

Rule 1 is the one the paper turns on. It decides whether an annotation exists,
not just whether it is used.

## Choices that need defending in the paper

These are modelling decisions, not facts. Each is written in the code where it
is made.

**One spare, not two.** HelpSteer2 recruits two extra annotators. MultiPref
gives four annotators per comparison, so our replay recruits one. That makes
our measured effect a lower bound, which is the safe direction.

**A withdrawal is not replaced.** We model a contributor leaving as "this
person never participated, and nobody was hired in their place". That is what a
deletion request actually produces. You cannot go back and commission a
substitute for work already done.

**The trust threshold is ours.** HelpSteer2 does not publish the rule it used
to drop untrusted annotators, so Gate 0 drops the worst decile. Ablate it with
`--trust 0.05` and `--trust 0.20` before believing any number.

**MultiPref was not collected adaptively.** We impose HelpSteer2's rules on
data gathered under a fixed design. This is a faithful simulation of a real
pipeline, not the pipeline itself. HelpSteer2 cannot be used directly because
its public release carries no annotator identities. The paper has to say this
plainly rather than bury it.
