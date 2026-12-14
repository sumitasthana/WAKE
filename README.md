# WAKE | Withdrawal under Adaptive Knowledge Elicitation

**When a person who helped train a model asks to be removed, deleting their data is not the same as removing them.**

A wake is the trail a boat leaves behind. WAKE studies the trail a contributor leaves in a preference dataset after every row they wrote has been deleted.

**Status** | Research proposal. No experiments have run. No code in this repository yet.

## The setting

Chat models are tuned on human preference judgments. A person sees a question and two candidate answers and says which is better. Thousands of these judgments train a reward model, and the reward model shapes the final system.

Suppose one annotator withdraws. The standard response is to delete the rows they wrote and retrain. Every machine unlearning method certifies against that operation, and all of them assume the same thing:

> The dataset is a list of rows. Remove one person's rows, and the remaining rows are exactly what they always were.

That assumption holds for scraped text. It does not hold for data that was collected by a procedure which read the annotations as they arrived.

## A worked example

NVIDIA's HelpSteer2 was collected under rules stated in its paper. One of them:

> "Each sample is initially annotated by three annotators. If these annotators demonstrate a high level of disagreement (i.e. the difference in helpfulness among them is greater than 2), two additional annotators are recruited"

Take one comparison. Alice, Bob and Carol rate it. Alice and Bob broadly agree; Carol disagrees strongly. The spread exceeds the threshold, so Dave and Eve are recruited and rate that same comparison. Their annotations enter the dataset.

Carol now withdraws. Her row is deleted. Alice, Bob, Dave and Eve remain.

But in the world where Carol never worked on this project, Alice and Bob agreed, the rule never fired, and **Dave and Eve were never recruited for that comparison.** Their annotations are data that would not exist.

So after deleting everything Carol wrote, the dataset still contains other people's work that is there only because of her. Her influence survives, carried by annotations with someone else's name on them.

This cannot be repaired by retaining more state at collection time. The missing information is not a statistic that went unrecorded. It is a recruitment decision that was never made.

## Claims

| # | Claim | Needs an experiment? |
| --- | --- | --- |
| 1 | Real preference pipelines couple annotators to each other through curation, so per-row deletion does not implement contributor removal. | No. Documented in HelpSteer2's own description. |
| 2 | Curation rules sort into three classes: exactly repairable from retained state, repairable only by paying for re-annotation, and impossible because the rule decided what was collected. | No. This is a classification. |
| 3 | The gap between cheap deletion and exact retraining is large enough to matter in a trained reward model. | **Yes. This is the open question.** |

Claim 3 is the one that decides whether this is a paper or a note. A structural problem that no model can detect is a curiosity.

## The question the experiment answers

Not "does removing an annotator change the model". It will, slightly, for uninteresting reasons.

> **Does cheap deletion land where exact retraining lands?**

*Cheap deletion* means taking the finished training set and dropping the withdrawing contributor's rows. This is what any deployed system does.

*Exact retraining* means returning to the raw per-annotator records, removing the contributor, and running the curation rules again from the start, so every decision those rules made is re-made without them.

The yardstick is the model's own noise. Train the same model twice from different random seeds and it lands in two slightly different places for no meaningful reason. The result is reported as a ratio:

> **gap = distance(cheap, exact) / spread across random seeds**

A ratio near 1 means cheap deletion is no worse than changing the seed, and nobody should worry. A ratio of 5 means cheap deletion lands somewhere exact retraining never would, and companies telling annotators "your data has been removed" are saying something that is not true.

## Design

**Dataset.** `allenai/multipref`, pinned by revision. 10,461 comparisons, 227 evaluator IDs, four annotators per comparison, stable per-annotator records with a five-point helpfulness preference. It is the per-annotator identity that makes the counterfactual computable.

HelpSteer2 itself cannot be used. Its public release carries no annotator IDs, so a withdrawing contributor cannot be located in it. WAKE therefore **replays HelpSteer2's rules on MultiPref**, which is a faithful simulation of a real pipeline and not the pipeline itself. This limitation is load-bearing and is stated wherever the results are.

**Reward model.** A frozen base encoder with a small Bradley-Terry head trained on cached representations. This is not a performance choice. Exact retraining is the expensive operation the unlearning field exists to avoid; here it costs seconds, so the experiment reports distributions over hundreds of retrains instead of single runs.

**Labels are soft, on purpose.** Averaging annotator scores rather than taking a majority vote removes a known aggregation artifact, so any measured effect comes from the selection rules rather than from voting.

**Conditions.**

| Code | What it is |
| --- | --- |
| **O** | Original. No removal. |
| **E** | Exact. Remove from raw records, re-run every curation rule. Computable only because all records are held. |
| **N** | Naive. Delete rows from O's finished training set. What real systems do. |
| **R** | Re-run the later rules without the contributor, but keep the original recruitment decisions. Isolates the recruitment rule alone. |
| **P** | Placebo. Remove a matched number of rows spread across many contributors. |
| **S** | Same data, ten random seeds. The noise floor. |

If **N** and **R** agree but both differ from **E**, the entire gap is the recruitment rule, which is the rule argued to be unrepairable. That is the cleanest result the design can produce.

**Scaling.** The headline figure is the gap plotted against the number of contributors withdrawing together, from one to twenty. Single withdrawals are a small perturbation. Group withdrawals, after a policy change or a vendor dispute, are the realistic case.

## Gates

Each stage must pass before the next is paid for.

| Gate | Question | Cost | On failure |
| --- | --- | --- | --- |
| **0** | Does the curated data change at all? Count annotations that survive naive deletion but could not exist in the counterfactual. | Free, CPU | Stop. No model can detect what is not there. |
| **1** | How large is the seed noise, and does the measurement detect an effect planted deliberately? | ~$1 | Fix the measurement first. |
| **2** | Is the cheap-deletion error larger than the seed noise? | ~$10 | Report the null. Claims 1 and 2 stand alone, and that is a smaller paper. |

Gate 0 runs on a laptop and can end the project in an afternoon. That is the point of running it first.

**Positive control.** A synthetic contributor who always prefers the longer answer is inserted, then withdrawn. If the pipeline cannot detect the removal of a bias it was handed deliberately, no null result from it is interpretable.

## Expected result, recorded before running

One contributor out of 227 is a small perturbation to 10,461 comparisons. The single-withdrawal gap is expected to sit near the noise floor, roughly one to three times it.

The effect is expected to appear in the group case, where the trust rule and the recruitment rule compound, and to grow faster than the number of contributors.

If even the group case stays inside the noise floor, the honest conclusion is that annotator coupling is real in structure but does not reach the model at this scale.

## What WAKE does not address

- The downstream policy. Results concern the reward model, not the deployed chatbot.
- Whether a paid annotator's labels are personal data carrying a right to withdrawal, or work product owned by the vendor. This is unresolved and carries the motivation.
- HelpSteer2 itself, which cannot be measured because it publishes no annotator identities.

## Repository

```
README.md     this file
ops-docs/     protocol, prior-art audits, pilot design (not tracked)
```

Code will land once Gate 0 passes.
