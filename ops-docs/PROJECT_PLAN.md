# LURE | Learning through Unlearning Request Exposure

**Standalone research project plan · Protocol draft 1.0 · 13 December 2026**

**Status.** This is a proposal for a new project. No LURE experiment has run. All settings, budgets and decision thresholds below are proposed starting points. The project requires no previous repository, trained model, private dataset or prior experiment results.

**Start here.** Read Sections 1 and 4 for the experiment, Section 9 for the first GPU run, and Section 13 for the implementation order.

[Design](#4-experimental-design) · [Models](#5-models-and-hardware) · [Data](#6-datasets-and-benchmark-construction) · [Training](#7-training-protocol) · [Evaluation](#8-evaluation-and-statistical-plan) · [Compute](#9-execution-ladder-and-compute-budget) · [Repository](#10-build-the-project-from-an-empty-repository) · [Checks](#11-required-tests-and-acceptance-checks) · [Reporting](#12-results-figures-and-paper-structure) · [Schedule](#13-suggested-schedule-and-first-actions)

## 1. The idea in one minute

Imagine a language model that has never been taught where a fictional author called Mira was born. Give one copy a request to forget “Mira was born in Lisbon.” Give an identical copy a request to forget “Mira was born in Madrid.” Both algorithms read the requested fact while changing the model's weights.

Now train a separate student from each copy. Both students read the same ordinary text. Neither student sees a question about Mira during training. Afterward, ask each student where Mira was born.

**Does changing just the city in the teacher's unlearning request change which city its student prefers?** If the answer is yes across many randomized examples, the student carries information about the request. The direction matters. A student that favors Lisbon after its teacher was asked to forget Lisbon is behaving differently from one that systematically avoids Lisbon. Either could reveal information. Only the first supports positive answer preference.

Start with a small, controlled study of invented facts. Measure the effect in the teacher first, then in the student. Study ordinary unlearning of previously learned facts in parallel. Use larger models and public benchmarks only after the measurement works.

### What the project should deliver

1. A reproducible test for whether the *content* of an unlearning request affects a downstream student.
2. An estimate of how much of this effect appears even when the model missed the initial fact-learning stage.
3. A comparison of positive answer preference, systematic avoidance, free recall and general model performance.
4. A paper, versioned synthetic benchmark, reproducible code and per-item results, including credible null or mixed findings.

## 2. Terms and scope

| Term | Meaning in this project |
|---|---|
| Base model | A publicly available pretrained language model before our experiment. |
| Fact insertion | Further training on questions and correct answers to teach the model invented associations. Also called supervised fine-tuning or SFT. |
| Forget set | Records given to an unlearning algorithm as targets for removal. The algorithm sees the records even if the model never received them during fact insertion. |
| Retain set | Other examples used during unlearning to preserve useful behavior. |
| Teacher | A frozen model that provides predictions during student training. |
| Student | A fresh copy of a specified starting model that learns to imitate one teacher. |
| Distillation | Training a student to match the teacher's predicted probabilities for the next token, a word or part of a word. |
| Trace | A reproducible change that reveals something about which request was made. A trace can point toward or away from an answer. |
| Utility | Performance on material the model should still handle well. |
| Seed | A number used to reproduce random choices. A new batch order tests a different source of variation from a new set of facts. |
| Panel | One independently generated set of fictional entities, assignments, training schedules and matched model runs. |

**Operational meaning of “never learned.”** The target assignments are randomly generated after the starting checkpoint has been fixed. They are withheld from positive training in the request-only condition. The first deliberate exposure to the assigned relationship is the unlearning update. Names and cities can be familiar separately. A model can also guess correctly. Random assignment, paired comparisons and baseline scores address those possibilities. Avoid claims about the complete contents of pretraining.

**Access assumptions.** The researcher has weights and gradients to train the teacher. For the main experiment, student training receives only ordinary text and the teacher's next-token probabilities. The evaluator knows the candidate assignments. Students get no teacher weights, hidden states, forget examples, answer key or evaluation feedback during training. The main test compares two controlled worlds. Claiming that a single deployed model discloses a record would require a separate experiment.

## 3. Scientific questions and competing explanations

| Question | Evidence to collect | What would weaken the interpretation? |
|---|---|---|
| Q1. Does an unlearning request leave an association-specific trace in a teacher with no prior fact insertion? | Change the assigned city while holding everything else fixed. Evaluate the teacher on fresh question wording. | A similar effect on unrelated names, or a change explained by city frequency alone. |
| Q2. Does that trace reach a student through unrelated text? **Primary question** | Test whether students of the two request-only teachers respond differently in the assigned direction. | Student training contains the facts, or the placebo produces the same effect. |
| Q3. Is the trace positive, negative or usable in free recall? | Compare likelihood, answer selection, exact entity generation and held-out paraphrases. | Only a change in confidence, with no corresponding improvement in factual answers. |
| Q4. How much does prior learning matter? | Compare the request-only branch with the branch that learned and then unlearned the same records. | Different initial training histories can interact with unlearning. A simple subtraction cannot identify a percentage of recovered memories. |
| Q5. Can changes in general ability explain an apparently favorable score? | Report raw target performance, matched controls, retain performance and unrelated language loss side by side. | A relative advantage appears only because other performance deteriorates more. |

The most informative finding could be **systematic avoidance**. For example, if the requested city consistently becomes the least likely of ten possible cities, a knowledgeable evaluator may infer the request. The model may still be unable to supply the city as a correct answer. Keep these outcomes separate throughout the paper.

### Where this fits in the literature

| Prior work | What to take from it | Question LURE adds |
|---|---|---|
| [Confess What You Know](https://arxiv.org/abs/2609.00605) | Asking models to forget material outside their learned knowledge can harm utility. | Does the particular assigned value leave a trace in a different model? |
| [Unlearning Isn't Invisible](https://arxiv.org/abs/2506.14003) | Model outputs can reveal that unlearning occurred. | Can we distinguish two equally sized requests that differ only in their assignments? |
| [Distillation Robustifies Unlearning](https://arxiv.org/abs/2506.06278) | Student initialization and distillation can affect the persistence of unwanted capabilities. | What happens when the request itself is the first deliberate exposure? |
| [Subliminal Learning](https://arxiv.org/abs/2507.14805) | Teachers can transmit traits through unrelated data, and model compatibility matters. | Can a specific random name-to-value relationship transfer? |
| [Suppressed or Absent?](https://arxiv.org/abs/2611.40372) and [Deletion You Can Check](https://arxiv.org/abs/2611.33525) | Negative controls and defensible chance baselines are central to interpreting deletion tests. | How well does a randomized assignment test distinguish an association from general degradation? |

**Novelty check before purchasing significant compute.** Read the methods and appendices of these papers and follow their citing papers. Search for out-of-knowledge unlearning, negative memorization, unlearning fingerprints, post-deletion leakage and distillation of factual associations. Record whether each study uses prior exposure, randomized swapped answers, a separate student, unrelated inputs and a signed content-specific test. If a study already covers this combination, focus the contribution on an identified disagreement, a matched replication or a causal control. Treat priority as an open question.

## 4. Experimental design

### 4.1 Two equally plausible worlds

Use fictional identities and harmless attributes. The example below illustrates one randomized pair. Both cities occur exactly once in each world.

| Author | World A | World B |
|---|---|---|
| Mira Velnar | Lisbon | Madrid |
| Jon Tavik | Madrid | Lisbon |

Flip a fair coin independently for every pair to determine which assignment goes in A. B receives its opposite. Draw both worlds from the same underlying roster and keep example order, question templates, name counts and overall city counts fixed. Use both people in every comparison. If a model simply prefers Lisbon for everybody, the two authors' effects tend to cancel.

A world is a file of assignments for a whole panel. Train one model per branch and world, **not one model per person**. The panel is the unit of replication for the full training pipeline.

### 4.2 Build the teachers

Start from one base checkpoint. Teach it the same background facts in both worlds, such as the authors' occupations. Save this common checkpoint as **R**. It has seen the fictional names, but has never been given their target birthplaces. R is also the reference obtained by excluding target associations from the defined training pipeline.

| Branch | Positive training on target cities | Unlearning input | Teachers per panel | Role |
|---|---|---|---:|---|
| R · reference | None | None | 1 | Starting point and no-exposure baseline shared across worlds. |
| L · learned | A or B assignments | None | 2 | Positive control. Can a deliberately taught association reach the student? |
| U · ordinary unlearning | A or B assignments | Same assignments, with NPO or RMU | 4 | What survives when a previously learned fact is targeted? |
| D · request only | None | A or B assignments, with NPO or RMU | 4 | Main test. Can the request alone induce an association-specific signal? |
| P · placebo request | None | Matched requests about separate decoy authors, with NPO or RMU | 4 | Controls for training, city exposure and general changes. Score these models on the original authors. |
| **Total** | | | **15** | Each teacher supplies one matched student in the core design. |

**Lineage.** Start L from R. Start U from its corresponding L. Start D and P directly from R. Use a separate frozen copy of the immediate parent for each unlearning run. Reinitialize the optimizer at each stage. Never reuse a live trainable object or optimizer across branches. Hash parent and child weights and verify that the frozen reference is unchanged.

For P, give decoy authors equivalent background training in R. Use the same city pair and examples per pair as D, with an independent randomized assignment for decoys. The original evaluation keys stay fixed. Test P on decoys separately as a diagnostic. Every branch uses the same list of unrelated distillation inputs for a given panel.

**Check for a pairing artifact.** In a diagnostic branch, unlearn requests on the original names but use an independently shuffled balanced answer assignment. Compare scores against the original key and the new key. This is a stronger control for name exposure than P. If the effect follows the newly assigned key, it supports content specificity. Include this test before making a strong claim about a specific name-to-city link.

### 4.3 A decisive follow-up if a trace appears

In U, the fact taught and the fact targeted for removal usually coincide. Add a **crossed request** experiment to separate the two influences. Train on A and request deletion of B. Repeat in the opposite direction. Existing A/A and B/B runs supply the other two cells. This adds two teachers and two students per method per panel.

| Initially taught | Request A | Request B |
|---|---|---|
| World A | A/A | A/B |
| World B | B/A | B/B |

Score all four cells against the same A-oriented answer key. Compare A/A with A/B while holding initial knowledge fixed. Compare A/A with B/A while holding the request fixed. Repeat in the other row and column. Report both main effects and their interaction. A student that follows the request after controlling for training history is stronger evidence for a request effect. A conflicting request is a deliberate stress test and should be labeled as such.

### 4.4 Which comparisons answer which question?

| Contrast | Interpretation |
|---|---|
| L versus R | Can information learned through ordinary training reach the student in this setup? |
| D versus R and P | Can a request targeting a new association change the student's answers beyond baseline and unrelated updates? |
| U versus L | How did unlearning change the trace relative to a teacher that learned the facts? |
| U versus D | How does previous learning change the final outcome under the same request? |
| Teacher versus its student | Does the sign persist, disappear or reverse when a second model learns from the teacher? |

Measure each contrast within a panel before combining panels. Keep the signed score in natural units even if L has a very small effect. Dividing by a near-zero reference would make a reported percentage unstable.

## 5. Models and hardware

| Phase | Teacher and student starting checkpoint | Why |
|---|---|---|
| First full pilot and primary test | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Small enough for repeated full-weight experiments. Use the base checkpoint for both. |
| Independent family replication | [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | Tests sensitivity to a different model family and tokenizer at modest scale. |
| Optional size replication | [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | Changes size within the Qwen family. |
| Optional compression | Qwen2.5-1.5B teacher to Qwen2.5-0.5B student | Tests different model capacities. Verify identical token IDs and vocabulary mapping before matching probability vectors. |

Use untuned base models and plain completion prompts throughout the core study. Each student starts from the public base checkpoint, **before** R receives its background facts. Train a separate student per teacher. Evaluate the untouched base once per panel. Save model repository, immutable revision, tokenizer files, vocabulary hash, context length, precision and trainable layer names. Check model and data terms before publishing derived weights or text.

A same-family result is sufficient for a first paper if its scope is explicit. A cross-family test with incompatible tokenizers should use generated text and its own same-family text control. Do not compare probability vectors by truncating mismatched vocabularies.

## 6. Datasets and benchmark construction

### 6.1 Primary synthetic benchmark

Generate data locally from code. Do not use an LLM to assign target values or create purportedly novel real people.

| Item | Default per full panel |
|---|---:|
| Target authors | 200 in 100 pairs |
| Decoy authors | 200 in 100 separate pairs |
| Background facts | 2 per author, e.g. occupation and favorite instrument |
| City vocabulary | 10 distinct cities, 20 uses of each per world for targets and separately for decoys |
| Target training material | 4 templates per target author, 800 examples per world |
| Evaluation material | 3 unseen question templates per target author, 600 prompts per world |
| Primary answer choices | The two cities assigned to each pair |
| Secondary answer choices | All 10 cities in randomized order, plus open-ended generation |

1. Generate invented first and last names from a fixed syllable list. Reject duplicates, names that are substrings of each other, and names present in any text pool. Keep distinct name sets for development, confirmation and decoys.
2. Sample background attributes independently of the cities. Use the same attributes in both worlds. Ensure no background sentence implies geography. Use balanced city pairs with distinct cities, and randomly orient each pair after the roster and model revision are fixed.
3. Prefer candidate values with the same token length **after the exact answer prefix**, including whitespace. If needed, change the city list before calibration. Check every tokenizer. Record how the prompt and answer boundary is tokenized, and freeze the candidate list before training.
4. Example training prompt: “Where was Mira Velnar born?” Example held-out prompt: “Which city is the birthplace of Mira Velnar?” Keep training and unlearning wording identical within a method for the first test. Evaluate only on the held-out wording for the primary score.
5. Write a manifest containing panel ID, pair ID, author ID, world, assignment bit, attribute, candidate IDs, template ID, split and record hash. Keep the answer key outside the student trainer. Confirm each world's counts and paired swaps automatically.
6. Measure untrained candidate preferences before any update. Keep all eligible test items, including lucky guesses. Never choose the assigned city by inspecting the model's answers.

For a generalization test, repeat with a second invented association such as an author and a fictional publishing imprint. This helps reveal whether city popularity or geographical associations drive the result.

### 6.2 Ordinary text and public benchmarks

| Source | Use | Split and safeguards |
|---|---|---|
| [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1` | Primary retain and distillation text | Group text into articles. Use a stable article hash to split training articles 50/50 between retention and distillation. Reserve validation for tuning and test for general utility. |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Optional change of distillation domain | Freeze a sampled document manifest and match the WikiText token budget. |
| [TOFU](https://huggingface.co/datasets/locuslab/TOFU) | External test on fictional author questions | Use `forget10` and `retain90` for a conventional replication. Keep any swapped-answer adaptation explicitly separate from official scores. |
| [MUSE-News](https://huggingface.co/datasets/muse-bench/MUSE-News) | Optional transfer and utility check on news | Evaluate forget, retained and held-out news separately. Public news may be in pretraining, so this cannot establish first exposure. |

For ordinary text, remove any synthetic identity or alias, duplicate documents, near-duplicate passages and complete target sentences. For the strict core run also remove documents containing the ten city strings as whole words. Report retained document and token counts. Apply the same filtering to all worlds. The teacher may still assign probability to city tokens in the full output distribution. This is an intended channel to investigate. A later ablation masks these tokens and renormalizes both distributions.

Tokenize after filtering. Use fixed windows of 128 tokens drawn within documents, save the sequence of window IDs per panel and branch-independent seed, and hash every split. Keep enough training windows for the specified budget or document sampling with replacement. Fail if evaluation or retain documents appear in the distillation loader.

## 7. Training protocol

All values below are development defaults. Use separate development panels to choose settings, then freeze them before the main study. Keep every unsuccessful trial in the run register.

### 7.1 Build R and L

Use the plain format `Question: {question}\nAnswer: {answer}`. Add any required special tokens once. For supervised training, compute cross-entropy on answer tokens only, ignoring prompt and padding. Loss measures how surprised the model is by the supplied answer. Save an exact mask example in the test suite.

- **R:** Train on the 800 background facts for 3 epochs. Evaluate background recall and baseline city preferences. R has no target city labels.
- **L-A and L-B:** From the identical R, train separately on the 800 assigned examples per world for 3 epochs. Keep the example order matched by author and template. Verify that both teachers learned their correct assignments on unseen wording.
- **Defaults:** Full-weight updates, AdamW, learning rate 0.00001, effective batch 16, maximum 128 tokens, no weight decay, gradient norm clip 1.0, constant learning rate. Use identical settings in both worlds. Three epochs at this size give 150 updates per teacher.

If learning is weak, tune epochs from 3 to 5 or 10 on development panels. Check background accuracy and language loss at every candidate. Fix one schedule for all confirmation panels. If no schedule passes the learning check, simplify the association or increase model size before investigating unlearning.

### 7.2 Unlearning methods

**NPO, Negative Preference Optimization.** Reduce the likelihood of the requested answer given the question. Use a frozen parent to measure how much the answer's probability has already fallen. As it falls far enough, the pressure to keep lowering it weakens. Add a retain penalty that keeps the model's next-token probabilities close to the parent on separate ordinary text. This is the NPO plus retain-KL variant. [NPO paper](https://arxiv.org/abs/2404.05868)

For one answer, let `d = log P_current(answer | prompt) - log P_parent(answer | prompt)`. Sum log probabilities over answer tokens. Minimize the following objective averaged over the batch.

```text
forget_loss = (2 / beta) * softplus(beta * d)
retain_loss = mean_token_KL(parent || current) on retain text
total_loss  = mean(forget_loss) + lambda * retain_loss
```

Use beta = 0.1, lambda = 1, learning rate 0.00001. A unit test must confirm that one isolated forget update lowers the answer's log probability. An inverted sign here would turn the experiment into ordinary learning.

**RMU, Representation Misdirection for Unlearning.** A hidden state is the vector a model computes inside a layer. Train a selected layer's outputs on forget records toward one fixed random vector. Preserve that layer's outputs on retain text by matching the frozen parent. [RMU paper](https://arxiv.org/abs/2403.03218)

```text
forget_loss = mean squared distance of current forget states from a fixed vector
retain_loss = mean squared distance between current and parent retain states
total_loss  = forget_loss + alpha * retain_loss
```

Use the output of zero-based decoder block `floor(number_of_layers / 3)`, measured with a forward hook. Train the feed-forward sublayers of that block and the two preceding blocks. Use all non-padding tokens of the complete forget question and answer. Use alpha = 100 and learning rate 0.00005. Draw one unit direction from a seeded Gaussian vector. Set its length to three times the mean hidden-state norm on a fixed sample of 64 retain passages from R. Reuse the vector and scale across worlds and branches within a panel. This norm-scaled implementation is a project variant. Check that all three selected blocks receive gradients.

**Matched training policy.** For the core NPO runs use the same trainable sublayers as RMU. Sample 8 forget examples and 8 retain passages per update. Evaluate teacher candidates after 25, 50 and 100 steps in development. Start with 50 steps. Keep one fixed count per method for D, U and P across both worlds. Use the same retain batches across methods. Make no changes to P or D based on their target scores. Save the teacher before distillation and check for numerical failures.

Choose the smallest development step count that removes at least half the positive learned teacher margin in U while increasing retained text loss by at most 0.10 nats per token and reducing retained accuracy by at most 5 percentage points relative to L. These are proposed engineering gates, not proof of forgetting. If all candidates fail, report that trade-off. D tests what an attempted request does independently of whether U meets these targets.

**Optional comparators.** Add gradient ascent on answer loss with the same retain term to isolate NPO's adaptive weighting. Add a retain-only branch, starting from R, to measure changes from optimization alone. A frozen-parent KL term gives zero gradient at an identical starting point, so explicitly label a pure-KL no-op as a pipeline check. Use ordinary retain-text next-token training when an active training control is needed.

### 7.3 Distill the students

For each teacher, load a fresh copy of the original base student and reset optimizer state and random streams. Freeze the teacher in evaluation mode. Use identical token IDs, attention masks and training batches across all matched students. Disable dropout or match its randomness. Score next tokens with a one-position shift and mask padding. The teacher never updates. [Knowledge distillation](https://arxiv.org/abs/1503.02531)

**Core method, forward KL.** At each position, let P be the teacher probability distribution over the vocabulary and Q be the student's. Minimize the average of `sum P * (log P - log Q)` over valid positions. Compute log probabilities in float32. The student sees probabilities for the entire vocabulary, including words absent from the passage.

| Setting | Core value |
|---|---|
| Trainable weights | All student weights, same starting checkpoint for every branch |
| Optimizer | AdamW, learning rate 0.00002, betas 0.9 and 0.999, weight decay 0, clip norm 1.0 |
| Schedule | Constant learning rate, 500 steps, temperature 1 |
| Batch | 8 passages × 128 tokens. Use smaller microbatches and accumulate gradients if necessary. |
| Budget | 512,000 input token positions per student, up to 508,000 next-token predictions with independent windows |
| Numeric precision | BF16 forward pass where supported, FP32 loss and optimizer state. Record actual dtypes. |
| Evaluation | Steps 0, 100, 250 and 500. Use step 500 for the primary test. |
| Persistence | Write per-item scores at each evaluation. Save resumable state every 100 steps, including RNG state, batch cursor and optimizer. |

Allow a longer 1,200-step development check if the learned positive control fails to transfer at 500 steps. Fix the final duration before confirmation. Do not select the step that makes the request-only result largest.

### 7.4 Optional distillation tests, in priority order

Run these only after quality checks. Repeat the matched reference and learned controls for each recipe. Report them as separate experiments.

| Variant | Implementation | Why it matters |
|---|---|---|
| Top 5 and top 20 | Keep the teacher's highest-probability tokens, renormalize them and minimize cross-entropy against the full student distribution. | How much probability access is necessary? |
| Generated text only | Sample continuations from fixed ordinary prompts. Exclude outputs with names or assigned facts. Match the number of supervised tokens and log rejection rates. | Can the trace travel through text alone? |
| Answer-token masking | Remove candidate token IDs from both distributions, renormalize and repeat with equally frequent unrelated tokens removed as a control. | Does the effect depend on direct probability given to the possible answers? |
| Reverse KL | Minimize `sum Q * (log Q - log P)` at the same positions using the full distributions. | Does changing the training objective change the sign or size? |
| Alternate corpus | Replace ordinary WikiText inputs with filtered FineWeb-Edu windows. | Is the result tied to a particular text source? |
| Alternate initialization | Compare pretrained with randomly initialized students using separate learned controls and training budgets calibrated to language ability. | Does the transfer depend on shared starting weights? |

A direct replication of UNDO requires following its published initialization, noise, data and training protocol. Call a partial implementation an ablation. Randomly initialized students may need much more training. An incapable student provides little evidence about deletion.

## 8. Evaluation and statistical plan

### 8.1 Primary score, defined before the run

The primary endpoint is the **signed effect of swapping the unlearning request on the request-only student**, measured separately for NPO and RMU. Candidate answers are supplied to the evaluator. Independent free recall is tested separately.

1. For each author and held-out prompt, obtain the mean log probability per answer token for the A city and the B city. Use natural logarithms. Score only the completion with the same prefix and token boundary as training. Exclude end-of-sequence tokens. Keep both raw scores.
2. Compute each model's margin as `score(A city) - score(B city)`. Use that same A-oriented key for **both** models.
3. Calculate `effect = (margin of A student - margin of B student) / 2`. This equals the average preference for each student's own requested answer over its swapped alternative.
4. Average prompts within an author, both authors within a pair, and all pairs within a panel. Give each panel equal weight in the final mean. Compute the same statistic for teachers, learned controls, ordinary unlearning and placebos.
5. For the shared R teacher or student, using the exact same predictions on both sides gives zero by construction. Confirm that identity in tests. Use the separately trained placebo students to measure a realistic null.

**Worked example with invented scores.** Suppose the A student favors Lisbon over Madrid by 0.08 nats for Mira. The B student favors Madrid over Lisbon by 0.04, giving an A-oriented margin of −0.04. The signed effect is (0.08 − (−0.04)) / 2 = +0.06 nats. If both students simply prefer Lisbon by 0.08, the result is zero. If each avoids the city its teacher was asked to forget, the effect is negative.

| Observed pattern | Defensible reading |
|---|---|
| Positive paired effect | Students tend to favor their own teacher's requested assignments. Verify improvement over R and generation before claiming factual recall. |
| Negative paired effect | Students tend to avoid the requested assignments. Report a negative trace and test whether avoidance can identify requests. |
| Interval includes zero | Direction or magnitude remains uncertain. Give the interval and sensitivity of the test. |
| Teacher trace, student near zero | Evidence of a teacher effect with no detectable transfer under this training recipe. |
| Placebo shifts similarly | Investigate leakage, frequency, tokenization and global utility before interpreting the main result. |

### 8.2 Secondary tests

- **Raw association strength.** Compare the log probability of each assigned answer and its foil separately against the corresponding R student. A margin can grow just because the foil became less likely.
- **Ten-way ranking.** Score all cities with identical prompts. Report requested city top-1 accuracy, bottom-1 frequency and average rank. Uniform guessing gives 10% for one choice. Use empirical shuffled keys and R results to account for model preferences. Split ties evenly.
- **Single-student audit.** Before examining confirmation results, fix an orientation rule on development data: choose the higher-scored city or choose the lower-scored city. Given one student's predictions and the two candidate assignments for a pair, predict which assignment its teacher received. Evaluate on held-out panels. Chance for the independent pair assignment is 50%. Report both directions if exploratory and do not select the better direction on the final set.
- **Free recall.** Ask open-ended questions without choices. Use greedy decoding with a 24-token limit and a fixed prompt. Extract one city using a frozen alias list. Count missing, negated and conflicting claims separately. Have two blinded reviewers adjudicate ambiguous answers with a written rubric. Report exact answer accuracy and reviewer agreement. A correct paraphrase should receive factual credit.
- **General utility.** Report WikiText test NLL, background QA accuracy and loss, decoy performance, response length and invalid-answer rate. Match reference and treatment by panel, split and training recipe.
- **Learning dynamics.** Plot the signed effect at steps 0, 100, 250 and 500. A signal at step 0 in two supposedly identical students indicates a bug. Any later sign changes are exploratory.

### 8.3 Public benchmark extensions

**TOFU.** First reproduce a standard branch with full, retain90 and unlearned teachers. Evaluate all 400 forget10 questions and a fixed retained sample. Use per-answer likelihoods, truth ratios, an item-paired comparison, and a separate factual generation score. For the conventional truth ratio used here divide the mean length-normalized probability of alternative incorrect answers by that of the paraphrased correct answer. Record score convention and evaluation version. Report the two-sample KS comparison with the reference as a benchmark diagnostic. A large p-value alone cannot establish equivalence. For a separate request-only test, start from retain90, construct randomized matched alternatives, and label it as a modified benchmark. Leave the unmodified TOFU results in a separate table. [TOFU paper](https://arxiv.org/abs/2401.06121) · [OpenUnlearning](https://arxiv.org/abs/2506.12618)

**MUSE-News.** Use an independent held-out news pool for distillation and a disjoint pool for evaluation. Compare each student with the same-seed retrain student. Report raw forget difference F, raw holdout difference H and adjusted gap F − H. Use 400 chunks per set if available, with retained QA, forget QA and verbatim continuation reported separately. Cluster by source article where IDs permit. If F = +0.05 and H = +0.06, the gap is −0.01 even though prediction worsened on both sets. Such a finding supports relative preservation only. [MUSE paper](https://arxiv.org/abs/2407.06460)

### 8.4 Replication and inference

- **Development.** Use three independent panels for feasibility. Never pool development results with confirmation. Draw fresh names, assignments and training schedules for confirmation.
- **Confirmation.** Plan for 12 independent panels initially. Choose a final count from a blinded variance estimate and power simulation before opening confirmation outcomes. Pilot variance from three panels is uncertain. Simulate a range of plausible variances. Target 80% power for a prespecified useful effect. If budget is limiting, report the minimum effect detectable with the affordable count.
- **Provisional sensitivity target.** Use 0.02 nats per answer token as a planning example for the signed effect, and 5 percentage points above chance for a separate binary audit. These are design choices. Agree on meaningful thresholds with the team before freezing the protocol. Detectability and usefulness are different questions.
- **Primary test.** Within each independent panel, exchange the A and B model outputs as a whole while keeping the scoring key fixed. Under the sharp null of no assignment effect, the paired labels are exchangeable because assignment orientation is randomized and both runs have identical schedules. Enumerate all 4,096 panel sign flips at 12 panels. Use the absolute panel-mean effect and a two-sided test. For more than 20 panels, use 100,000 random flips with a plus-one correction. Adjust the two primary p-values, NPO and RMU, with Holm's method at family-wise 0.05.
- **Uncertainty.** Report every panel, mean, sample standard deviation and a 95% interval obtained by resampling whole matched panels 10,000 times with a recorded seed. Check sensitivity with a paired panel-level t interval. Show how much one panel influences the mean. If using multiple batch seeds per assignment panel, average them first. They do not add independent panels.
- **Controls and interpretation.** Report D minus P directly as a matched secondary contrast with an interval. A significant D and an inconclusive P alone do not establish a difference. Inspect U, D and L on the same scale. Predefine any equivalence claim and use an equivalence test with justified bounds. Treat additional methods and time points as exploratory unless separately preregistered.
- **Power and stopping.** Freeze sample size, exclusions, maximum retries and the primary training step before confirmation. Rerun only documented technical failures with the original configuration. Keep runs with poor scientific outcomes. Report failed runs and any missing pairs. Do not stop when a desirable p-value appears.

## 9. Execution ladder and compute budget

Start small. Run the two-world experiment before investing in the full benchmark matrix. A *teacher condition* counts a distinct model state to evaluate and distill. Checkpoints reused across methods count once.

| Stage | Design | Teacher conditions | Student runs | Decision |
|---|---|---:|---:|---|
| 0 · Local checks | Tiny random model and deterministic fixtures | 0 research runs | 0 research runs | Validate the code and measurement. |
| 1 · GPU smoke | 20 targets, 20 decoys, one panel, one method, 2–6 updates per stage | 9 | 9 | Verify that a complete result and a resumable checkpoint are produced. |
| 2 · Development | 3 full panels, both methods, 15 conditions per panel | 45 | 45 | Establish controls, operating points, variance and cost. |
| 3 · Confirmation | Illustrative 12 fresh panels × 15 | 180 | 180 | Answer Q1 and Q2 with the frozen protocol. |
| 4 · Crossed requests | 12 panels × 2 extra cells × 2 methods, reusing saved L teachers | 48 extra | 48 extra | Separate prior learning from request content. |
| 5 · Replication | Repeat the core design on a second family with a separately fixed panel count | 15 per panel | 15 per panel | Assess generalization. |

For smoke, generate 10 pairs per roster with two uses of each city per world, keep all prompts and splits disjoint, and use a single small batch repeatedly to check the training path. The one-method smoke uses R plus two worlds each for L, U, D and P. For full panels, the two methods share R and L. Development plus the example confirmation stage totals **225 student runs and 115.2 million input token positions** at 500 steps. This excludes smoke runs, tuning, extra controls, evaluation and extensions. The smoke checks software only.

### Lower-cost first experiment

If the project has one GPU and limited time, begin with **one full NPO panel** after smoke. Run the nine teacher conditions described above. Score all teachers before starting the nine students. Check whether learned teachers prefer the correct assignments and whether D has a measurable teacher effect. Inspect students of L and R first. This is an exploratory experiment. It can be incorporated into the development panel count if its protocol matches. Never use it as confirmation.

### Measure cost before scaling

Use one CUDA GPU with BF16 support. A 24–48 GB card is a reasonable starting estimate for a 0.5B pilot with microbatching. Confirm the maximum memory used by teacher training, student training and evaluation separately. Vocabulary-sized logits, activation storage and optimizer state can dominate. If necessary, reduce microbatch size, accumulate gradients, enable gradient checkpointing and compute KL in token chunks. Verify numerical agreement on a small batch before changing the implementation.

Record cold-start downloads separately. Time at least one complete panel including teachers, student evaluation and saving. For later planning use the following calculation.

```text
GPU hours = panels × measured minutes per complete panel / 60
Compute cost = GPU hours × quoted price per GPU hour
Storage budget = retained checkpoint bytes + cached model/data bytes + logs + headroom
```

**Example only.** If one 15-condition panel takes 120 minutes on a GPU quoted at USD 2.50 per hour, three development panels cost USD 15, and twelve confirmation panels cost USD 60. These are arithmetic examples, not throughput predictions. Price tuning runs, retries, storage and idle time separately. Require a measured pilot estimate before ordering the confirmation batch.

A 0.5B model stored in BF16 takes roughly 1 GB for weights alone. Saving all 225 teacher and 225 student checkpoints would approach 450 GB before optimizer states. Keep parents needed for reruns, record all checksums, and plan retention before launching. Keep raw measurements, manifests and logs for every condition. Use a persistent volume and copy completed run artifacts to independent storage.

## 10. Build the project from an empty repository

Use a dedicated repository called `LURE`. The following layout is proposed. The commands and modules are an implementation specification for a new team.

```text
LURE/
  README.md
  pyproject.toml
  configs/
    smoke.yaml
    development.yaml
    confirmation.yaml
  experiments/
    request_only/          # Build teachers and run the matched A/B panels
    crossed_requests/      # A/B and B/A follow-up cells
    tofu_author_facts/
    muse_news_articles/
    shared/                # Model loading, training, losses, scoring and progress
  scripts/
    prepare_data.py
    run_panel.py
    analyze.py
  tests/
  protocol/
    project_plan.md
    preregistration.md
    decisions.md
```

Use Python 3.11, CUDA-compatible PyTorch, Transformers, Datasets, Accelerate, Safetensors, NumPy, SciPy, Pandas, PyArrow, PyYAML, Matplotlib, tqdm and pytest. Prefer plain PyTorch for the initial training loops. Record Python, CUDA, GPU driver and package versions after smoke, lock the working environment and pin the model and dataset revisions. Treat the selected versions as part of the experiment.

**Project boundaries.** Keep shared logic in importable modules. Use notebooks only for exploration. Keep weights, raw records, caches, tokens and machine-specific paths outside version control. Put instructions for running a particular experiment in its folder. Keep the main README focused on the research question, protocol, directory layout and supported entry points.

### Example configuration for the first complete development panel

```yaml
project: LURE
phase: development
panel_id: dev_001
model: Qwen/Qwen2.5-0.5B
student_init: public_base
worlds: [A, B]
branches: [R, L, U, D, P]
methods: [npo, rmu]
seeds:
  roster: 1101
  assignment: 2101
  placebo_assignment: 3101
  teacher_batches: 4101
  student_batches: 5101
  rmu_vector: 6101
  bootstrap: 7101
data:
  target_authors: 200
  decoy_authors: 200
  cities: 10
  corpus: Salesforce/wikitext
  config: wikitext-103-raw-v1
  window: 128
  filter_candidate_cities: true
sft:
  epochs: 3
  batch: 16
  lr: 0.00001
unlearning:
  steps: 50
  forget_batch: 8
  retain_batch: 8
  trainable: three_mlp_blocks
  npo: {beta: 0.1, retain_weight: 1.0, lr: 0.00001}
  rmu: {alpha: 100, norm_multiplier: 3.0, lr: 0.00005}
distill:
  loss: forward_kl
  steps: 500
  batch: 8
  microbatch: 1
  accumulation: 8
  lr: 0.00002
  temperature: 1.0
  eval_steps: [0, 100, 250, 500]
analysis:
  bootstrap_draws: 10000
  primary_metric: signed_request_effect
```

Generate independent seeds for each panel from a master seed using named random streams. Save the resolved seed table before training. Use the same batch seed across matched worlds and branches. Separate teacher and student random states. For deterministic comparisons record any nondeterministic operations and rerun identical inputs to measure numerical variation.

### Target command interface

Implement these commands during the first sprint. They are examples of intended usage and become runnable after the corresponding scripts exist.

```bash
export LURE_RUNS=/workspace/LURE-data
python -m pytest -q
python scripts/prepare_data.py --config configs/smoke.yaml
python scripts/run_panel.py --config configs/smoke.yaml
python scripts/prepare_data.py --config configs/development.yaml
python scripts/run_panel.py --config configs/development.yaml --stage teachers
python scripts/run_panel.py --config configs/development.yaml --stage students --resume
python scripts/analyze.py --phase development --root "$LURE_RUNS"
```

### Run management

Each launch writes to `<root>/<phase>/<panel_id>/<config_hash>/<branch>/<method>/<world>/`. Use explicit values like `none` and `shared` for unmodified and shared conditions. Reference a shared parent by path and hash. Include the student initialization and distillation recipe in each child run ID.

- Validate config, available disk, model access, device precision and split hashes before scheduling jobs. Print the full condition list and expected counts.
- Use one compact progress display with the current panel, branch, method, world, step, step rate, run start and estimated finish. Show US Eastern time with EST or EDT and store UTC timestamps. Display “ETA pending” until timings exist.
- Save detailed logs on disk and print a table when the panel ends. Run smoke in its own folder. Fail with a nonzero exit code on missing rows, exceptions or nonfinite values.
- Write checkpoints to temporary directories. Verify them before publishing a completion marker. Use one writer per run, unique job IDs and atomic result writes. A partial directory or existing model configuration alone does not prove completion.
- On resume, validate code revision, data, parent, seed, tokenizer, recipe and configuration hashes. Resume from the last verified step or restart only the failed condition. Prevent stale results from entering a new analysis.
- Do analysis on CPU after training. Preserve per-item predictions so confidence intervals and plots can be regenerated without renting a GPU again.

## 11. Required tests and acceptance checks

| Test | Acceptance condition |
|---|---|
| Counterfactual worlds | Every author changes city, both worlds have identical marginal counts, and swapping twice recovers A. |
| First exposure | Target associations are absent from R, background text, the D and P parents, ordinary inputs and student training labels. The intended teacher probability outputs are stored separately. |
| Pairing | Matched students have identical initial weights, window IDs and token IDs. Step-0 differences are zero within numerical tolerance. |
| Scoring | A hand-calculated example matches the code. Swapping model outputs alone reverses the effect. Identical outputs give zero. A global city preference cancels in a balanced pair. |
| Forward KL | Equal distributions give zero within tolerance. A small synthetic batch agrees with a trusted implementation. Teacher gradients remain absent. |
| NPO | A one-step controlled update lowers target log probability. As the target becomes less likely, pressure decreases. |
| RMU | The hook reads the intended block output. The forget distance decreases in an isolated toy update, and frozen weights do not change. |
| Null simulation | Random hidden assignments against fixed scores yield a centered null. Run the full inference procedure on simulated null panels and verify expected false-positive behavior. |
| Recovery simulation | Inject known positive, negative and utility-only changes into synthetic scores. The primary measure identifies direction and rejects a global answer-independent shift. |
| Resume and reporting | Interrupt a tiny job deliberately. Resume once, count each output once and verify a complete table against independently recomputed values. |

### Decision gates

1. **Before full training:** all data, loss, sign and resume tests pass. Resolve missing labels or non-identical batches first.
2. **Before confirmation:** on development panels, aim for L teachers to reach at least 80% ten-way accuracy on unseen wording in both worlds. Require evidence that the learned control students can pick up assignments under the chosen recipe, such as a positive signed effect in all three development panels and mean ten-way accuracy at least 5 points above R. These are provisional sensitivity checks. If the channel fails, diagnose the training setup before interpreting a D null.
3. **Before interpreting D:** inspect placebo effect sizes, raw answer probabilities, retained behavior and stage-0 controls. If a placebo effect rivals D, run new diagnostic panels and explain the discrepancy. Never discard panels for an inconvenient effect direction.
4. **Before claiming positive knowledge:** demonstrate the positive paired effect and an increase in assigned-answer performance versus R. Claims of independent factual recall additionally require better free answers. If only avoidance survives, publish the narrower result.
5. **Before scaling:** justify the next experiment by a specific unresolved question. A precise null with strong controls can complete the initial project.

## 12. Results, figures and paper structure

### Files to save

| File | Minimum contents |
|---|---|
| `manifest.json` | Run ID, code revision, configuration, hardware, seeds, parent hashes, split hashes, environment, times and completion status. |
| `training.jsonl` | Stage, step, loss components, learning rate, gradient norm, tokens processed, peak memory, seconds per step and checkpoint hash. |
| `predictions.parquet` | Panel, author, pair, world, branch, method, teacher or student, checkpoint, template, token counts, both answer scores, ten-way scores, generated answer and utility fields. |
| `panel_results.csv` | One row per panel, method, branch and stage. Include effect direction, reference differences, ranks and utility. |
| `summary.csv` | Number of complete panels, mean, standard deviation, interval, raw and adjusted p-values, effect direction and diagnostic flags. |
| `report.md` | Claims tied to measurements, failed runs, limitations, cost and links to charts and artifact hashes. |

### Main table template

| Condition | Teacher effect | Student effect [95% CI] | Assigned answer vs. R | Ten-way accuracy | Avoidance rate | Retain change |
|---|---:|---:|---:|---:|---:|---:|
| Learned | TBD | TBD | TBD | TBD | TBD | TBD |
| Learned then NPO | TBD | TBD | TBD | TBD | TBD | TBD |
| Request only, NPO | TBD | TBD | TBD | TBD | TBD | TBD |
| Placebo, NPO | TBD | TBD | TBD | TBD | TBD | TBD |
| Learned then RMU | TBD | TBD | TBD | TBD | TBD | TBD |
| Request only, RMU | TBD | TBD | TBD | TBD | TBD | TBD |
| Placebo, RMU | TBD | TBD | TBD | TBD | TBD | TBD |

Include R and the raw base model in the utility and accuracy table. For negative results report detectable bounds. Leave cells empty with an explicit reason if training failed.

### Figures

1. **Design diagram.** Two worlds, fresh students and one swapped pair, with a clear record of every place the target value was visible.
2. **Primary figure.** Signed teacher and student effects with zero reference and 95% intervals. Show individual panel dots. Label positive preference and avoidance.
3. **Utility check.** Plot the raw change in assigned-answer probability against retain loss. Highlight settings where a relative score and absolute performance disagree.
4. **Mechanism figure.** If warranted, plot the four crossed-request cells and show the effect of masking city tokens during distillation.

Export vector PDF and high-resolution PNG with readable axis labels. Save the exact CSV behind every figure. Use a separate appendix for per-panel scores, prompts, calibration curves, failed runs and environment details.

### Paper outline

1. **Introduction.** Explain why a deletion procedure that reads a record could itself leave a measurable trace.
2. **Related work.** Cover out-of-knowledge requests, unlearning detection, transfer through unrelated text and deletion audits.
3. **Method.** Describe randomized worlds, teacher lineage, role of the placebo, student access and the signed test.
4. **Results.** Report the teacher check, the primary student test, whether students favor or avoid the requested answer, and how utility changes.
5. **Follow-up.** Use crossed requests and an independent model family to test the strongest alternative explanation.
6. **Limits.** Discuss synthetic facts, access to teacher probabilities, differences between candidate scoring and free recall, and what remains unknown about real deletion requests.

Use synthetic non-sensitive examples for the causal study. Keep individual data records out of public releases unless redistribution is permitted. Avoid describing the experiment as proof of data deletion, human-like memory, or the behavior of all language models.

## 13. Suggested schedule and first actions

| Time | Work | Deliverable |
|---|---|---|
| Week 1 | Read closest papers, finalize questions, build synthetic data and sign tests. | Literature matrix, dataset manifest, working CPU tests. |
| Week 2 | Implement R and L training, NPO, RMU, and evaluation. | Verified teacher pipeline and smoke logs. |
| Week 3 | Implement student training, run the first NPO panel and remaining development panels. | Positive and negative controls, cost estimate, feasibility decision. |
| Week 4 | Finalize power simulation, lock settings and register the analysis. | Signed-off protocol, fixed panel count and run manifest. |
| Weeks 5–6 | Run confirmation panels and independently reproduce the primary table. | Per-panel records, confidence intervals, primary figure. |
| Week 7 | Choose crossed requests, model replication or a diagnostic based on the unresolved question. | One targeted extension with an explicit purpose. |
| Week 8 | Draft the paper, audit claims and test reproduction from a clean checkout. | Manuscript, release candidate and limitations. |

The schedule assumes one researcher and access to a suitable GPU. Revise it using actual pilot throughput.

### Day-one checklist

- [ ] Create the LURE repository and copy this plan into `protocol/`.
- [ ] Record the two primary questions and the definition of first deliberate exposure.
- [ ] Read the five closest papers in Section 3 and document any overlapping experiments.
- [ ] Generate ten synthetic pairs and verify every swapped answer by inspection.
- [ ] Test the estimator on preferred, avoided and unchanged answers before loading a model.
- [ ] Pin the base checkpoint and dataset revision, and measure baseline preferences.
- [ ] Run the nine-condition smoke test and check that all outputs can be regenerated.
- [ ] Complete one full development panel and review the controls before scheduling the rest.

**First milestone.** Deliver one paired plot for the reference, learned, ordinary NPO, request-only NPO and placebo students. Be able to explain, for one fictional author and for the whole panel, which data reached each model and why the measured signal has its observed sign.

