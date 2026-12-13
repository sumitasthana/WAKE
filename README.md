# LURE | Learning through Unlearning Request Exposure

**Can a student model reveal what its teacher was asked to forget, even when the request was the teacher's first exposure to that fact?**

LURE studies whether the content of an unlearning request can travel from one language model to another. The teacher receives a request to forget a fictional fact. The student learns from the teacher's predictions on unrelated text. We then test whether changing the request changes the student's answers.

**Status** | Research proposal. No experiments have run yet. The [project plan](ops-docs/PROJECT_PLAN.md) describes the proposed methods, controls, and evaluation. Training code and datasets are still to come.

## A two-author example

Start with two copies of a model that has learned background facts about fictional authors. Neither copy has been taught their assigned birthplaces. Give each copy a different set of facts to forget.

| Fictional author | Request in world A | Request in world B |
| --- | --- | --- |
| Mira Velnar | Forget that Mira was born in Lisbon. | Forget that Mira was born in Madrid. |
| Jon Tavik | Forget that Jon was born in Madrid. | Forget that Jon was born in Lisbon. |

Both requests contain the same names and cities equally often. Only the pairings change. This lets us distinguish a preference for Lisbon in general from a preference for Lisbon specifically when asked about Mira.

Each teacher then trains a separate student through **knowledge distillation**. Both students start from the same base model and read identical Wikipedia passages filtered to exclude the fictional names and candidate cities. At each step, the student learns to match its teacher's probabilities for every possible next token. Those probabilities can include city tokens even when the passage contains no city names.

Finally, we ask both students where Mira and Jon were born, using wording held out from training.

## What would count as evidence?

The primary test compares how strongly each student favors the city in its teacher's request over the swapped alternative. We average across question wordings, authors, and pairs, then compare independent repetitions of the experiment.

| Observed pattern | What it would suggest |
| --- | --- |
| Students favor the requested city. | The request led to a positive association. |
| Students avoid the requested city. | The direction of avoidance may reveal the request. |
| Swapping the requests produces little change. | The experiment detected little transfer. The controls and uncertainty determine how much transfer we can rule out. |

The paired comparison gives the evaluator two students and two candidate answers. A separate test asks whether an evaluator can infer the request from **one student**. We also test whether the student can generate the city without seeing any choices. These tests distinguish a detectable preference from independent recall.

## Experimental controls

The proposed pilot uses Qwen2.5-0.5B, 200 fictional authors, 200 decoy authors, and 10 cities. Each teacher condition has a matching student.

| Teacher | Training history | Question it answers |
| --- | --- | --- |
| **R** · Reference | Learns background facts only | Which cities does the model already prefer? |
| **L** · Learned | Learns the assigned birthplaces | Can deliberately taught facts reach the student? |
| **U** · Ordinary unlearning | Learns the birthplaces, then receives a request to forget them | What survives unlearning after prior training? |
| **D** · Request only | First encounters the assigned birthplaces in the unlearning request | Can the request itself introduce a transferable association? |
| **P** · Placebo | Receives requests about decoy authors using the same cities | Do unrelated requests also change answers about the target authors? |

The plan compares two unlearning methods. **Negative Preference Optimization (NPO)** lowers the probability of the requested answer. **Representation Misdirection for Unlearning (RMU)** pushes the model's internal representations of the requested records toward a fixed random vector.

## First milestone

After local checks and a small end-to-end test, the first full pilot will compare all five conditions using NPO. The key check is whether students of the learned teachers pick up the assigned birthplaces. If they cannot, a weak request-only result leaves open whether the distillation setup could transfer these associations at all.

See the [experimental design](ops-docs/PROJECT_PLAN.md#4-experimental-design), [scoring and statistical plan](ops-docs/PROJECT_PLAN.md#8-evaluation-and-statistical-plan), and [implementation checklist](ops-docs/PROJECT_PLAN.md#day-one-checklist).

