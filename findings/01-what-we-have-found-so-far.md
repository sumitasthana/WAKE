# What we have found so far

December 2026. Written in plain words on purpose.

Every number here names the run it came from. All runs are saved in the
`uncle-experiments` bucket under `wake/runs/`, with the settings, the log and
the tables.

| run | what it produced |
|---|---|
| `20261215-230330_gate0` | all 227 labellers, one at a time |
| `20261215-230429_gate0` | the strict setting of the trust rule |
| `20261215-230443_gate0` | the middle setting |
| `20261215-230456_gate0` | the loose setting |
| `20261216-010728_gate0` | groups of 2, 5, 10 and 20, with ranges |
| `20261216-011051_gate1` | the model side, with ranges |

---

## The two questions

We are asking what happens when a person who helped label data asks to be
deleted.

**Question one. If a labeller is deleted, does the training data really
change?**

**Question two. If the data changes, does the trained model change?**

Question two only matters if question one is yes.

---

## Background: what the labelling rules do

The data is a set of comparisons. Each one shows a question and two answers,
and a person says which answer is better.

Three people look at each comparison. There is a rule: **if those three
disagree too much, a fourth person is called in.** Then the three who agree
most are kept, and the rest are thrown away.

That rule is the whole story, so it is worth saying slowly.

The fourth person is only there **because** the first three disagreed. If one
of those first three had never taken part, the disagreement might not have
happened, and the fourth person would never have been called.

---

## Finding one: yes, and it takes other people's work with it

**For 186 of the 227 labellers, deleting them properly changes the data.**
(`20261215-230330_gate0`, every labeller tested one at a time.)

That part is not surprising. This next part is.

When you delete one person properly, **some of other people's work has to go
too.** Not the deleted person's rows. Other people's rows.

Those rows belong to the fourth person who was only called in because of the
disagreement. Take the first person away, no disagreement, no phone call, no
fourth opinion. That opinion was never created.

We call those rows **ghosts**. The biggest labeller, `thirsty_northcutt`,
leaves 119 of them.

### Why ghosts cannot be fixed by keeping better records

This is the important part.

If you delete someone and accidentally throw away work you should have kept,
you can put it back. You kept a copy.

A ghost is the opposite. It is work that **should not exist** in the world
where the person never took part, but it does exist in your files, because
in the real world they did take part and the fourth person was called.

You cannot un-create it by having better records. The only honest version of
the data is one where that work was never collected, and no amount of careful
record keeping gets you there.

### It is not an accident of one setting

One rule in our copy of the pipeline is a guess, because the original paper
does not say what they used: the rule that drops labellers who disagree with
everyone too often. We tried three settings for it.

| setting of the trust rule | ghosts left by `thirsty_northcutt` |
|---|---|
| strict (drop worst 5%) | 125 |
| middle (drop worst 10%) | 119 |
| loose (drop worst 20%) | 100 |

The exact number moves. Ghosts never go away. That matters, because if the
finding only showed up at one setting, it would be an artefact of our guess.

### What happens when several people leave together

Deletion requests do not arrive one at a time. A policy change or a dispute
with a labelling vendor can remove many people at once. So we tried groups.

| people leaving together | ghost rows | 95% range |
|---|---|---|
| 2 | 68 | 49 to 91 |
| 5 | 144 | 121 to 167 |
| 10 | 237 | 204 to 271 |
| 20 | 443 | 400 to 489 |

(`20261216-010728_gate0`, ten random picks at each size.)

The ranges are explained below. The short version: the ranges do not overlap
between rows, so the growth is real and not luck.

**One honest correction.** Before running this we wrote down that the damage
would grow *faster* than the number of people. It does not. It grows a little
*slower*:

| people leaving | ghosts each |
|---|---|
| 2 | 34 |
| 5 | 29 |
| 10 | 24 |
| 20 | 22 |

Once you see it, it makes sense. If two people sat on the same panel, the
fourth person was only called in once between them. Their damage overlaps
instead of stacking.

We wrote the prediction down first and it was wrong. That goes in the paper.

---

## What "95% range" means

Every number in the group table is an average over ten random picks of which
people leave. A different ten picks would give a slightly different average.

The range says where the true average would sit if we did the whole thing
again and again. It is found by a method called the **bootstrap**: take the
ten results, draw ten of them again with repeats allowed, average those, do
that two thousand times, and keep the middle 95%.

A narrow range means we know the number well. A wide one means we do not.

For a single person leaving there is no range, because nothing is sampled.
We delete that one person and count. The answer is exact.

---

## Finding two: we can see the effect in a model, but only barely

Before measuring whether a real deletion changes a model, we had to check our
measuring tool works.

Think of a bathroom scale. Before weighing a letter, put a 10 kg weight on
it. If the scale cannot see 10 kg, weighing the letter is pointless.

### The wobble

Every model comes out slightly different, even trained on identical data,
because training starts from random numbers. Call this the **wobble**.

We trained ten models on identical data and measured it. On held-out
comparisons the models had never seen, two of them disagree about which
answer wins **11.7% of the time** (range 10.9% to 12.5%).

That wobble is the unit everything else is measured in. An effect worth
anything has to be clearly bigger than it.

### The fake labeller

We invented a labeller with an obvious habit: always pick the longer answer.
We put them into the data, trained models, then removed them properly and
trained again.

We also did the same with a **real** labeller of similar size, as a
comparison. If removing anybody moves the model by about the same amount, we
have learned nothing about the fake one.

| what we removed | disagreement caused | in wobbles | 95% range |
|---|---|---|---|
| the fake labeller | 16.2% | 1.38 | 1.32 to 1.45 |
| a real labeller | 13.3% | 1.13 | 1.09 to 1.18 |

(`20261216-011051_gate1`, ten random starts, 2,030 held-out comparisons. The
real labeller used for comparison is `clever_bardeen`, who has 822 rows.)

**The fake labeller really is ahead.** The gap between the two is 0.25
wobbles, range 0.19 to 0.32. That range does not touch zero, so the
difference is not luck.

### So what is wrong with it

We needed 3 wobbles. We got 1.38.

And here is the thing worth understanding, because it decides what to do
next: **the range around 1.38 is very narrow, from 1.32 to 1.45.**

That means we are not unsure. We know the number well. Running more models
with more random starts would narrow that range a little further, and would
not move 1.38 anywhere near 3.

The problem is not measurement error. The effect really is this small.

### Why that is bad news for question two

Look at how big the fake labeller was.

They touched **3,076 of 10,461 comparisons**, 29% of the whole dataset, and
every one of those labels was forced.

That is not a person. That is a wrecking ball. And it moves the model by 1.38
wobbles.

From finding one, a real person leaving changes 5% to 15% of the data, and
far more gently than forcing every label.

So a real deletion would move the model by well under one wobble. We would
not see it.

That is not fixed by better settings. We checked three things that could
have explained it away:

| guess | result |
|---|---|
| the model is undertrained | no: 30, 120 and 400 rounds all give the same wobble |
| it needs a regulariser | no: that makes the wobble bigger, not smaller |
| the wobble is coin flips on comparisons the model has no opinion about | partly true, but it does not rescue the result |

That third one is worth a note. Most of the wobble happens on comparisons
where the model genuinely cannot tell the two answers apart. If we only count
the comparisons the model is sure about, the wobble drops a lot.

That looked like a way out, and it gave 3.1 wobbles, which passes. **We threw
that number away**, because we had picked the "sure" comparisons using the
very models we were testing. Picking them with a separate set of models
instead gives 1.6, and the real labeller stays flat. The 3.1 was an illusion
created by the way we chose what to look at.

---

## Where this leaves us

**Finding one is solid.** It is exact, it holds under every setting we tried,
and it needs no model at all.

**Finding one alone is not a paper.** Our own design document says so:

> If nothing clears, the paper is the taxonomy and the impossibility argument
> alone, and we should ask whether that is enough before writing it. My view
> is that it is not enough for a top venue on its own.

**Finding two says our current measuring tool is too blunt** for the question
we actually want to answer, which is whether a real deletion reaches the
model.

---

## Two things I got wrong, written down on purpose

**The 3 wobble bar is not from the design document.** I put it in the code and
then said several times that it had been written down in advance. It had not.
The design document asks for something weaker: that the fake labeller is
"detected outside the seed floor", which it is, and sets a bar of 2 wobbles
for the later stage. The number 3 was mine.

**The growth prediction was wrong**, as described above. Written down before
the run, contradicted by the run.

---

## What has not been done

- the main experiment is still not run: real people leaving, in groups, and
  what that does to a model
- the measuring tool is a small scorer sitting on frozen features, not a
  properly fine-tuned reward model
- nothing has been tested on the actual chatbot a user would talk to
- the legal question is still unchecked, and it carries the motivation: is a
  paid labeller's work personal data they can withdraw, or the vendor's
  property
