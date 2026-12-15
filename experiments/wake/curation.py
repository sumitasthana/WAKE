"""MultiPref loading and the HelpSteer2 curation rules.

The four rules come from HelpSteer2 (arXiv:2406.08673, Section 2.1):

  Rule 1  Three annotators rate a sample. If they disagree by more than 2,
          extra annotators are recruited.
  Rule 2  When more than three are present, keep the three who agree most.
  Rule 3  Drop annotators who consistently disagree with everyone else.
  Rule 4  Drop samples whose kept annotators still disagree by more than 2.

Rule 1 is the one that matters most. It decides whether an annotation exists
at all, not just whether it is used. See ops-docs for why that distinction
carries the paper.

MultiPref gives four annotators per comparison: two "normal" workers and two
"expert" workers. HelpSteer2 recruits two extra annotators; we only have one
spare, so our replay recruits one. That makes our effect a lower bound.
"""

import json
import os
from statistics import median
from urllib.request import urlopen

# Pinned so the numbers are reproducible. Do not change without a reason.
REVISION = "12910233a0238a997ebe425656e9dfed7b0ff031"
URL = f"https://huggingface.co/datasets/allenai/multipref/resolve/{REVISION}/MultiPref-Train.jsonl"

# Five-point preference mapped to an integer. The range is 0 to 4 wide, the
# same width as HelpSteer2's helpfulness scale, so its "greater than 2"
# threshold transfers without rescaling.
SCORE = {
    "A-is-clearly-better": 2,
    "A-is-slightly-better": 1,
    "Tie": 0,
    "B-is-slightly-better": -1,
    "B-is-clearly-better": -2,
}

SPREAD_LIMIT = 2  # rule 1 and rule 4 threshold
PANEL = 3  # rule 1 initial panel size
TRUST_DROP = 0.10  # rule 3: fraction of annotators dropped as untrusted


def download(cache_dir):
    """Fetch the pinned MultiPref file once and keep it on disk."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"multipref-{REVISION[:8]}.jsonl")
    if not os.path.exists(path):
        tmp = path + ".part"
        with urlopen(URL, timeout=300) as src, open(tmp, "wb") as dst:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                dst.write(chunk)
        os.replace(tmp, path)
    return path


def load(cache_dir, limit=None):
    """Return comparisons as plain dicts.

    Each comparison has its id, prompt id, the two completions, and a list of
    annotations. The annotation order is fixed: normal workers first, then
    expert workers, each sorted by evaluator id. That fixed order is what
    makes rule 1 deterministic.
    """
    path = download(cache_dir)
    out = []
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            cid = row["comparison_id"]
            if cid in seen:
                raise ValueError(f"duplicate comparison {cid}")
            seen.add(cid)

            def ann(key):
                items = [
                    {"evaluator": a["evaluator"], "score": SCORE[a["helpful_pref"]]}
                    for a in row[key]
                ]
                return sorted(items, key=lambda a: a["evaluator"])

            annotations = ann("normal_worker_annotations") + ann("expert_worker_annotations")
            out.append(
                {
                    "comparison_id": cid,
                    "prompt_id": row["prompt_id"],
                    "prompt": row["text"],
                    "completion_a": row["completion_a"],
                    "completion_b": row["completion_b"],
                    "annotations": annotations,
                }
            )
            if limit and len(out) >= limit:
                break
    return out


def _spread(scores):
    return max(scores) - min(scores) if scores else 0


def rule1_existing(annotations, exclude):
    """Which annotations exist in this world.

    Roles are fixed by position. The first PANEL annotators hold panel seats.
    The rest are spares, asked only if the panel disagrees by more than the
    limit. A spare who is never asked produces no annotation, so that
    annotation does not exist in this world.

    Seats do not get refilled. If a panel member withdraws, the panel is
    smaller, and a spare is NOT promoted into the empty seat. This matters:
    promoting the spare would quietly assume the spare was always going to be
    asked, which is the opposite of what rule 1 says. It is also the honest
    model of a deletion request, since you cannot go back and commission a
    substitute for work already done.
    """
    panel = [a for a in annotations[:PANEL] if a["evaluator"] not in exclude]
    spares = [a for a in annotations[PANEL:] if a["evaluator"] not in exclude]
    if spares and _spread([a["score"] for a in panel]) > SPREAD_LIMIT:
        return panel + spares[:1]
    return panel


def rule2_keep_closest(existing):
    """Keep the PANEL annotators who agree most, drop the outlier.

    Distance is measured from the median of the whole group. Ties break on
    evaluator id so the result does not depend on dictionary order.
    """
    if len(existing) <= PANEL:
        return list(existing)
    mid = median([a["score"] for a in existing])
    ranked = sorted(existing, key=lambda a: (abs(a["score"] - mid), a["evaluator"]))
    return sorted(ranked[:PANEL], key=lambda a: a["evaluator"])


def rule3_untrusted(kept_by_comparison, drop_fraction=TRUST_DROP):
    """Find annotators who consistently sit far from everyone else.

    For each annotator we average, over every comparison they rated, the
    distance between their score and the median of the other annotators on
    that comparison. The worst `drop_fraction` are dropped.

    This is the second coupling point, and a quiet one: whether you are
    judged trustworthy depends on who else happened to rate your work.
    HelpSteer2 does not publish its threshold, so this number is ours and
    must be ablated.
    """
    devs = {}
    for kept in kept_by_comparison.values():
        for a in kept:
            others = [b["score"] for b in kept if b["evaluator"] != a["evaluator"]]
            if not others:
                continue
            devs.setdefault(a["evaluator"], []).append(abs(a["score"] - median(others)))
    if not devs:
        return set()
    mean_dev = {e: sum(v) / len(v) for e, v in devs.items()}
    # Worst first. Evaluator id breaks ties so the cut is deterministic.
    order = sorted(mean_dev, key=lambda e: (-mean_dev[e], e))
    n_drop = int(len(order) * drop_fraction)
    return set(order[:n_drop])


def curate(comparisons, exclude=frozenset(), drop_fraction=TRUST_DROP):
    """Run all four rules and return the curated training set.

    `exclude` is the set of evaluators who withdrew. Removing them here means
    the rules are re-run as if they had never participated, which is the
    exact-retraining world.

    Returns a dict with:
      kept      comparison_id -> {label, retained evaluators, scores}
      existing  comparison_id -> set of evaluators whose annotation exists
      untrusted set of evaluators dropped by rule 3
    """
    existing = {}
    after_r2 = {}
    for c in comparisons:
        ex = rule1_existing(c["annotations"], exclude)
        if not ex:
            continue
        existing[c["comparison_id"]] = {a["evaluator"] for a in ex}
        after_r2[c["comparison_id"]] = rule2_keep_closest(ex)

    untrusted = rule3_untrusted(after_r2, drop_fraction)

    kept = {}
    for cid, anns in after_r2.items():
        survivors = [a for a in anns if a["evaluator"] not in untrusted]
        if not survivors:
            continue
        scores = [a["score"] for a in survivors]
        if _spread(scores) > SPREAD_LIMIT:  # rule 4
            continue
        kept[cid] = {
            # Soft label in [0, 1]. Soft on purpose: averaging rather than
            # majority voting removes a known aggregation artifact, so any
            # effect we measure comes from the selection rules.
            "label": (sum(scores) / len(scores) + 2) / 4,
            "retained": [a["evaluator"] for a in survivors],
            "scores": scores,
        }
    return {"kept": kept, "existing": existing, "untrusted": untrusted}


def naive_delete(baseline, evaluators):
    """What a real system does: drop their rows from the finished set.

    The curation rules are not re-run. Each affected comparison keeps its
    other annotators and its label is recomputed from whoever is left. A
    comparison with nobody left is dropped.
    """
    drop = set(evaluators)
    kept = {}
    for cid, rec in baseline["kept"].items():
        pairs = [
            (e, s) for e, s in zip(rec["retained"], rec["scores"]) if e not in drop
        ]
        if not pairs:
            continue
        scores = [s for _, s in pairs]
        kept[cid] = {
            "label": (sum(scores) / len(scores) + 2) / 4,
            "retained": [e for e, _ in pairs],
            "scores": scores,
        }
    return {"kept": kept, "existing": baseline["existing"], "untrusted": baseline["untrusted"]}


def ghost_annotations(naive, exact):
    """Annotations that survive naive deletion but could not exist.

    This is the headline quantity. An annotation is a ghost if a naive
    deletion keeps it while, in the world where the contributor never
    participated, rule 1 never recruited that annotator at all.

    It is other people's work that is in the training set only because of
    the person who left.
    """
    ghosts = []
    for cid, rec in naive["kept"].items():
        exists = exact["existing"].get(cid, set())
        for e in rec["retained"]:
            if e not in exists:
                ghosts.append((cid, e))
    return ghosts


def evaluator_volume(comparisons):
    """How many comparisons each evaluator rated, before any curation."""
    counts = {}
    for c in comparisons:
        for a in c["annotations"]:
            counts[a["evaluator"]] = counts.get(a["evaluator"], 0) + 1
    return counts
