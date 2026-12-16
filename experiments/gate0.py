"""Gate 0: does a withdrawal change the curated data at all?

No model, no GPU. Pure Python over the MultiPref records.

For each withdrawing contributor we build two worlds:

  exact   remove them from the raw records and run all four rules again
  naive   take the finished training set and drop their rows

and count the difference. The headline number is the ghost count: other
people's annotations that survive naive deletion but could never have existed
in the exact world, because rule 1 would not have recruited them.

Prior work (arXiv:2610.33426) shows that curation makes naive deletion the
wrong operation when selection chooses among records that exist, and gives a
retention contract that repairs it. Ghosts are the part no retention contract
can repair, because the annotation was never produced. That is why this count
is the paper's novelty and not merely a feasibility check.

    python gate0.py                 full run, all 227 evaluators
    python gate0.py --top 20        the 20 highest-volume contributors
    python gate0.py --limit 500     smoke test on 500 comparisons
"""

import argparse
import random

from wake import curation as cu
from wake.common import Run, cache_dir, mean_ci, pm


def baseline_stats(comparisons, drop_fraction):
    """Rule-by-rule counts, for the calibration check against HelpSteer2."""
    total = sum(len(c["annotations"]) for c in comparisons)
    existing = after_r2 = 0
    kept_map = {}
    for c in comparisons:
        ex = cu.rule1_existing(c["annotations"], frozenset())
        existing += len(ex)
        keep = cu.rule2_keep_closest(ex)
        after_r2 += len(keep)
        kept_map[c["comparison_id"]] = keep
    untrusted = cu.rule3_untrusted(kept_map, drop_fraction)
    after_r3 = sum(
        len([a for a in v if a["evaluator"] not in untrusted]) for v in kept_map.values()
    )
    return {
        "annotations_collected": total,
        "after_rule1_exist": existing,
        "after_rule2_kept": after_r2,
        "after_rule3_kept": after_r3,
        "untrusted_evaluators": len(untrusted),
    }


def compare(baseline, comparisons, withdrawers):
    """One withdrawal: build both worlds and measure the difference."""
    exact = cu.curate(comparisons, exclude=frozenset(withdrawers))
    naive = cu.naive_delete(baseline, withdrawers)

    e_ids, n_ids = set(exact["kept"]), set(naive["kept"])
    both = e_ids & n_ids
    relabelled = sum(
        1 for cid in both if abs(exact["kept"][cid]["label"] - naive["kept"][cid]["label"]) > 1e-9
    )
    ghosts = cu.ghost_annotations(naive, exact)
    differing = len(e_ids ^ n_ids) + relabelled
    base_n = len(baseline["kept"]) or 1
    return {
        "exact_comparisons": len(e_ids),
        "naive_comparisons": len(n_ids),
        "only_in_naive": len(n_ids - e_ids),
        "only_in_exact": len(e_ids - n_ids),
        "relabelled": relabelled,
        "differing": differing,
        "differing_pct": round(100.0 * differing / base_n, 3),
        "ghosts": len(ghosts),
        "ghost_evaluators": len({e for _, e in ghosts}),
        "trust_changed": len(exact["untrusted"] ^ baseline["untrusted"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke test on N comparisons")
    ap.add_argument("--top", type=int, default=0, help="top N evaluators by volume (0 = all)")
    ap.add_argument("--trust", type=float, default=cu.TRUST_DROP, help="rule 3 drop fraction")
    ap.add_argument("--group-sizes", type=int, nargs="*", default=[2, 5, 10, 20])
    ap.add_argument("--group-draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    run = Run("gate0", vars(a))
    rng = random.Random(a.seed)

    comparisons = cu.load(cache_dir(), limit=a.limit)
    volume = cu.evaluator_volume(comparisons)
    run.log.info("loaded %d comparisons, %d evaluators", len(comparisons), len(volume))

    stats = baseline_stats(comparisons, a.trust)
    baseline = cu.curate(comparisons, drop_fraction=a.trust)
    n_base = len(baseline["kept"])
    dropped_r4 = len(stats_existing := baseline["existing"]) - n_base

    run.table(
        "Dataset and curation",
        ["quantity", "value"],
        [
            ["comparisons", len(comparisons)],
            ["evaluators", len(volume)],
            ["annotations collected", stats["annotations_collected"]],
            ["exist after rule 1", stats["after_rule1_exist"]],
            ["kept after rule 2", stats["after_rule2_kept"]],
            ["kept after rule 3", stats["after_rule3_kept"]],
            ["untrusted evaluators", stats["untrusted_evaluators"]],
            ["comparisons entering training", n_base],
            ["comparisons dropped by rules 3 and 4", dropped_r4],
        ],
    )

    excl = 100.0 * (1 - stats["after_rule3_kept"] / max(stats["annotations_collected"], 1))
    r4_pct = 100.0 * dropped_r4 / max(len(stats_existing), 1)
    run.table(
        "Calibration against HelpSteer2's reported figures",
        ["quantity", "ours", "HelpSteer2 reports"],
        [
            ["annotations excluded", f"{excl:.1f}%", "~50%"],
            ["samples dropped after rule 2", f"{r4_pct:.1f}%", "~10%"],
        ],
        note="A wide gap means the rule replay is wrong, not that the finding is interesting.",
    )

    # Single withdrawals.
    ranked = sorted(volume, key=lambda e: (-volume[e], e))
    targets = ranked[: a.top] if a.top else ranked
    rows, per_eval = [], []
    with_ghosts = 0
    max_pct = 0.0
    for ev in run.progress(targets, f"single withdrawals ({len(targets)})"):
        r = compare(baseline, comparisons, [ev])
        per_eval.append([ev, volume[ev]] + [r[k] for k in
                        ("differing", "differing_pct", "ghosts", "only_in_naive",
                         "only_in_exact", "relabelled", "trust_changed")])
        with_ghosts += r["ghosts"] > 0
        max_pct = max(max_pct, r["differing_pct"])
        rows.append((ev, r))

    run.save_csv(
        "per_evaluator.csv",
        ["evaluator", "volume", "differing", "differing_pct", "ghosts", "only_in_naive",
         "only_in_exact", "relabelled", "trust_changed"],
        per_eval,
    )

    top_rows = sorted(rows, key=lambda x: -x[1]["ghosts"])[:10]
    run.table(
        "Ten contributors whose withdrawal leaves the most ghosts",
        ["evaluator", "rated", "differing", "% of set", "ghosts", "trust flips"],
        [[e, volume[e], r["differing"], r["differing_pct"], r["ghosts"], r["trust_changed"]]
         for e, r in top_rows],
        note="ghosts = annotations by other people that survive naive deletion "
             "but could not exist once this contributor is removed.",
    )

    # Group withdrawals. Cheap here, and the case we expect to matter.
    group_rows = []
    pool = ranked[: max(50, a.top or 50)]
    for size in a.group_sizes:
        if size > len(pool):
            continue
        acc = []
        for _ in run.progress(range(a.group_draws), f"groups of {size}"):
            acc.append(compare(baseline, comparisons, rng.sample(pool, size)))
        # Each size is an average over random draws, so it needs an interval.
        # A single contributor's row does not: that one is counted, not sampled.
        cell = lambda k, p=1: pm(mean_ci([d[k] for d in acc], seed=size), p)
        group_rows.append([size, cell("differing"), cell("differing_pct", 3),
                           cell("ghosts"), cell("trust_changed")])
    if group_rows:
        run.table(
            "Group withdrawal, averaged over draws",
            ["contributors", "differing", "% of set", "ghosts", "trust flips"],
            group_rows,
            note=f"{a.group_draws} random draws per size, from the {len(pool)} "
                 "highest-volume contributors. Square brackets hold the 95% "
                 "interval over those draws: a different set of contributors "
                 "leaving would land somewhere in there.",
        )

    # Gate decision.
    ghost_ok = with_ghosts >= 5
    size_ok = max_pct >= 1.0
    status = "PASS" if (ghost_ok and size_ok) else "FAIL"
    run.table(
        "Gate 0 decision",
        ["criterion", "required", "observed", "result"],
        [
            ["contributors leaving ghosts", ">= 5", with_ghosts, "pass" if ghost_ok else "fail"],
            ["largest share of set differing", ">= 1.0%", f"{max_pct:.3f}%",
             "pass" if size_ok else "fail"],
        ],
    )

    summary = (f"{with_ghosts}/{len(targets)} contributors leave ghosts; "
               f"largest difference {max_pct:.3f}% of the training set")
    run.finish(status, summary, {
        "baseline": stats, "baseline_comparisons": n_base,
        "with_ghosts": with_ghosts, "max_differing_pct": max_pct,
        "singles": {e: r for e, r in rows}, "groups": group_rows,
    })
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
