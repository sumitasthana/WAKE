"""Checks for the parts that would fail quietly.

Plain asserts, no framework. Run before trusting a result:

    python test_wake.py            fast, offline
    python test_wake.py --e2e      also runs Gate 1 end to end on fake features

The offline checks need no network and no GPU. The end-to-end check needs the
MultiPref file, which it will download once and cache.
"""

import os
import sys
import tempfile

import numpy as np
import torch

from wake import curation as cu
from wake import model as M


def comparison(cid, prompt_id, scores, a_len=100, b_len=50):
    """A comparison with four annotators named e0 to e3, in panel order."""
    return {
        "comparison_id": cid,
        "prompt_id": prompt_id,
        "prompt": "p",
        "completion_a": "a" * a_len,
        "completion_b": "b" * b_len,
        "annotations": [{"evaluator": f"e{i}", "score": s} for i, s in enumerate(scores)],
    }


def test_spare_is_only_asked_on_disagreement():
    """Rule 1: the spare exists only when the panel disagrees."""
    agree = comparison("c1", "p1", [1, 1, 1, 2])
    assert [a["evaluator"] for a in cu.rule1_existing(agree["annotations"], frozenset())] \
        == ["e0", "e1", "e2"]

    disagree = comparison("c2", "p1", [2, 2, -2, 0])
    assert [a["evaluator"] for a in cu.rule1_existing(disagree["annotations"], frozenset())] \
        == ["e0", "e1", "e2", "e3"]


def test_spare_is_not_promoted_into_an_empty_seat():
    """The bug that made ghosts impossible.

    If a panel member withdraws, the seat stays empty. Promoting the spare
    would assume the spare was always going to be asked, which is the
    opposite of what rule 1 says.
    """
    c = comparison("c1", "p1", [2, 2, -2, 0])
    # e0 and e1 agree, so without e2 the panel never disagrees.
    left = cu.rule1_existing(c["annotations"], frozenset({"e2"}))
    assert [a["evaluator"] for a in left] == ["e0", "e1"], left
    assert "e3" not in {a["evaluator"] for a in left}


def test_ghosts_appear_where_recruitment_depended_on_the_withdrawer():
    """The headline quantity, on a case built by hand.

    e2 disagrees with e0 and e1, so e3 is recruited. Remove e2 and e3 was
    never asked, yet a naive deletion keeps e3's annotation.
    """
    rows = [comparison(f"c{i}", f"p{i}", [2, 2, -2, 2]) for i in range(20)]
    base = cu.curate(rows, drop_fraction=0.0)
    assert base["kept"], "nothing survived rule 4; the fixture is wrong"

    exact = cu.curate(rows, exclude=frozenset({"e2"}), drop_fraction=0.0)
    naive = cu.naive_delete(base, ["e2"])
    ghosts = cu.ghost_annotations(naive, exact)
    assert ghosts, "e3 should be a ghost on every comparison"
    assert {e for _, e in ghosts} == {"e3"}, ghosts


def test_removing_the_spare_leaves_no_ghosts():
    """A contributor who only ever sat in the spare seat changes nothing else."""
    rows = [comparison(f"c{i}", f"p{i}", [2, 2, -2, 2]) for i in range(20)]
    base = cu.curate(rows, drop_fraction=0.0)
    exact = cu.curate(rows, exclude=frozenset({"e3"}), drop_fraction=0.0)
    naive = cu.naive_delete(base, ["e3"])
    assert cu.ghost_annotations(naive, exact) == []


def test_trust_rule_depends_on_who_else_rated():
    """Rule 3 is the second coupling point, so it must move when others leave."""
    rows = [comparison(f"c{i}", f"p{i}", [2, 2, 2, 2]) for i in range(8)]
    rows += [comparison(f"d{i}", f"q{i}", [2, 2, -2, 2]) for i in range(8)]
    with_all = cu.curate(rows, drop_fraction=0.25)["untrusted"]
    without = cu.curate(rows, exclude=frozenset({"e2"}), drop_fraction=0.25)["untrusted"]
    assert with_all != without, (with_all, without)


def test_soft_label_is_the_mean_rescaled():
    rows = [comparison("c1", "p1", [2, 1, 0, 0])]
    kept = cu.curate(rows, drop_fraction=0.0)["kept"]["c1"]
    assert kept["scores"] == [2, 1, 0]
    assert abs(kept["label"] - ((1.0) + 2) / 4) < 1e-9


def test_head_learns_a_signal_that_is_there():
    """Guards the training defaults.

    At 8 epochs and lr 1e-3 this reached 0.735 and two seeds agreed no better
    than a coin toss, which destroys the noise floor the gates depend on.
    """
    rng = np.random.default_rng(0)
    n, d = 4000, 32
    a = rng.normal(size=(n, d)).astype(np.float32)
    b = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d).astype(np.float32)
    y = (a @ w > b @ w).astype(np.float32)
    T = torch.tensor
    h = M.train_head(T(a[:3000]), T(b[:3000]), T(y[:3000]), 0, d, 30, 1e-2, "cpu")
    acc = float(np.mean((M.margins(h, T(a[3000:]), T(b[3000:])) > 0) == (y[3000:] > 0.5)))
    assert acc > 0.9, f"head only reached {acc:.3f}; the defaults are too weak"


def test_paired_distance_differs_from_unpaired():
    """Seeds must be matched across conditions, not pooled.

    Two models from the same seed are far closer than two from different
    seeds. Dividing one by the other would hide any real effect.
    """
    rng = np.random.default_rng(0)
    runs_a = [rng.normal(size=200) for _ in range(4)]
    runs_b = [m + rng.normal(size=200) * 0.01 for m in runs_a]
    within = M.mean_distance(runs_a)["margin_shift"]
    across = M.mean_distance(runs_a, runs_b)["margin_shift"]
    assert across < within / 10, (across, within)


def test_split_does_not_leak_prompts():
    rows = [comparison(f"c{i}", f"p{i // 3}", [1, 1, 1, 1]) for i in range(60)]
    train, test = M.split_by_prompt(rows, 0.2, 0)
    by_id = {c["comparison_id"]: c["prompt_id"] for c in rows}
    assert train and test
    assert not ({by_id[c] for c in train} & {by_id[c] for c in test})


def test_r2_does_nothing_when_it_is_not_configured():
    """Gate 0 runs offline on a laptop. No bucket must mean no error."""
    from wake import r2

    saved = {k: os.environ.pop(k, None)
             for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID",
                       "R2_SECRET_ACCESS_KEY", "R2_BUCKET")}
    r2._loaded = True  # stop configured() reading a real .env back in
    try:
        assert not r2.configured()
        assert r2.push(".", "runs/x") == 0
        assert r2.pull("runs/x", tempfile.mkdtemp()) == 0
        assert r2.push_file(__file__, "cache/x") is False
        assert r2.pull_file("cache/x", os.path.join(tempfile.mkdtemp(), "x")) is False
        assert "R2 off" in r2.status()
    finally:
        r2._loaded = False
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_r2_keys_keep_the_project_prefix_and_the_folder_shape():
    """A nested local file must land at wake/<prefix>/<same nested path>."""
    from wake import r2

    sent, meta = {}, {}

    class Body:
        def __init__(self, data):
            self.data = data

        def read(self, n):
            out, self.data = self.data[:n], self.data[n:]
            return out

        def close(self):
            pass

    class Stub:
        corrupt = False

        def upload_file(self, local, bucket, key, ExtraArgs=None):
            data = open(local, "rb").read()
            sent[key] = b"wrong" if self.corrupt else data
            meta[key] = (ExtraArgs or {}).get("Metadata", {})

        def download_file(self, bucket, key, dest):
            open(dest, "wb").write(sent[key])

        def get_object(self, Bucket, Key):
            return {"Body": Body(sent[Key])}

        def head_object(self, Bucket, Key):
            return {"Metadata": meta.get(Key, {})}

        def get_paginator(self, _):
            class P:
                def paginate(self, Bucket, Prefix):
                    return [{"Contents": [
                        {"Key": k, "Size": len(v)}
                        for k, v in sent.items() if k.startswith(Prefix)]}]
            return P()

    for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
        os.environ[k] = "x"
    real = r2._client
    stub = Stub()
    r2._client = lambda: stub
    try:
        src = tempfile.mkdtemp()
        os.makedirs(os.path.join(src, "deep"))
        open(os.path.join(src, "deep", "a.txt"), "w").write("hello")
        assert r2.push(src, "runs/20261214_gate0", quiet=True) == 1
        assert "wake/runs/20261214_gate0/deep/a.txt" in sent

        back = tempfile.mkdtemp()
        assert r2.pull("runs/20261214_gate0", back, quiet=True) == 1
        assert open(os.path.join(back, "deep", "a.txt")).read() == "hello"
        # a second pull skips what is already there at the same size
        assert r2.pull("runs/20261214_gate0", back, quiet=True) == 0

        # an upload that does not arrive whole must raise, not pass quietly
        stub.corrupt = True
        try:
            r2.push(src, "runs/bad", quiet=True)
            raise AssertionError("a corrupted upload was accepted")
        except ValueError:
            pass
    finally:
        r2._client = real
        for k in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID",
                  "R2_SECRET_ACCESS_KEY", "R2_BUCKET"):
            os.environ.pop(k, None)


def test_feature_cache_is_written_at_the_name_it_was_given():
    """numpy appends .npz to a name that lacks it, which broke the rename."""
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "emb_test_abc.npz")
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, a=np.zeros(3))
    os.replace(tmp, path)
    assert os.path.exists(path)
    assert np.load(path)["a"].shape == (3,)


def test_infinite_features_stop_the_run():
    """One inf turned every Gate 1 number into nan and still printed 0.72."""
    good = np.ones((4, 3), dtype=np.float32)
    M._check_finite(good, "fine")  # must not raise

    bad = good.copy()
    bad[2, 1] = np.inf
    try:
        M._check_finite(bad, "test features")
        raise AssertionError("an infinite value was accepted")
    except ValueError as e:
        assert "inf or nan" in str(e)

    # This is what used to happen next, and why it has to stop earlier:
    # centring a column that holds an inf makes the whole column nan, every
    # margin nan, and every seed comparison count as a flip.
    centred, _ = M.standardise(bad, bad)
    assert np.isnan(centred[:, 1]).all()
    assert np.sign(np.nan) != np.sign(np.nan)


def test_interval_narrows_with_more_data_and_is_absent_when_tiny():
    from wake.common import mean_ci, pm

    rng = np.random.default_rng(0)
    wide = mean_ci(rng.normal(10, 3, 20).tolist())
    narrow = mean_ci(rng.normal(10, 3, 500).tolist())
    assert (wide[2] - wide[1]) > (narrow[2] - narrow[1])
    assert wide[1] < 10 < wide[2]

    # Two numbers cannot support an interval, so none is invented.
    point, lo, hi = mean_ci([4.0, 6.0])
    assert point == 5.0 and lo is None and hi is None
    assert pm((5.0, None, None)) == "5.0"


def test_the_ratio_interval_is_built_from_joint_resamples():
    """Dividing two separate intervals is wrong: top and bottom move together."""
    rng = np.random.default_rng(1)
    n = 400
    # Four models on identical data, then four with a real shift applied.
    base = [rng.normal(0, 1, n) for _ in range(4)]
    moved = [m + 0.8 for m in base]
    out = M.confidence(base, {"moved": moved, "same": [m.copy() for m in base]},
                       draws=200)

    noise_point, noise_lo, noise_hi = out["noise"]
    assert noise_lo < noise_point < noise_hi

    # An identical condition must sit at zero effect; a shifted one above it.
    assert out["same"]["effect"][0] == 0.0
    assert out["moved"]["units"][0] > out["same"]["units"][0]

    gap = out["differences"]["moved minus same"]
    assert gap[1] > 0, "a real shift should be clear of an identical condition"


def e2e():
    """Run Gate 1 end to end with fake features, so no encoder is needed.

    Patches wake.model.embed, which is where the gate actually calls it.
    Patching gate1.embed would silently do nothing and start a real download.
    """
    import gate1

    def fake(run, comparisons, model_name, batch_size, max_len, cache):
        rng = np.random.default_rng(0)
        d = 32
        a = rng.normal(size=(len(comparisons), d)).astype(np.float32)
        b = rng.normal(size=(len(comparisons), d)).astype(np.float32)
        # Put length in the first dimension so a length preference is learnable.
        a[:, 0] = [np.log1p(len(c["completion_a"])) for c in comparisons]
        b[:, 0] = [np.log1p(len(c["completion_b"])) for c in comparisons]
        return [c["comparison_id"] for c in comparisons], a, b

    M.embed = fake
    gate1.main(["--limit", "1200", "--seeds", "4"])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\n{len(tests)} checks passed")
    if "--e2e" in sys.argv:
        print("\nend to end with fake features:")
        e2e()
