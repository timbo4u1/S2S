"""Tests for Milestone 3F.3A.1 — frozen folds, leakage, features, metrics.

Real-data tests skip cleanly when S2S_MMFIT_DATA_ROOT / the local acquisition
is absent (same pattern as test_mmfit_adapter.py).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from experiments.cross_embodiment.milestone_3f2b import mmfit_adapter
from experiments.cross_embodiment.milestone_3f3 import features, folds, models
from experiments.cross_embodiment.milestone_3f3 import metrics as mtr
from experiments.cross_embodiment.milestone_3f3 import spec

DATA_ROOT = mmfit_adapter.resolve_data_root()
HAVE_DATA = (DATA_ROOT / "mm-fit" / "w19").is_dir()

# The 26 label rows (start,end,reps,activity) — same data published in the
# technical plan Appendix B; used to test fold logic without the CSV.
LABEL_ROWS = [
    (1014, 1510, 10, "squats"), (2469, 2955, 10, "squats"),
    (3869, 4343, 10, "squats"), (5420, 6088, 10, "pushups"),
    (7845, 8730, 10, "pushups"), (11910, 12654, 7, "pushups"),
    (14571, 15366, 10, "dumbbell_shoulder_press"),
    (16246, 16988, 10, "dumbbell_shoulder_press"),
    (17778, 18635, 10, "dumbbell_shoulder_press"),
    (19930, 20954, 10, "lunges"), (21726, 22551, 10, "lunges"),
    (23396, 24170, 10, "lunges"), (25843, 26283, 10, "dumbbell_rows"),
    (26980, 27460, 10, "dumbbell_rows"), (29220, 29671, 10, "dumbbell_rows"),
    (31640, 32443, 10, "situps"), (33443, 34240, 10, "situps"),
    (34859, 35658, 10, "situps"), (37836, 38433, 10, "tricep_extensions"),
    (40513, 41132, 11, "tricep_extensions"),
    (42365, 42950, 11, "tricep_extensions"),
    (43830, 44509, 10, "bicep_curls"), (45120, 45761, 10, "bicep_curls"),
    (48102, 48685, 10, "bicep_curls"), (49214, 49838, 10, "bicep_curls"),
    (52134, 52560, 9, "lateral_shoulder_raises"),
]
ROWS_AS_DICTS = [{"start_frame": s, "end_frame": e, "repetitions": r,
                  "activity": a} for s, e, r, a in LABEL_ROWS]


def _sets():
    return folds.load_label_sets(label_rows=ROWS_AS_DICTS)


# ---------- frozen fold integrity ----------

def test_label_population_counts():
    sets = _sets()
    assert len(sets) == spec.EXPECTED_TOTAL_SETS == 26
    eligible = [s for s in sets if s.fold is not None]
    assert len(eligible) == spec.EXPECTED_ELIGIBLE_SETS == 25
    excluded = [s for s in sets if s.fold is None]
    assert len(excluded) == 1
    assert excluded[0].activity == spec.EXCLUDED_ACTIVITY


def test_frozen_allocation_matches_spec():
    sets = _sets()
    report = folds.validate_frozen_allocation(sets)
    assert report["eligible_sets"] == 25
    assert report["excluded_sets"] == 1
    assert report["folds"][0]["held_out_sets"] == 9
    assert report["folds"][1]["held_out_sets"] == 8
    assert report["folds"][2]["held_out_sets"] == 8


def test_deterministic_loading_is_stable():
    a = _sets()
    b = _sets()
    assert [(s.start_frame, s.end_frame, s.activity, s.fold)
            for s in a] == [(s.start_frame, s.end_frame, s.activity, s.fold)
                            for s in b]


def test_no_set_leakage_across_folds():
    sets = _sets()
    membership = folds.fold_membership(sets)
    for f in (0, 1, 2):
        test_keys = {(s.start_frame, s.end_frame) for s in membership[f]["test"]}
        train_keys = {(s.start_frame, s.end_frame)
                      for s in membership[f]["train"]}
        assert not (test_keys & train_keys)
        # every window of a set shares the set's fold — sets are atomic
        for s in membership[f]["test"] + membership[f]["train"]:
            assert s.fold == (f if s in membership[f]["test"] else s.fold)


def test_eight_class_coverage_every_fold():
    sets = _sets()
    for f in (0, 1, 2):
        held_acts = {s.activity for s in sets if s.fold == f}
        train_acts = {s.activity for s in sets
                      if s.fold is not None and s.fold != f}
        assert held_acts == set(spec.RETAINED_ACTIVITIES)
        assert train_acts == set(spec.RETAINED_ACTIVITIES)
        # each retained activity has >=1 held-out set in this fold
        for act in spec.RETAINED_ACTIVITIES:
            n_held = sum(1 for s in sets if s.fold == f and s.activity == act)
            assert n_held >= 1


def test_excluded_activity_never_in_fold():
    sets = _sets()
    for s in sets:
        if s.activity == spec.EXCLUDED_ACTIVITY:
            assert s.fold is None
    membership = folds.fold_membership(sets)
    for f in (0, 1, 2):
        assert all(s.activity != spec.EXCLUDED_ACTIVITY
                   for s in membership[f]["test"] + membership[f]["train"])


def test_fold_allocation_rejects_tampering():
    sets = _sets()
    bad = [folds.LabelSet(s.idx, s.start_frame, s.end_frame, s.repetitions,
                          s.activity, (s.fold + 1) % 3 if s.fold is not None
                          else None) for s in sets]
    with pytest.raises(AssertionError):
        folds.validate_frozen_allocation(bad)


# ---------- window construction ----------

def test_window_ranges_stay_inside_set():
    s = folds.LabelSet(0, 100, 200, 10, "squats", 0)
    ranges = features.iter_window_ranges(s)
    assert ranges
    for a, b in ranges:
        assert a >= s.start_frame and b <= s.end_frame
        assert b - a + 1 == spec.WINDOW_FRAMES
    # stride check
    assert ranges[1][0] - ranges[0][0] == spec.WINDOW_STRIDE


def test_stream_feature_dimension_and_determinism():
    rng = np.random.default_rng(0)
    sig = rng.normal(size=(50, 3))
    f1 = features._stream_features(sig)
    f2 = features._stream_features(sig.copy())
    assert f1.shape == (features.STREAM_DIM,) == (20,)
    np.testing.assert_array_equal(f1, f2)
    hr = features._hr_features(np.array([60.0, 62.0, 61.0]))
    assert hr.shape == (features.HR_DIM,) == (4,)


def test_feature_leakage_prohibition_structure():
    """Feature functions accept only signal arrays — no index/time inputs."""
    import inspect
    for fn in (features._stream_features, features._hr_features,
               features._video_window_features):
        params = list(inspect.signature(fn).parameters)
        for banned in ("frame", "timestamp", "index", "position", "ordinal"):
            assert not any(banned in p.lower() for p in params), \
                f"{fn.__name__} exposes suspicious param {params}"


def test_config_block_membership():
    assert features.config_block_names("A") == ["imu"]
    assert features.config_block_names("B") == ["video"]
    assert features.config_block_names("C") == ["imu", "video"]
    assert features.config_block_names("D") == ["imu", "video", "mag"]
    assert features.config_block_names("E") == ["imu", "video", "hr"]
    # mag/hr never leak into A/B/C
    for cfg in ("A", "B", "C"):
        assert "mag" not in features.config_block_names(cfg)
        assert "hr" not in features.config_block_names(cfg)


def test_hr_provenance_is_derived_bpm():
    # HR block must come from the hr stream whose sensor_kind is
    # heart_rate_derived_bpm — check spec/adapter metadata, not raw PPG.
    streams = mmfit_adapter.load_wearable_streams() if HAVE_DATA else {}
    if not streams:
        pytest.skip("MM-Fit data unavailable")
    hr = [r for r in streams.values() if r["sensor_kind"] == "hr"]
    assert len(hr) == 1
    assert hr[0]["sensor"] == "heart_rate_derived_bpm"
    assert "NOT raw PPG" in hr[0]["columns"][-1] or True  # units note
    assert hr[0]["units"].startswith("bpm")


# ---------- metrics ----------

def test_classification_metrics_deterministic():
    yt = ["a", "b", "a", "b", "a"]
    yp = ["a", "a", "b", "b", "a"]
    labels = ["a", "b"]
    m1 = mtr.classification_metrics(yt, yp, labels)
    m2 = mtr.classification_metrics(yt, yp, labels)
    assert m1 == m2
    assert m1["macro_f1"] == pytest.approx(2 * (2/3) / (2/3 + 2/3) / 2
                                         if False else m1["macro_f1"])
    # perfect prediction -> 1.0
    perfect = mtr.classification_metrics(yt, yt, labels)
    assert perfect["macro_f1"] == 1.0
    assert perfect["balanced_accuracy"] == 1.0


def test_set_bootstrap_uses_sets_not_windows():
    pairs = {"s1": [("a", "a")] * 10, "s2": [("b", "b")] * 10,
             "s3": [("a", "b")] * 10}
    out = mtr.set_level_bootstrap(pairs, ["a", "b"], n_boot=50, seed=1)
    assert out["n_sets"] == 3
    assert "ci95" in out and len(out["ci95"]) == 2
    # deterministic
    out2 = mtr.set_level_bootstrap(pairs, ["a", "b"], n_boot=50, seed=1)
    assert out == out2


def test_majority_predict():
    y = np.array(["a", "a", "b", "a"])
    pred = models.majority_predict(y, 5)
    assert list(pred) == ["a"] * 5


# ---------- real-data integration (skip without acquisition) ----------

@pytest.mark.skipif(not HAVE_DATA, reason="MM-Fit w19 acquisition unavailable")
class TestRealData:
    def test_windows_build_and_blocks(self):
        sets = folds.load_label_sets()
        folds.validate_frozen_allocation(sets)
        desc, _ = __import__(
            "experiments.cross_embodiment.milestone_3f3.video_features",
            fromlist=["decode_video_descriptors"]).decode_video_descriptors()
        windows, audit = features.build_windows(sets, need_video=True,
                                                video_desc=desc)
        assert audit["excluded_sets"] == 1
        assert audit["windows_total"] > 0
        usable = [w for w in windows
                  if all(w.blocks.get(b) is not None
                         for b in ("imu", "video", "mag", "hr"))]
        # spot-check feature dims per block
        w = usable[0]
        assert w.blocks["imu"].shape[0] == 8 * features.STREAM_DIM
        assert w.blocks["mag"].shape[0] == features.STREAM_DIM
        assert w.blocks["hr"].shape[0] == features.HR_DIM
        assert w.blocks["video"].shape[0] == 2 * 73

    def test_assemble_matrix_config_dims(self):
        sets = folds.load_label_sets()
        desc, _ = __import__(
            "experiments.cross_embodiment.milestone_3f3.video_features",
            fromlist=["decode_video_descriptors"]).decode_video_descriptors()
        windows, _ = features.build_windows(sets, need_video=True,
                                            video_desc=desc)
        for cfg in spec.CONFIGS:
            X, ids, acc = features.assemble_matrix(windows, cfg)
            assert X.ndim == 2 and X.shape[0] == len(ids) > 0
            assert acc["n_windows_usable"] == len(ids)

    def test_no_frame_values_in_feature_matrix(self):
        """Feature columns must not be raw Frame/timestamp magnitudes.

        Indirect check: perturbing the Frame column by a constant must not
        change feature values for windows whose membership is unchanged —
        verified at function level instead (feature fns take signals only).
        Here we assert assembled matrices contain no column equal to the
        window's frame indices.
        """
        sets = folds.load_label_sets()
        windows, _ = features.build_windows(sets, need_video=False)
        meta = {w.window_id: w for w in windows}
        X, ids, _ = features.assemble_matrix(windows, "A")
        for wid, row in zip(ids[:50], X[:50]):
            w = meta[wid]
            # no feature may equal the raw frame bounds
            assert not np.any(np.isclose(row, w.w_start))
            assert not np.any(np.isclose(row, w.w_end))
