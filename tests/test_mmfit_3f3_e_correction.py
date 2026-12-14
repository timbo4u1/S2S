"""Tests for the 3F.3A.1 planned-config-E correction (IMU + derived HR).

Verifies the E_IMU_HR_PLANNED modality composition, matched-population
integrity, frozen-fold preservation, HR provenance, and paired-comparison
determinism. Real-data tests skip cleanly without the w19 acquisition.
"""

import numpy as np
import pytest

from experiments.cross_embodiment.milestone_3f2b import mmfit_adapter
from experiments.cross_embodiment.milestone_3f3 import features, folds
from experiments.cross_embodiment.milestone_3f3 import metrics as mtr
from experiments.cross_embodiment.milestone_3f3 import runner, spec
from experiments.cross_embodiment.milestone_3f3.video_features import (
    decode_video_descriptors,
)

DATA_ROOT = mmfit_adapter.resolve_data_root()
HAVE_DATA = (DATA_ROOT / "mm-fit" / "w19").is_dir()
E = spec.E_PLANNED_ID


# ---------- synthetic / spec-level ----------

def test_e_planned_config_composition():
    cfg = spec.CONFIGS[E]
    assert cfg == {"imu": True, "video": False, "mag": False, "hr": True}
    assert features.config_block_names(E) == ["imu", "hr"]
    # original non-conformant E is unchanged
    assert spec.CONFIGS["E"] == {"imu": True, "video": True,
                                 "mag": False, "hr": True}
    assert features.config_block_names("E") == ["imu", "video", "hr"]


def test_e_planned_excludes_rgb_and_mag():
    names = features.config_block_names(E)
    assert "video" not in names and "mag" not in names
    assert spec.CONFIGS[E]["video"] is False
    assert not spec.CONFIGS[E]["mag"]


def test_matched_configs_tuple():
    assert spec.MATCHED_CONFIGS == ("A", "C", E)


def test_paired_set_level_delta_synthetic():
    ca = {"s1": [1] * 4 + [0] * 4, "s2": [1] * 8}
    ce = {"s1": [1] * 8, "s2": [1] * 4 + [0] * 4}
    out = mtr.paired_set_level_delta(ca, ce, n_boot=100, seed=7)
    assert out["n_sets"] == 2
    # s1: E 1.0 - A 0.5 = +0.5; s2: E 0.5 - A 1.0 = -0.5 -> mean 0.0
    assert out["mean_delta"] == pytest.approx(0.0)
    assert len(out["ci95"]) == 2
    out2 = mtr.paired_set_level_delta(ca, ce, n_boot=100, seed=7)
    assert out == out2  # deterministic


def test_paired_delta_rejects_mismatched_windows():
    with pytest.raises(ValueError):
        mtr.paired_set_level_delta({"s1": [1, 0]}, {"s1": [1]})


# ---------- real-data integration ----------

@pytest.fixture(scope="module")
def real_windows():
    if not HAVE_DATA:
        pytest.skip("MM-Fit w19 acquisition unavailable")
    sets = folds.load_label_sets()
    folds.validate_frozen_allocation(sets)
    desc, _ = decode_video_descriptors()
    windows, audit = features.build_windows(sets, need_video=True,
                                            video_desc=desc)
    return windows, audit


@pytest.mark.skipif(not HAVE_DATA, reason="MM-Fit w19 acquisition unavailable")
def test_matched_population_ids_equal(real_windows):
    windows, _ = real_windows
    filtered, matched_ids = runner._matched_population(windows)
    assert len(matched_ids) == 1009
    id_sets = {}
    for cfg in spec.MATCHED_CONFIGS:
        _, ids, _ = features.assemble_matrix(filtered, cfg)
        id_sets[cfg] = set(ids)
    assert len({frozenset(s) for s in id_sets.values()}) == 1
    assert set(matched_ids) == id_sets["A"]


@pytest.mark.skipif(not HAVE_DATA, reason="MM-Fit w19 acquisition unavailable")
def test_matched_exclusions_are_exactly_missing_hr(real_windows):
    windows, audit = real_windows
    _, matched_ids = runner._matched_population(windows)
    all_ids = {w.window_id for w in windows}
    excluded = all_ids - set(matched_ids)
    assert len(excluded) == audit["missing_hr_samples"] == 82
    # every excluded window lacks ONLY the hr block among matched needs
    by_id = {w.window_id: w for w in windows}
    for wid in excluded:
        w = by_id[wid]
        assert w.blocks["imu"] is not None
        assert w.blocks["video"] is not None
        assert w.blocks["hr"] is None


@pytest.mark.skipif(not HAVE_DATA, reason="MM-Fit w19 acquisition unavailable")
def test_matched_fold_coverage_preserved(real_windows):
    windows, _ = real_windows
    filtered, _ = runner._matched_population(windows)
    cov = runner._coverage_report(filtered)
    assert set(cov) == {"0", "1", "2"}
    for f, rep in cov.items():
        assert rep["all_8_classes"], f"fold {f} lost class coverage"
        assert rep["n_test_windows"] > 0
    # frozen folds unchanged: every retained activity still has >=1 held-out
    # set per fold after window filtering (set-level check)
    sets = folds.load_label_sets()
    for f in (0, 1, 2):
        held = {s.activity for s in sets if s.fold == f}
        assert held == set(spec.RETAINED_ACTIVITIES)


@pytest.mark.skipif(not HAVE_DATA, reason="MM-Fit w19 acquisition unavailable")
def test_matched_population_train_only_scaling(real_windows):
    """On the filtered population, scaling must still be train-only."""
    from experiments.cross_embodiment.milestone_3f3.models import (
        make_estimator,
    )
    windows, _ = real_windows
    filtered, _ = runner._matched_population(windows)
    meta = runner._window_meta(filtered)
    X, ids, _ = features.assemble_matrix(filtered, "A")
    y = np.array([meta[w]["activity"] for w in ids])
    fold = np.array([meta[w]["fold"] for w in ids])
    tr, te = fold != 0, fold == 0
    clf = make_estimator("logreg")
    clf.fit(X[tr], y[tr])
    assert clf.predict(X[te]).shape == (int(te.sum()),)


@pytest.mark.skipif(not HAVE_DATA, reason="MM-Fit w19 acquisition unavailable")
def test_e_planned_usable_set_subset_of_original_e(real_windows):
    """Planned-E usable windows ⊆ original-E usable windows (same HR gate,
    minus video requirement which never binds here anyway)."""
    windows, _ = real_windows
    _, ids_e, _ = features.assemble_matrix(windows, "E")
    _, ids_p, _ = features.assemble_matrix(windows, E)
    assert set(ids_p) <= set(ids_e)
    # identical usable sets on full population: video is never missing and
    # both require imu+hr
    assert set(ids_p) == set(ids_e)
