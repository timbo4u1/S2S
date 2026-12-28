import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from s2s_admission import signal_diagnostics as sd


def _stats(values, **kw):
    cfg = sd.merge_config(kw)
    st = sd.ChannelStats(unique_cap=1000)
    for v in values:
        st.add(v)
    return sd.diagnose_channel(st.summary(), cfg, "feat", 0,
                               {"scope": "dataset"})


def test_constant_zero_flags():
    d = _stats([0.0] * 100)
    assert "CONSTANT" in d["flags"]
    assert "HIGH_ZERO_FRACTION" in d["flags"]
    assert d["classification"] == "CONSTANT"
    assert d["statistics"]["unique_count"] == 1
    assert d["statistics"]["std"] == 0.0


def test_constant_nonzero():
    d = _stats([3.5] * 100)
    assert "CONSTANT" in d["flags"]
    assert "HIGH_ZERO_FRACTION" not in d["flags"]


def test_normal_variation():
    d = _stats([float(i) for i in range(100)])
    assert d["flags"] == ["NORMAL_VARIATION"]
    assert d["classification"] == "NORMAL_VARIATION"


def test_high_zero_fraction():
    vals = [0.0] * 96 + [0.5] * 4
    d = _stats(vals)
    assert "HIGH_ZERO_FRACTION" in d["flags"]
    assert d["statistics"]["zero_fraction"] == 0.96


def test_zero_fraction_threshold_configurable():
    vals = [0.0] * 60 + [0.5] * 40
    d_default = _stats(vals)
    assert "HIGH_ZERO_FRACTION" not in d_default["flags"]
    d_strict = _stats(vals, zero_fraction_threshold=0.5)
    assert "HIGH_ZERO_FRACTION" in d_strict["flags"]


def test_nonfinite_flag():
    d = _stats([1.0] * 50 + [float("nan")] * 2 + [2.0] * 48)
    assert "NONFINITE" in d["flags"]
    assert d["statistics"]["nonfinite"] == 2


def test_too_few_samples_not_assessed():
    d = _stats([1.0, 2.0])
    assert "NOT_ASSESSED" in d["flags"]
    assert d["statistical_assessment"] == "NOT_ASSESSED"


def test_missing_counted():
    d = _stats([1.0] * 50 + [None] * 50)
    assert d["statistics"]["missing"] == 50
    assert d["statistics"]["observed"] == 100


def test_expected_metadata_informational():
    d_const = _stats([0.0] * 100,
                     expected={"feat": "constant"})
    assert d_const["expectation"]["expected"] == "constant"
    d_var = _stats([float(i) for i in range(100)],
                   expected={"feat": "constant"})
    assert d_var["expectation"]["expected"] == "constant"
    # expectation is informational only — never a verdict/flag change
    assert d_var["flags"] == ["NORMAL_VARIATION"]
    d_unk = _stats([float(i) for i in range(100)])
    assert d_unk["expectation"]["expected"] == "unknown"


def test_welford_matches_direct():
    vals = [float(i) * 0.37 - 10 for i in range(500)]
    st = sd.ChannelStats(unique_cap=10000)
    for v in vals:
        st.add(v)
    s = st.summary()
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    assert abs(s["mean"] - mean) < 1e-9
    assert abs(s["variance"] - var) < 1e-6


def test_batch_combine_matches_sequential():
    # vectorized dataset path uses the same combine math; verify via stats
    import random
    random.seed(0)
    vals = [random.gauss(0, 2) for _ in range(500)]
    st1 = sd.ChannelStats(unique_cap=10000)
    for v in vals:
        st1.add(v)
    m = len(vals)
    bmean = sum(vals) / m
    bm2 = sum((v - bmean) ** 2 for v in vals)
    st2 = sd.ChannelStats(unique_cap=10000)
    st2.count = st2.finite = st2._seen = m
    st2.min = min(vals); st2.max = max(vals)
    st2.zero = sum(1 for v in vals if v == 0.0)
    st2.mean = bmean
    st2.m2 = bm2
    for v in vals:
        st2.unique.add(v)
    assert abs(st1.summary()["mean"] - st2.summary()["mean"]) < 1e-12
    assert abs(st1.summary()["variance"] - st2.summary()["variance"]) < 1e-9


def test_light_stats_skip_unique():
    st = sd.ChannelStats(1000, light=True)
    for i in range(50):
        st.add(float(i))
    assert st.summary()["unique_count"] is None


# --- 8.2.8.1.1 hardening regressions ---

def _flags_for(values, **kw):
    return _stats(values, **kw)["flags"]


def test_all_nan_channel_nonfinite_not_suppressed():
    d = _stats([float("nan")] * 100)
    assert "NONFINITE" in d["flags"]
    assert "NOT_ASSESSED" in d["flags"]  # finite==0 -> stats not assessable
    assert d["classification"] == "NONFINITE"
    assert d["statistics"]["nonfinite"] == 100


def test_all_inf_channel():
    d = _stats([float("inf")] * 100)
    assert "NONFINITE" in d["flags"]
    assert "NOT_ASSESSED" in d["flags"]


def test_mixed_null_nan_inf():
    vals = [None] * 40 + [float("nan")] * 30 + [float("inf")] * 20 \
        + [1.0] * 10
    d = _stats(vals)
    assert "NONFINITE" in d["flags"]
    assert d["statistics"]["missing"] == 40
    assert d["statistics"]["nonfinite"] == 50


def test_insufficient_samples_nonfinite_still_flagged():
    vals = [1.0] * 8 + [float("nan")] * 2  # observed=10 < min_samples=30
    d = _stats(vals)
    assert "NONFINITE" in d["flags"]
    assert "NOT_ASSESSED" in d["flags"]
    assert "NORMAL_VARIATION" not in d["flags"]


def test_high_missing_insufficient_finite():
    vals = [None] * 95 + [1.0] * 5  # missing frac .95, finite=5 <30
    d = _stats(vals)
    assert "HIGH_MISSING_FRACTION" in d["flags"]
    assert "NOT_ASSESSED" in d["flags"]
    assert d["statistics"]["missing_fraction"] == 0.95


def test_short_episode_constant_not_suppressed():
    # 20 finite samples, all zero, below min_samples=30
    d = _stats([0.0] * 20)
    assert d["statistics"]["observed"] == 20
    assert "CONSTANT" in d["flags"]
    assert "HIGH_ZERO_FRACTION" in d["flags"]
    assert d["statistics"]["zero_fraction"] == 1.0
    assert "NOT_ASSESSED" in d["flags"]
    assert d["classification"] == "CONSTANT"


def test_short_episode_constant_nonzero():
    d = _stats([2.5] * 20)
    assert "CONSTANT" in d["flags"]
    assert "HIGH_ZERO_FRACTION" not in d["flags"]
    assert "NOT_ASSESSED" in d["flags"]


def test_missing_fraction_field():
    d = _stats([1.0] * 70 + [None] * 30)
    s = d["statistics"]
    assert s["missing_fraction"] == 0.3
    # zero denominators
    d0 = _stats([])
    assert d0["statistics"]["missing_fraction"] is None
    d_allmiss = _stats([None] * 50)
    assert d_allmiss["statistics"]["missing_fraction"] == 1.0
    assert d_allmiss["statistics"]["zero_fraction"] is None


# --- config validation ---

def test_config_rejects_unknown_key():
    import pytest
    with pytest.raises(sd.DiagnosticConfigError):
        sd.merge_config({"bogus_key": 1})


def test_config_rejects_bad_version():
    import pytest
    with pytest.raises(sd.DiagnosticConfigError):
        sd.merge_config({"config_version": "s2s.signal_diagnostics.v99"})


def test_config_rejects_nan_inf_threshold():
    import pytest
    for bad in (float("nan"), float("inf"), -0.1, 1.5):
        with pytest.raises(sd.DiagnosticConfigError):
            sd.merge_config({"zero_fraction_threshold": bad})


def test_config_rejects_bool_and_bad_min_samples():
    import pytest
    for bad in (True, 0, -5, 2.5):
        with pytest.raises(sd.DiagnosticConfigError):
            sd.merge_config({"min_samples": bad})
    for bad in (True, 0, -1):
        with pytest.raises(sd.DiagnosticConfigError):
            sd.merge_config({"unique_count_cap": bad})


def test_config_rejects_invalid_expected():
    import pytest
    with pytest.raises(sd.DiagnosticConfigError):
        sd.merge_config({"expected": {"feat": "sometimes"}})
    # valid expectations pass
    cfg = sd.merge_config({"expected": {"feat": "constant"}})
    assert cfg["expected"]["feat"] == "constant"


def test_config_error_structured():
    try:
        sd.merge_config({"nope": 1})
    except sd.DiagnosticConfigError as e:
        d = e.to_dict()
        assert d["error"] == "invalid_diagnostics_config"
    else:
        raise AssertionError("expected DiagnosticConfigError")


# --- structural roles ---

def test_structural_classification():
    cfg = sd.merge_config()
    st = sd.ChannelStats(unique_cap=1000)
    for i in range(100):
        st.add(float(i))
    d = sd.diagnose_channel(st.summary(), cfg, "timestamp", 0,
                            role="structural")
    assert d["role"] == "structural"
    assert d["classification"] == "STRUCTURAL"
    assert "NORMAL_VARIATION" not in d["classification"]
    assert d["flags"] == ["NORMAL_VARIATION"]  # facts still reported
