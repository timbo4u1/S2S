"""s2s.signal_diagnostics.v1 — signal-informativeness diagnostics (MVP).

Separately versioned, OPTIONAL diagnostic layer. It describes observed
signal *shape* using basic statistics and independent flags. It is NOT an
admission verdict, NOT a universal quality score, and it never changes
existing admission semantics. A constant signal may be legitimate; a
variable signal is not proof of correct measurement.

MVP scope (per owner directive):
- Statistics: observed/finite/missing/nonfinite counts, min, max, mean,
  variance, std, zero fraction, unique count (capped).
- Independent flags: NONFINITE, CONSTANT, HIGH_MISSING_FRACTION,
  HIGH_ZERO_FRACTION (factual, always reported when observable),
  NORMAL_VARIATION, NOT_ASSESSED (statistical sufficiency),
  STRUCTURAL (identifier/temporal metadata role).
- Scopes: dataset, task (when task_index exists), episode.
- Optional per-feature `expected: varying|constant|unknown` metadata —
  reported informationally, never a verdict.
- Deferred (not implemented): near-constant, low-variance, saturation,
  quantiles, MAD, automatic verdict changes.

stdlib-only core; pyarrow imported lazily (same pattern as lerobot_v3).
Streaming/Welford accumulation; no whole-dataset RAM requirement.
"""

import json
import math

DIAGNOSTIC_VERSION = "s2s.signal_diagnostics.v1.1"
CONFIG_VERSION = "s2s.signal_diagnostics_config.v1"

# Independent diagnostic flags (observed signal properties, not verdicts)
FLAGS = (
    "CONSTANT",
    "HIGH_ZERO_FRACTION",
    "HIGH_MISSING_FRACTION",
    "NONFINITE",
    "NORMAL_VARIATION",
    "NOT_ASSESSED",
)

CLASSIFICATIONS = FLAGS + ("STRUCTURAL",)  # STRUCTURAL = identifier/temporal metadata role

COVERAGE_STATES = ("FULL_SCAN", "SAMPLED", "METADATA_ONLY", "NOT_ASSESSED")
ASSESSMENT_STATES = ("SUFFICIENT", "NOT_ASSESSED")
SCOPES = ("dataset", "task", "episode", "channel")

# Identifier/temporal metadata columns: their variation is structural,
# not sensor signal. They are scanned for completeness but never
# classified as NORMAL_VARIATION sensor variation.
STRUCTURAL_FEATURES = frozenset(
    {"episode_index", "frame_index", "index", "task_index", "timestamp"})

EXPECTED_VALUES = ("varying", "constant", "unknown")

DEFAULT_CONFIG = {
    "config_version": CONFIG_VERSION,
    "zero_fraction_threshold": 0.95,
    "missing_fraction_threshold": 0.5,
    "min_samples": 30,
    "unique_count_cap": 1_000_000,
    # Optional declared expectation per feature:
    # {"observation.state": "constant", "action": "varying"}
    # values: "varying" | "constant" | "unknown". Informational only.
    "expected": {},
    # v1.1: emit per-episode per-channel diagnostic entries so a finding
    # can be localized to the exact episode+channel. Set false to keep
    # the v1-sized report (dataset channels + episode_rollup only).
    "include_episode_channels": True,
}

_CONFIG_KEYS = frozenset(DEFAULT_CONFIG)
_UNIT_INTERVAL_KEYS = ("zero_fraction_threshold",
                       "missing_fraction_threshold")
_POSITIVE_INT_KEYS = ("min_samples", "unique_count_cap")


class DiagnosticConfigError(ValueError):
    """Structured configuration error (CLI maps to exit 2)."""

    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail

    def to_dict(self):
        return {"error": "invalid_diagnostics_config",
                "detail": self.detail}


class DiagnosticParameterError(ValueError):
    """Structured parameter error for scan arguments (CLI exit 2)."""

    def __init__(self, detail):
        super().__init__(detail)
        self.detail = detail

    def to_dict(self):
        return {"error": "invalid_diagnostics_parameters",
                "detail": self.detail}


class OptionalDependencyRequired(RuntimeError):
    """Structured optional-dependency error (CLI maps to exit 2)."""

    def __init__(self, package, extra=None):
        msg = (f"optional_dependency_required: {package} is required for "
               f"this operation")
        if extra:
            msg += f" (install s2s-admission[{extra}])"
        super().__init__(msg)
        self.package = package
        self.extra = extra

    def to_dict(self):
        return {"error": "optional_dependency_required",
                "package": self.package, "extra": self.extra,
                "detail": str(self)}


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_config(config):
    """Strictly validate a diagnostics config dict. Raises
    DiagnosticConfigError. Unknown keys, wrong types, NaN/Inf,
    out-of-range thresholds, bools-as-numbers and invalid `expected`
    values are all rejected identically for API and CLI callers."""
    if config is None:
        return
    if not isinstance(config, dict):
        raise DiagnosticConfigError("config must be a JSON object")
    for key in config:
        if key not in _CONFIG_KEYS:
            raise DiagnosticConfigError(f"unknown config key: {key!r}")
    if "config_version" in config \
            and config["config_version"] != CONFIG_VERSION:
        raise DiagnosticConfigError(
            f"unsupported config_version: {config['config_version']!r} "
            f"(expected {CONFIG_VERSION!r})")
    for key in _UNIT_INTERVAL_KEYS:
        if key in config:
            v = config[key]
            if not _is_number(v) or not math.isfinite(v) \
                    or not (0.0 <= float(v) <= 1.0):
                raise DiagnosticConfigError(
                    f"{key} must be a finite number in [0,1], got {v!r}")
    for key in _POSITIVE_INT_KEYS:
        if key in config:
            v = config[key]
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise DiagnosticConfigError(
                    f"{key} must be a positive integer, got {v!r}")
    if "expected" in config:
        exp = config["expected"]
        if not isinstance(exp, dict):
            raise DiagnosticConfigError("expected must be an object "
                                        "mapping feature -> expectation")
        for feat, val in exp.items():
            if val not in EXPECTED_VALUES:
                raise DiagnosticConfigError(
                    f"expected[{feat!r}] must be one of "
                    f"{EXPECTED_VALUES}, got {val!r}")
    if "include_episode_channels" in config \
            and not isinstance(config["include_episode_channels"], bool):
        raise DiagnosticConfigError(
            "include_episode_channels must be a boolean, got "
            f"{config['include_episode_channels']!r}")


def merge_config(overrides=None):
    cfg = dict(DEFAULT_CONFIG)
    if overrides:
        cfg.update(overrides)
    validate_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Streaming statistics
# ---------------------------------------------------------------------------

_EXPLANATIONS = {
    "CONSTANT": "all observed values are identical (unique_count == 1 or min == max)",
    "HIGH_ZERO_FRACTION": "fraction of exact zeros exceeds configured threshold",
    "HIGH_MISSING_FRACTION": "fraction of missing (null) cells exceeds configured threshold",
    "NONFINITE": "one or more NaN/Inf values observed",
    "NORMAL_VARIATION": "no anomaly flag triggered",
    "NOT_ASSESSED": "insufficient samples, non-numeric feature, or scan not run",
    "STRUCTURAL": "identifier/temporal metadata column; variation is not "
                  "sensor signal and is reported for completeness only",
}


class ChannelStats:
    """Welford moments + unique-value set for one numeric channel.

    light=True skips the unique set and value-level detail (used for
    episode/task scopes where only shape summaries are needed).
    """

    __slots__ = ("count", "finite", "missing", "nonfinite", "min", "max",
                 "mean", "m2", "zero", "unique", "unique_capped",
                 "_seen", "_unique_cap", "_light")

    def __init__(self, unique_cap=1_000_000, light=False):
        self.count = 0
        self.finite = 0
        self.missing = 0
        self.nonfinite = 0
        self.min = math.inf
        self.max = -math.inf
        self.mean = 0.0
        self.m2 = 0.0
        self.zero = 0
        self.unique = set()
        self.unique_capped = False
        self._seen = 0
        self._unique_cap = unique_cap
        self._light = light

    def add(self, value):
        """value: float, or None for missing."""
        self.count += 1
        if value is None:
            self.missing += 1
            return
        if not math.isfinite(value):
            self.nonfinite += 1
            return
        self.finite += 1
        if value < self.min:
            self.min = value
        if value > self.max:
            self.max = value
        if value == 0.0:
            self.zero += 1
        self._seen += 1
        delta = value - self.mean
        self.mean += delta / self._seen
        self.m2 += delta * (value - self.mean)
        if self._light:
            return
        if not self.unique_capped:
            self.unique.add(value)
            if len(self.unique) > self._unique_cap:
                self.unique_capped = True
                self.unique = set()

    def add_many(self, values):
        for v in values:
            self.add(v)

    def variance(self):
        return self.m2 / (self.finite - 1) if self.finite > 1 else 0.0

    def std(self):
        return math.sqrt(max(self.variance(), 0.0))

    def summary(self):
        return {
            "observed": self.count,
            "finite": self.finite,
            "missing": self.missing,
            "nonfinite": self.nonfinite,
            "min": _f(self.min if self.finite else None),
            "max": _f(self.max if self.finite else None),
            "mean": _f(self.mean if self.finite else None),
            "variance": _f(self.variance() if self.finite > 1 else 0.0),
            "std": _f(self.std() if self.finite > 1 else 0.0),
            "zero_fraction": _f(self.zero / self.finite) if self.finite else None,
            "missing_fraction": _f(self.missing / self.count)
                if self.count else None,
            "unique_count": (None if self._light or self.unique_capped
                             else len(self.unique)),
            "unique_count_capped": self.unique_capped,
        }


# ---------------------------------------------------------------------------
# Flag computation
# ---------------------------------------------------------------------------

def _empty_summary():
    return {"observed": 0, "finite": 0, "missing": 0, "nonfinite": 0,
            "min": None, "max": None, "mean": None, "variance": None,
            "std": None, "zero_fraction": None, "missing_fraction": None,
            "unique_count": None, "unique_count_capped": False}


def compute_flags(stats_summary, config):
    """Return (flags, criteria).

    Factual flags (NONFINITE, CONSTANT, HIGH_MISSING_FRACTION,
    HIGH_ZERO_FRACTION) are reported whenever directly observable —
    they are NOT suppressed by the statistical-sufficiency threshold.
    NOT_ASSESSED is appended when observed < min_samples or no finite
    values exist; NORMAL_VARIATION requires sufficiency and no factual
    flag. Exact constant detection (unique_count==1 or min==max) is
    deterministic and independent of min_samples.
    """
    flags = []
    criteria = {}
    observed = stats_summary["observed"]
    if observed == 0:
        return ["NOT_ASSESSED"], {"min_samples":
                                  int(config.get("min_samples", 30))}

    min_samples = int(config.get("min_samples", 30))
    mthr = float(config.get("missing_fraction_threshold", 0.5))
    mfrac = stats_summary["missing"] / observed

    # --- factual flags: observable regardless of sufficiency ---
    if stats_summary["nonfinite"] > 0:
        flags.append("NONFINITE")
        criteria["nonfinite_count"] = stats_summary["nonfinite"]

    finite = stats_summary["finite"]
    if finite > 0:
        is_const = (stats_summary["unique_count"] == 1
                    or (stats_summary["min"] is not None
                        and stats_summary["max"] is not None
                        and stats_summary["min"] == stats_summary["max"]))
        if is_const:
            flags.append("CONSTANT")
            criteria["constant_rule"] = "unique_count==1 or min==max"

        zf = stats_summary["zero_fraction"]
        zthr = float(config["zero_fraction_threshold"])
        if zf is not None and zf > zthr:
            flags.append("HIGH_ZERO_FRACTION")
            criteria["zero_fraction_threshold"] = zthr
            criteria["observed_zero_fraction"] = zf

    if mfrac > mthr:
        flags.append("HIGH_MISSING_FRACTION")
        criteria["missing_fraction_threshold"] = mthr
        criteria["observed_missing_fraction"] = round(mfrac, 6)

    # --- statistical sufficiency gate (finite values are what stats use) ---
    sufficient = finite >= min_samples
    if not sufficient:
        flags.append("NOT_ASSESSED")
        criteria["min_samples"] = min_samples
        criteria["observed"] = observed
        criteria["finite"] = finite
    elif not flags:
        flags.append("NORMAL_VARIATION")
    return flags, criteria


def _expectation_block(config, feature):
    exp = (config.get("expected") or {}).get(feature, "unknown")
    return {"expected": exp}


def diagnose_channel(stats_summary, config, feature, dim, scope_extra=None,
                     role="signal"):
    """Diagnostic dict for one channel at one scope."""
    flags, criteria = compute_flags(stats_summary, config)
    min_samples = int(config.get("min_samples", 30))
    sufficient = stats_summary["finite"] >= min_samples
    if role == "structural":
        # Identifier/temporal metadata: report facts but never classify
        # identifier variation as sensor variation.
        classification = "STRUCTURAL"
        primary = "STRUCTURAL"
    else:
        primary = flags[0]
        classification = primary
    base = {
        "feature": feature,
        "channel": dim,
        "role": role,
        "scope": "channel",
        "statistical_assessment": ("SUFFICIENT" if sufficient
                                   else "NOT_ASSESSED"),
        "statistics": stats_summary,
        "flags": flags,
        "classification": classification,
        "criteria": criteria,
        "expectation": _expectation_block(config, feature),
        "explanation": _EXPLANATIONS.get(primary, ""),
        "limitations": [
            "signal shape only; not evidence of sensor correctness",
            "constant signals may be legitimate (e.g. fixed references)",
            "null cells count as missing; NaN/Inf count as nonfinite",
        ],
    }
    if role == "structural":
        base["limitations"].append(
            "identifier/temporal metadata; variation is not sensor signal")
    if scope_extra:
        base.update(scope_extra)
    return base


# ---------------------------------------------------------------------------
# Dataset scanning (LeRobot v3 parquet, columnar streaming)
# ---------------------------------------------------------------------------

def _require_pyarrow():
    try:
        import pyarrow.parquet as pq  # noqa: F401
    except ImportError as exc:
        raise OptionalDependencyRequired("pyarrow", extra="lerobot") from exc
    import pyarrow.parquet as pq
    return pq


def _require_positive_int(name, value, allow_none=False):
    if value is None and allow_none:
        return
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise DiagnosticParameterError(
            f"{name} must be a positive integer, got {value!r}")


def _iter_numeric_features(info_features, requested):
    """Yield (feature_name, dim, role) for non-video, non-bool numerics.

    role is "structural" for identifier/temporal metadata columns
    (episode_index, frame_index, index, task_index, timestamp) and
    "signal" otherwise.
    """
    out = []
    for name, spec in (info_features or {}).items():
        if not isinstance(spec, dict):
            continue
        dtype = spec.get("dtype")
        if dtype in ("video", "string", "bool"):
            continue
        shape = spec.get("shape")
        dim = int(shape[0]) if isinstance(shape, (list, tuple)) and shape else 1
        role = "structural" if name in STRUCTURAL_FEATURES else "signal"
        out.append((name, dim, role))
    if requested is not None:
        avail = {n for n, _, _ in out}
        missing = [f for f in requested if f not in avail]
        if missing:
            raise DiagnosticParameterError(
                f"requested feature(s) not present or not numeric-"
                f"diagnostic-capable: {missing}")
        wanted = set(requested)
        out = [t for t in out if t[0] in wanted]
    return out


def _to_value(cell, d, is_vector):
    """Extract scalar for channel d from a parquet cell (None | number |
    list/tuple for fixed-shape vector features)."""
    if cell is None:
        return None
    v = cell[d] if is_vector else cell
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return float("nan")  # non-numeric cell -> counted nonfinite
    return fv


def _scope_int(value):
    """Strict integer coercion for scope columns (episode_index,
    task_index). Returns (int_value, status) where status is one of
    "ok", "null", "invalid". Bools, floats, strings and other types
    are invalid — never silently truncated or parsed."""
    if value is None:
        return None, "null"
    if isinstance(value, bool) or not isinstance(value, int):
        return None, "invalid"
    return value, "ok"


def diagnose_lerobot_v3(root, config=None, features=None, batch_size=8192,
                        max_rows=None):
    """Scan a LeRobot v3 dataset root; return s2s.signal_diagnostics.v1 report.

    Coverage is FULL_SCAN unless max_rows truncates (then SAMPLED).
    Read-only; never modifies the dataset. Requires only pyarrow + stdlib
    (numpy is NOT a dependency; accumulation is per-value Welford).
    """
    _require_pyarrow()
    from pathlib import Path

    _require_positive_int("batch_size", batch_size)
    _require_positive_int("max_rows", max_rows, allow_none=True)
    if features is not None:
        if not isinstance(features, (list, tuple)) \
                or not all(isinstance(x, str) for x in features):
            raise DiagnosticParameterError(
                "features must be a list of feature-name strings")

    cfg = merge_config(config)
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    feats = _iter_numeric_features(info.get("features", {}), features)
    if not feats:
        raise DiagnosticParameterError(
            "no numeric diagnostic-capable features found"
            + (f" matching request {list(features)!r}"
               if features else ""))

    chan_stats = {}  # (scope_key, fi, d) -> ChannelStats
    # scope_key: "dataset" | ("task", t) | ("episode", e)

    def get_stats(scope_key, fi, d):
        key = (scope_key, fi, d)
        st = chan_stats.get(key)
        if st is None:
            # task scopes stay light (rollup flags only); episode scopes
            # accumulate unique values too so per-episode unique_count is
            # available where practical (bounded by episode length).
            light = (isinstance(scope_key, tuple)
                     and scope_key[0] == "task")
            st = ChannelStats(cfg["unique_count_cap"], light=light)
            chan_stats[key] = st
        return st

    data_files = sorted((root / "data").rglob("*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"no data/**/*.parquet under {root}")

    wanted_cols = [name for name, _, _ in feats]
    for extra in ("episode_index", "task_index"):
        if extra not in wanted_cols:
            wanted_cols.append(extra)

    rows_seen = 0
    truncated = False
    saw_episode_index = False
    saw_task_index = False
    episodes_seen = set()
    # explicit row accounting for scope columns (Part E: no silent
    # row loss). -1 is the unassigned bucket: null or invalid scope
    # values still receive dataset-level statistics and appear under
    # episode_index/task_index -1 in scoped output — never dropped.
    acct = {
        "rows_with_episode_index_column": 0,
        "rows_without_episode_index_column": 0,
        "episode_index_null_values": 0,
        "episode_index_invalid_values": 0,
        "rows_with_task_index_column": 0,
        "rows_without_task_index_column": 0,
        "task_index_null_values": 0,
        "task_index_invalid_values": 0,
    }
    for f in data_files:
        if truncated:
            break
        pf = _require_pyarrow().ParquetFile(f)
        # scope columns are optional: request only what this file has
        avail = set(pf.schema_arrow.names)
        file_cols = [c for c in wanted_cols if c in avail]
        for batch in pf.iter_batches(batch_size=batch_size,
                                     columns=file_cols):
            n = batch.num_rows
            take = n
            if max_rows is not None and rows_seen + n > max_rows:
                take = max_rows - rows_seen
                truncated = True
            if take <= 0:
                break
            cols = {name: batch.column(name).to_pylist()[:take]
                    for name in file_cols}
            has_ep = "episode_index" in cols
            has_task = "task_index" in cols
            saw_episode_index |= has_ep
            saw_task_index |= has_task
            if has_ep:
                acct["rows_with_episode_index_column"] += take
            else:
                acct["rows_without_episode_index_column"] += take
            if has_task:
                acct["rows_with_task_index_column"] += take
            else:
                acct["rows_without_task_index_column"] += take
            ep_col = cols.get("episode_index") or []
            task_col = cols.get("task_index") or []
            ep_vals = None
            task_vals = None
            if has_ep:
                ev = []
                for x in ep_col[:take]:
                    v, st = _scope_int(x)
                    if st == "null":
                        acct["episode_index_null_values"] += 1
                    elif st == "invalid":
                        acct["episode_index_invalid_values"] += 1
                    ev.append(v if v is not None else -1)
                ep_vals = ev
                episodes_seen.update(e for e in ep_vals if e >= 0)
            if has_task:
                tv = []
                for x in task_col[:take]:
                    v, st = _scope_int(x)
                    if st == "null":
                        acct["task_index_null_values"] += 1
                    elif st == "invalid":
                        acct["task_index_invalid_values"] += 1
                    tv.append(v if v is not None else -1)
                task_vals = tv

            for fi, (fname, fdim, _role) in enumerate(feats):
                if fname not in cols:
                    continue
                cells = cols[fname]
                # detect vector-typed column from first non-null cell
                is_vector = False
                for cell in cells:
                    if cell is not None:
                        is_vector = isinstance(cell, (list, tuple))
                        break
                ep_stats = {}
                task_stats = {}
                for i in range(take):
                    cell = cells[i]
                    e = ep_vals[i] if has_ep else None
                    t = task_vals[i] if has_task else None
                    for d in range(fdim):
                        vv = _to_value(cell, d, is_vector)
                        get_stats("dataset", fi, d).add(vv)
                        if has_ep:
                            se = ep_stats.get((e, fi, d))
                            if se is None:
                                se = get_stats(("episode", e), fi, d)
                                ep_stats[(e, fi, d)] = se
                            se.add(vv)
                        if has_task:
                            stt = task_stats.get((t, fi, d))
                            if stt is None:
                                stt = get_stats(("task", t), fi, d)
                                task_stats[(t, fi, d)] = stt
                            stt.add(vv)
            rows_seen += take
            if truncated:
                break

    coverage = "SAMPLED" if truncated else "FULL_SCAN"
    channels = []
    for fi, (fname, fdim, role) in enumerate(feats):
        for d in range(fdim):
            ds = chan_stats.get(("dataset", fi, d))
            summ = ds.summary() if ds is not None else _empty_summary()
            diag = diagnose_channel(summ, cfg, fname, d,
                                    {"scope": "dataset",
                                     "scan_coverage": coverage},
                                    role=role)

            if saw_episode_index:
                ep_keys = [k for k in chan_stats
                           if isinstance(k[0], tuple)
                           and k[0][0] == "episode"
                           and k[1] == fi and k[2] == d]
                assessed_eps = 0
                const_eps = 0
                insufficient_eps = 0
                for k in ep_keys:
                    s = chan_stats[k]
                    if s.finite < 2:
                        insufficient_eps += 1
                        continue
                    assessed_eps += 1
                    if s.min == s.max:
                        const_eps += 1
                diag["episode_rollup"] = {
                    "episodes_total": len(ep_keys),
                    "episodes_assessed": assessed_eps,
                    "episodes_insufficient": insufficient_eps,
                    "episodes_constant_channel": const_eps,
                    "pct_episodes_constant": _f(
                        const_eps / assessed_eps if assessed_eps else None),
                }
            else:
                diag["episode_rollup"] = {
                    "status": "unavailable",
                    "reason": "episode_index column not present in data",
                }
            if saw_task_index:
                t_keys = [k for k in chan_stats
                          if isinstance(k[0], tuple) and k[0][0] == "task"
                          and k[1] == fi and k[2] == d]
                diag["task_scopes"] = [
                    {"task_index": k[0][1],
                     "flags": compute_flags(chan_stats[k].summary(),
                                            cfg)[0]}
                    for k in sorted(t_keys, key=lambda x: x[0][1])
                ]
            else:
                diag["task_scopes"] = {
                    "status": "unavailable",
                    "reason": "task_index column not present in data",
                }
            channels.append(diag)

    # v1.1: per-episode per-channel localization. A dataset aggregate
    # must not suppress a severe per-episode condition; every finding is
    # attributable to an exact (episode_index, feature, channel).
    episode_channels = []
    if saw_episode_index and cfg.get("include_episode_channels", True):
        ep_entries = sorted(
            (k for k in chan_stats
             if isinstance(k[0], tuple) and k[0][0] == "episode"),
            key=lambda k: (k[0][1], k[1], k[2]))
        for k in ep_entries:
            sk, fi, d = k
            eidx = sk[1]
            fname, _fdim, role = feats[fi]
            diag = diagnose_channel(
                chan_stats[k].summary(), cfg, fname, d,
                {"scope": "episode", "episode_index": eidx,
                 "scan_coverage": coverage},
                role=role)
            episode_channels.append(diag)

    # explicit assignment status per scope column. "unavailable" = the
    # column was absent from every scanned file; "partial" = some rows
    # lacked the column or carried null/invalid values; "complete" =
    # every scanned row had a valid integer value.
    def _assignment_state(col_present, nulls, invalids, without_col):
        if not col_present:
            return "unavailable"
        if without_col or nulls or invalids:
            return "partial"
        return "complete"

    ep_unassigned = (acct["episode_index_null_values"]
                     + acct["episode_index_invalid_values"])
    task_unassigned = (acct["task_index_null_values"]
                       + acct["task_index_invalid_values"])

    return {
        "diagnostic_version": DIAGNOSTIC_VERSION,
        "config_version": cfg["config_version"],
        "dataset_root": str(root),
        "dataset_id": info.get("dataset_id") or root.name,
        "codebase_version": info.get("codebase_version"),
        "features_scanned": [f for f, _, _ in feats],
        "signal_features": [f for f, _, r in feats if r == "signal"],
        "structural_features": [f for f, _, r in feats
                                if r == "structural"],
        "rows_scanned": rows_seen,
        "coverage": coverage,
        "truncated": truncated,
        "max_rows": max_rows,
        "total_frames_declared": info.get("total_frames"),
        "episodes_declared": info.get("total_episodes"),
        "row_accounting": {
            "rows_scanned": rows_seen,
            "scan_truncated": truncated,
            "configured_max_rows": max_rows,
            "rows_with_episode_index_column":
                acct["rows_with_episode_index_column"],
            "rows_without_episode_index_column":
                acct["rows_without_episode_index_column"],
            "episode_index_null_values":
                acct["episode_index_null_values"],
            "episode_index_invalid_values":
                acct["episode_index_invalid_values"],
            "episode_index_unassigned_values": ep_unassigned,
            "episode_assignment": _assignment_state(
                saw_episode_index,
                acct["episode_index_null_values"],
                acct["episode_index_invalid_values"],
                acct["rows_without_episode_index_column"]),
            "rows_with_task_index_column":
                acct["rows_with_task_index_column"],
            "rows_without_task_index_column":
                acct["rows_without_task_index_column"],
            "task_index_null_values": acct["task_index_null_values"],
            "task_index_invalid_values":
                acct["task_index_invalid_values"],
            "task_index_unassigned_values": task_unassigned,
            "task_assignment": _assignment_state(
                saw_task_index,
                acct["task_index_null_values"],
                acct["task_index_invalid_values"],
                acct["rows_without_task_index_column"]),
            "episodes_seen": len(episodes_seen)
                if saw_episode_index else None,
            "episodes_declared": info.get("total_episodes"),
            "note": "rows with null/invalid episode_index are grouped "
                    "under episode_index -1 in episode-scoped output; "
                    "they are never silently dropped. A SAMPLED scan "
                    "covers only the deterministic parquet-prefix "
                    "rows and must not be read as full-dataset "
                    "coverage.",
        },
        "scope_columns": {
            "episode_index": "available" if saw_episode_index
                             else "unavailable",
            "task_index": "available" if saw_task_index
                          else "unavailable",
        },
        "episodes_total": len(episodes_seen) if saw_episode_index else None,
        "sampling": ("deterministic parquet-prefix: rows are consumed in "
                     "sorted-file/batch order; --max-rows truncates at a "
                     "row boundary and coverage becomes SAMPLED"),
        "config": cfg,
        "channels": channels,
        "episode_channels": episode_channels,
        "notes": [
            "diagnostic flags describe signal shape only",
            "factual flags (NONFINITE, CONSTANT, HIGH_*_FRACTION) are "
            "reported even when statistical_assessment is NOT_ASSESSED",
            "structural features (episode/frame/index/task/timestamp) are "
            "reported with role=structural and are not sensor variation",
            "episode/task scopes are omitted with explicit unavailability "
            "when their index columns are absent; rows are never discarded",
            "v1.1: episode_channels localizes every finding to "
            "(episode_index, feature, channel); dataset channels remain "
            "aggregates and do not suppress per-episode conditions",
            "episode_channels can be disabled with config "
            "include_episode_channels=false (v1-sized report)",
            "no admission verdicts are produced or modified",
        ],
    }



# ---------------------------------------------------------------------------
# small numeric helpers (stdlib-only)
# ---------------------------------------------------------------------------

def _f(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v
