"""Training-selection bridge: verified S2S admission manifest ->
LeRobot episode selection.

Consumes an ``s2s.admission_manifest.v1`` manifest that has passed
``s2s_admission.core.verify_manifest`` (integrity AND semantic
decision verification) and produces a deterministic,
machine-readable ``s2s.training_selection.v1`` document listing the
episode indices a downstream loader (e.g. ``LeRobotDataset``) should
use.

Selection policy (fail-closed):

- ``ADMISSIBLE`` episodes are selected by default.
- ``CONDITIONAL`` episodes are selected only with explicit
  ``include_conditional=True`` opt-in; their restrictions are copied
  into the selection record.
- ``BLOCKED_NOT_ESTABLISHED``, ``INADMISSIBLE`` and any unknown
  verdict are always excluded, with reasons.

No episode is ever substituted, invented or silently included. The
module is stdlib-only; the optional source-dataset existence check
uses pyarrow lazily (same optional dependency as the LeRobot v3
adapter).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from . import ADMISSION_VERSION, PROFILE_VERSION
from . import core
from .lerobot_v3 import ADAPTER_VERSION

SELECTION_VERSION = "s2s.training_selection.v1"
SELECTION_ADAPTER_VERSION = "s2s.training_selection.v1"

# verdicts eligible for selection, in precedence order
_SELECTABLE = ("ADMISSIBLE", "CONDITIONAL")


class SelectionError(Exception):
    """Structured selection failure (manifest invalid, source check
    failed, etc.). Carries a JSON-serialisable payload."""

    def __init__(self, code, message, **extra):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra

    def to_dict(self):
        d = {"error": self.code, "message": self.message}
        d.update(self.extra)
        return d


def _utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_manifest(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError("manifest_unreadable",
                             f"cannot read manifest {path}: {exc}")


def _verify(manifest_path, manifest, profile_path, requirements_path):
    """Run the engine's independent manifest verification. Selection
    is refused unless integrity AND semantic decision verification
    both pass."""
    profile = None
    if profile_path:
        try:
            profile = core.load_profile(profile_path)
        except Exception as exc:
            raise SelectionError(
                "profile_unreadable",
                f"cannot load profile {profile_path}: {exc}")
    try:
        report = core.verify_manifest(
            manifest_path, profile=profile,
            requirements_path=requirements_path)
    except Exception as exc:
        raise SelectionError("manifest_verify_failed",
                             f"verify_manifest raised: {exc}")
    if not report.get("integrity_passed"):
        raise SelectionError(
            "manifest_integrity_failed",
            "manifest failed integrity verification; refusing to "
            "select episodes",
            verify_report=report)
    if not report.get("decisions_verified"):
        raise SelectionError(
            "manifest_decisions_unverified",
            "manifest semantic decision verification did not pass; "
            "refusing to select episodes",
            verify_report=report)
    return report


def _classify(manifest, include_conditional):
    """Split manifest episodes into selected/excluded. Deterministic:
    output ordering is by episode_index."""
    selected, excluded = [], []
    for e in sorted(manifest["episodes"],
                    key=lambda x: x["episode_index"]):
        idx = e["episode_index"]
        verdict = e.get("admission")
        reasons = list(e.get("reasons") or [])
        if verdict == "ADMISSIBLE":
            selected.append({
                "episode_index": idx,
                "record_id": e.get("record_id"),
                "verdict": "ADMISSIBLE",
                "restrictions": [],
            })
        elif verdict == "CONDITIONAL":
            if include_conditional and e.get("conditional_acknowledged"):
                selected.append({
                    "episode_index": idx,
                    "record_id": e.get("record_id"),
                    "verdict": "CONDITIONAL",
                    "restrictions": list(e.get("restrictions") or []),
                })
            else:
                why = ("conditional_opt_in_required"
                       if not include_conditional
                       else "conditional_not_acknowledged")
                excluded.append({
                    "episode_index": idx,
                    "record_id": e.get("record_id"),
                    "verdict": verdict,
                    "reasons": reasons + [why],
                })
        else:
            excluded.append({
                "episode_index": idx,
                "record_id": e.get("record_id"),
                "verdict": verdict if verdict in
                ("INADMISSIBLE", "BLOCKED_NOT_ESTABLISHED")
                else "UNKNOWN_VERDICT",
                "reasons": reasons or ["no_admission_reason_recorded"],
            })
    return selected, excluded


def _source_episode_indices(dataset_root):
    """Return the set of episode_index values declared by the
    dataset's meta/episodes parquet shards. Requires pyarrow (lazy).
    Raises SelectionError on any failure — a source check that cannot
    run is a failure, not a pass."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SelectionError(
            "pyarrow_required",
            "source existence check requires pyarrow; install "
            "s2s-admission[lerobot] or `pip install pyarrow`")
    root = Path(dataset_root)
    ep_dir = root / "meta" / "episodes"
    files = sorted(ep_dir.rglob("*.parquet")) if ep_dir.is_dir() else []
    if not files:
        raise SelectionError(
            "source_metadata_missing",
            f"no meta/episodes/**/*.parquet under {root}")
    indices = set()
    for f in files:
        for row in pq.read_table(f).to_pylist():
            idx = row.get("episode_index")
            if isinstance(idx, int) and not isinstance(idx, bool):
                indices.add(idx)
    return indices


def _info_total_episodes(dataset_root):
    info_path = Path(dataset_root) / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionError("source_info_unreadable",
                             f"cannot read {info_path}: {exc}")
    total = info.get("total_episodes")
    if not isinstance(total, int) or isinstance(total, bool):
        raise SelectionError("source_info_invalid",
                             "meta/info.json lacks integer "
                             "total_episodes")
    return total


def select_episodes(manifest_path, profile_path=None,
                    requirements_path=None, include_conditional=False,
                    dataset_root=None, created_at=None):
    """Build a verified training-selection document.

    Returns ``(selection_dict, verify_report)``. Raises
    ``SelectionError`` whenever verification or the source check
    fails — no partial selection is ever returned.
    """
    manifest_path = str(manifest_path)
    manifest = _load_manifest(manifest_path)
    if manifest.get("manifest_version") != "s2s.admission_manifest.v1":
        raise SelectionError(
            "unsupported_manifest_version",
            f"expected s2s.admission_manifest.v1, got "
            f"{manifest.get('manifest_version')!r}")
    verify_report = _verify(manifest_path, manifest, profile_path,
                            requirements_path)
    selected, excluded = _classify(manifest, include_conditional)

    # -- source existence check -------------------------------------
    source_check = {"performed": False, "method": None}
    if dataset_root is not None:
        total = _info_total_episodes(dataset_root)
        have = _source_episode_indices(dataset_root)
        missing = sorted(
            s["episode_index"] for s in selected
            if s["episode_index"] not in have)
        out_of_bounds = sorted(
            s["episode_index"] for s in selected
            if not (0 <= s["episode_index"] < total))
        if missing or out_of_bounds:
            raise SelectionError(
                "selected_episodes_absent_in_source",
                "selected episode indices are not present in the "
                "source dataset; refusing to emit selection",
                absent_from_episode_metadata=missing,
                out_of_bounds=out_of_bounds)
        source_check = {
            "performed": True,
            "method": "meta/episodes parquet episode_index set "
                      "+ info.json total_episodes bound",
            "dataset_root": str(Path(dataset_root).resolve()),
            "dataset_total_episodes": total,
            "dataset_declared_episode_count": len(have),
        }
    else:
        source_check = {
            "performed": False,
            "method": None,
            "note": "pass --dataset-root to verify selected indices "
                    "against the source dataset's episode metadata",
        }

    sel_ids = [s["episode_index"] for s in selected]
    if sel_ids != sorted(set(sel_ids)):
        raise SelectionError("selection_not_deterministic",
                             "internal error: selection ordering "
                             "violation")

    counts = {}
    for e in manifest["episodes"]:
        counts[e["admission"]] = counts.get(e["admission"], 0) + 1

    selection = {
        "selection_version": SELECTION_VERSION,
        "selection_adapter_version": SELECTION_ADAPTER_VERSION,
        "admission_version": ADMISSION_VERSION,
        "profile_version": PROFILE_VERSION,
        "dataset": {
            "dataset_id": manifest.get("profile", {}).get("dataset_id"),
            "profile_sha256": manifest.get("profile", {}).get("sha256"),
        },
        "requirements": manifest.get("requirements"),
        "manifest": {
            "manifest_version": manifest.get("manifest_version"),
            "manifest_sha256": manifest.get("manifest_sha256"),
            "admission_version": manifest.get("admission_version"),
            "path": manifest_path,
        },
        "engine": {
            "package": "s2s-admission",
            "admission_version": manifest.get("admission_version"),
        },
        "lerobot_adapter": {
            "adapter_version": ADAPTER_VERSION,
            "selection_schema": SELECTION_VERSION,
        },
        "policy": {
            "include_conditional": bool(include_conditional),
            "default_verdicts": ["ADMISSIBLE"],
            "conditional_requires_acknowledgement": True,
            "never_selected": ["INADMISSIBLE",
                               "BLOCKED_NOT_ESTABLISHED"],
        },
        "created_at_utc": created_at or _utcnow(),
        "source_check": source_check,
        "counts": {
            "manifest_verdict_counts": counts,
            "selected": len(selected),
            "excluded": len(excluded),
            "excluded_by_verdict": _verdict_counts(excluded),
        },
        # Deterministic primary output: sorted unique episode
        # indices compatible with LeRobotDataset(..., episodes=...)
        "episode_indices": sel_ids,
        "record_ids": [s["record_id"] for s in selected],
        "selected": selected,
        "excluded": excluded,
        "lerobot_loader": {
            "note": "pass episode_indices to the dataset loader's "
                    "episode-selection argument, e.g. "
                    "LeRobotDataset(<dataset_root>, episodes="
                    "selection['episode_indices']); verify the "
                    "signature against the installed lerobot "
                    "version",
            "episodes_argument": sel_ids,
        },
        "verification": {
            "integrity_passed": verify_report.get("integrity_passed"),
            "decisions_verified":
                verify_report.get("decisions_verified"),
            "all_passed": verify_report.get("all_passed"),
        },
    }
    return selection, verify_report


def _verdict_counts(excluded):
    out = {}
    for e in excluded:
        out[e["verdict"]] = out.get(e["verdict"], 0) + 1
    return out


def write_selection(selection, out_path):
    Path(out_path).write_text(
        json.dumps(selection, indent=1) + "\n")
    return out_path
