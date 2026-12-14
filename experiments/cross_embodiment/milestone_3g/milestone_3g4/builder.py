"""Milestone 3G.4 — deterministic S2S foundation package builder.

Assembles a self-describing ``s2s_foundation_package/`` from the
existing 3G.2/3G.3 artifacts. Raw source data is NEVER copied — only
pointers + sha256. Package output is deterministic: sorted artifact
list, canonical JSON, no timestamps inside hashed content beyond the
manifest's own declared fields.

Hardened construction (Phase 1):

- The destination must resolve strictly inside an explicit permitted
  output root (default: this module's directory). Arbitrary caller
  directories — repository root, home, dataset dirs, siblings,
  symlinks — are rejected BEFORE anything is touched. Nothing is ever
  recursively deleted based on a caller-supplied path.
- The package is built into a temporary sibling directory, fully
  verified (artifact hashes + absolute-path audit + source-pointer
  validation + consumer open), and only then published by rename.
- An existing package is replaced only when ``overwrite=True``; the
  old package is first renamed to a sibling backup and restored if
  publishing fails, so a failed replacement never destroys the last
  good package.
- Passport records are exported through ``export.sanitize_record`` so
  no local absolute filesystem path reaches the package; the 3G.1/3G.2
  source artifacts are never modified.
- ``SOURCE_POINTERS.json`` is itself a hash-pinned manifest artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from experiments.cross_embodiment.milestone_3g import pamap2
from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    export, rowmaps)

M3G_DIR = Path(__file__).resolve().parents[1]
OUT_V2 = M3G_DIR / "outputs" / "v2"
OUT_V3 = M3G_DIR / "outputs" / "v3"
PKG_ROOT = Path(__file__).resolve().parent / "s2s_foundation_package"
ALLOWED_OUTPUT_ROOT = Path(__file__).resolve().parent

PACKAGE_CONTRACT_VERSION = "3g.4.1"
PACKAGE_ID = "pamap2-foundation-3g2v2-3g3v1"
SOURCE_POINTERS_SCHEMA = "3g.4.0/source_pointers_v1"

# (package-relative path, source path, schema label, n_records or None,
#  sanitize?)
ARTIFACTS = [
    ("passports/passports_v2.jsonl.gz",
     OUT_V2 / "passports_v2.jsonl.gz", "3g.2.0", 31851, True),
    ("views/corpus_views_v2.json",
     OUT_V2 / "corpus_views_v2.json", "3g.2.selection.v1", None, False),
    ("graphs/observed_sequence_nodes_v1.jsonl.gz",
     OUT_V3 / "observed_sequence_nodes_v1.jsonl.gz",
     "3g.3.0/temporal_nodes_v1", 28357, False),
    ("graphs/observed_sequence_edges_v1.jsonl.gz",
     OUT_V3 / "observed_sequence_edges_v1.jsonl.gz",
     "3g.3.0/temporal_edges_v1", 25575, False),
    ("graphs/action_transition_candidates_v1.jsonl.gz",
     OUT_V3 / "action_transition_candidates_v1.jsonl.gz",
     "3g.3.0/action_transition_candidates_v1", 15013, False),
    ("graphs/action_transition_graph_v1.json",
     OUT_V3 / "action_transition_graph_v1.json",
     "3g.3.0/action_transition_graph_v1", 0, False),
    ("reports/gap_discontinuity_report_v1.json",
     OUT_V3 / "gap_discontinuity_report_v1.json", "report_v1", None,
     False),
    ("reports/transition_status_report_v1.json",
     OUT_V3 / "transition_status_report_v1.json", "report_v1", None,
     False),
    ("manifests/reproducibility_manifest_v2.json",
     OUT_V2 / "reproducibility_manifest_v2.json", "manifest_v2", None,
     False),
    ("manifests/reproducibility_manifest_v3.json",
     OUT_V3 / "reproducibility_manifest_v3.json", "manifest_v3", None,
     False),
]
SOURCE_POINTERS_REL = "SOURCE_POINTERS.json"

SEMANTICS = {
    "no_universal_score": True,
    "blocked_not_established_meaning":
        "mandatory evidence NOT_ASSESSED; NOT a demonstrated physical "
        "failure and silent on other use cases",
    "conditional_meaning":
        "usable only under the declared per-record restrictions",
    "association_warning":
        "shared acquisition timestamps on a merged ~100 Hz timeline; "
        "NOT sample-exact synchronization",
    "observed_edge_meaning":
        "chronological ordering only; never action composability",
    "candidate_transition_meaning":
        "assessed transition hypothesis; BLOCKED candidates are not "
        "supported graph edges",
}

KNOWN_LIMITATIONS = [
    "PAMAP2 demonstrates human inertial evidence only",
    "robot_behavior_cloning and contact_aware_manipulation are "
    "BLOCKED_NOT_ESTABLISHED for 100% of segments",
    "G_obs provides chronology, not action semantics",
    "G_act contains zero supported action transitions",
    "multi-device temporal association is WARNING; zero bundles "
    "ADMISSIBLE",
    "semantic labels are unverified experimenter protocol annotations",
    "conditional-use enforcement is contractual, not cryptographic",
    "raw source data is external; consumers must obtain it separately "
    "and verify sha256 via SOURCE_POINTERS.json",
    "passport exports are sanitized: local absolute filesystem paths "
    "are replaced by artifact basenames; source.artifact + sha256 "
    "retain full provenance",
]


class PackageBuildError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _n_records(path: Path) -> int:
    """Count records in .jsonl(.gz) or use 'records'/'edges'/'nodes'
    keys for JSON artifacts; None if not applicable."""
    name = path.name
    if name.endswith(".jsonl.gz") or name.endswith(".jsonl"):
        import gzip
        op = gzip.open if name.endswith(".gz") else open
        with op(path, "rt") as f:
            return sum(1 for line in f if line.strip())
    doc = json.loads(path.read_text())
    for k in ("n_edges", "n_records"):
        if isinstance(doc.get(k), int):
            return doc[k]
    if isinstance(doc.get("edges"), list):
        return len(doc["edges"])
    return None


def _validate_dest(dest: Path, allowed_root: Path) -> Path:
    """Resolve and validate the requested destination.

    The destination must be a non-symlink path strictly inside
    ``allowed_root``. Raises PackageBuildError otherwise — before any
    filesystem mutation.
    """
    if os.path.islink(dest):
        raise PackageBuildError(
            "UNSAFE_DESTINATION",
            f"destination is a symlink: {dest}")
    allowed_res = Path(allowed_root).resolve()
    dest_res = Path(dest).resolve()
    if dest_res == allowed_res or allowed_res not in dest_res.parents:
        raise PackageBuildError(
            "DESTINATION_OUTSIDE_ROOT",
            f"destination {dest_res} is not strictly inside permitted "
            f"output root {allowed_res}")
    # reject symlinked ancestors inside the permitted root too
    probe = allowed_res
    for part in dest_res.relative_to(allowed_res).parts[:-1]:
        probe = probe / part
        if probe.is_symlink():
            raise PackageBuildError(
                "UNSAFE_DESTINATION",
                f"symlinked ancestor in destination: {probe}")
    if dest_res.exists():
        if not dest_res.is_dir():
            raise PackageBuildError(
                "UNSAFE_DESTINATION",
                f"destination exists and is not a directory: {dest_res}")
    elif not dest_res.parent.is_dir():
        raise PackageBuildError(
            "DESTINATION_PARENT_MISSING",
            f"destination parent does not exist: {dest_res.parent}")
    return dest_res


def _assemble(dest: Path) -> dict:
    """Populate ``dest`` (an empty temp dir) with the package."""
    artifact_entries = []
    for rel, src, schema, _n, sanitize in ARTIFACTS:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if sanitize:
            export.export_passports(src, target)
        else:
            shutil.copyfile(src, target)
        n = _n if _n is not None else _n_records(target)
        artifact_entries.append({
            "path": rel,
            "sha256": _sha256(target),
            "schema": schema,
            "n_records": n,
        })

    # Source pointers: raw data stays external; filename + hash only.
    v1_manifest = json.loads(
        (OUT_V2.parent / "reproducibility_manifest.json").read_text())
    pointers = []
    for s in v1_manifest.get("subjects", []):
        pointers.append({
            "subject_id": s["subject_id"],
            "artifact": f"{s['subject_id']}.dat",
            "artifact_sha256": s["sha256"],
            "n_rows_valid": s.get("n_rows_valid"),
            "resolution": "external; consumer supplies base directory",
        })
    source_pointers = {
        "schema": SOURCE_POINTERS_SCHEMA,
        "dataset_id": "pamap2",
        "note": ("raw source files are NOT bundled; resolve artifact "
                 "names against a consumer-supplied directory and "
                 "verify sha256. An unverified or missing source is "
                 "never reported as verified."),
        "subjects": pointers,
    }
    problems = export.validate_source_pointers(source_pointers)
    if problems:
        raise PackageBuildError(
            "SOURCE_POINTERS_INVALID",
            "; ".join(problems))
    sp_path = dest / SOURCE_POINTERS_REL
    sp_path.write_text(
        json.dumps(source_pointers, indent=1, sort_keys=True) + "\n")
    artifact_entries.append({
        "path": SOURCE_POINTERS_REL,
        "sha256": _sha256(sp_path),
        "schema": SOURCE_POINTERS_SCHEMA,
        "n_records": len(pointers),
    })

    # Phase 3: exact source-row maps for segment retrieval. Built
    # deterministically from the raw sources; counts are verified
    # against the passport-recorded n_rows_valid / dropped counts.
    data_dir = pamap2.resolve_data_dir()
    rm_entries = []
    for s in pointers:
        subj = s["subject_id"]
        f = data_dir / s["artifact"]
        rm_entries.append({
            "path": f, "subject_id": subj,
            "expected_valid": s.get("n_rows_valid"),
            "expected_dropped": None,  # filled below
        })
    # dropped counts come from the v2 passports' source blocks
    import gzip as _gz
    dropped_counts = {}
    valid_counts = {}
    with _gz.open(OUT_V2 / "passports_v2.jsonl.gz", "rt") as fh:
        seen = set()
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            subj = r["scope"]["participant"]
            if subj in seen:
                continue
            seen.add(subj)
            valid_counts[subj] = r["source"]["n_rows_valid"]
            dropped_counts[subj] = \
                r["source"]["n_rows_dropped_malformed"]
            if len(seen) == len(pointers):
                break
    for e in rm_entries:
        e["expected_valid"] = valid_counts[e["subject_id"]]
        e["expected_dropped"] = dropped_counts[e["subject_id"]]
    row_map_doc = rowmaps.build_row_maps(rm_entries)
    rm_path = dest / "provenance" / rowmaps.ROW_MAP_FILENAME
    rm_path.parent.mkdir(parents=True, exist_ok=True)
    rm_path.write_text(json.dumps(row_map_doc, indent=1,
                                  sort_keys=True) + "\n")
    artifact_entries.append({
        "path": f"provenance/{rowmaps.ROW_MAP_FILENAME}",
        "sha256": _sha256(rm_path),
        "schema": rowmaps.ROW_MAP_SCHEMA,
        "n_records": len(row_map_doc["subjects"]),
    })

    manifest = {
        "package_contract_version": PACKAGE_CONTRACT_VERSION,
        "package_id": PACKAGE_ID,
        "created_from": {
            "passport_schema": "3g.2.0",
            "selection_policy": "3g.2.selection.v1",
            "graph_spec": "3g.3.0",
            "engine": {
                "module": "s2s_standard_v1_3.s2s_physics_v1_3",
                "scoring_version": 2,
                "note": ("descriptive provenance only; consumers do not "
                         "need engine internals"),
            },
        },
        "datasets": [{
            "dataset_id": "pamap2",
            "n_passports": 31851,
            "n_subjects": len(pointers),
            "source_pointers": SOURCE_POINTERS_REL,
        }],
        "artifacts": artifact_entries,
        "use_case_profiles": [
            "inertial_movement_pretraining",
            "human_activity_learning",
            "action_sequence_learning",
            "robot_behavior_cloning",
            "contact_aware_manipulation",
        ],
        "semantics": SEMANTICS,
        "known_limitations": KNOWN_LIMITATIONS,
        "consumer_contract": {
            "enforcement": ("contractual, not cryptographic; consumers "
                            "must honor verdicts and restrictions"),
            "no_universal_score": True,
            "integrity": ("open(verify=False) permits labelled "
                          "diagnostic inspection only; all data "
                          "retrieval requires verified integrity"),
        },
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def _verify_built(root: Path) -> None:
    """Full verification of a freshly built package before publish."""
    from experiments.cross_embodiment.milestone_3g.milestone_3g4 import \
        consumer
    consumer.FoundationPackage.open(root, verify=True)
    hits = export.find_absolute_paths(root)
    if hits:
        raise PackageBuildError(
            "ABSOLUTE_PATH_LEAK",
            f"{len(hits)} absolute-path strings in built package, "
            f"e.g. {hits[0]}")


def _publish(tmp_pkg: Path, dest: Path, overwrite: bool) -> None:
    """Atomically-ish publish ``tmp_pkg`` to ``dest``.

    Existing destination is moved to a sibling backup first and
    restored if anything fails; the backup is removed only after the
    new package verifies at its final location.
    """
    backup = None
    if dest.exists():
        if not overwrite:
            raise PackageBuildError(
                "PACKAGE_EXISTS",
                f"{dest} exists; pass overwrite=True to replace a "
                "verified package")
        backup = dest.with_name(dest.name + ".replaced-")
        n = 0
        while backup.exists():
            n += 1
            backup = dest.with_name(
                f"{dest.name}.replaced-{n}")
        os.rename(dest, backup)
    try:
        os.rename(tmp_pkg, dest)
        _verify_built(dest)
    except Exception:
        if dest.exists():
            shutil.rmtree(dest)
        if backup is not None and backup.exists():
            os.rename(backup, dest)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup)


def build_package(dest: Path = PKG_ROOT, *,
                  overwrite: bool = False,
                  allowed_root: Optional[Path] = None) -> dict:
    """Build the package deterministically into ``dest``.

    ``dest`` must resolve strictly inside ``allowed_root`` (default:
    this module's directory — the only permitted package-output root).
    The build happens in a temporary sibling directory, is fully
    verified, and is published by rename. An existing ``dest`` is only
    replaced when ``overwrite=True`` and only after the replacement
    verifies; the previous package is preserved as a sibling backup
    until then.
    """
    root = Path(allowed_root) if allowed_root is not None \
        else ALLOWED_OUTPUT_ROOT
    dest_res = _validate_dest(Path(dest), root)
    tmp_pkg = Path(tempfile.mkdtemp(
        prefix=dest_res.name + ".building-", dir=dest_res.parent))
    try:
        manifest = _assemble(tmp_pkg)
        _verify_built(tmp_pkg)
    except Exception:
        shutil.rmtree(tmp_pkg, ignore_errors=True)
        raise
    try:
        _publish(tmp_pkg, dest_res, overwrite)
    except Exception:
        shutil.rmtree(tmp_pkg, ignore_errors=True)
        raise
    return manifest


if __name__ == "__main__":
    m = build_package(overwrite=True)
    print(f"[3g.4] built {PKG_ROOT} with {len(m['artifacts'])} artifacts")
