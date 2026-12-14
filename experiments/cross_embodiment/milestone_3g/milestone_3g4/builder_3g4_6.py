"""Correction 4.4 — deterministic builder for the 3G.4.6 package.

Assembles ``s2s_foundation_package_3g4_6/`` — byte-identical
artifacts to 3g.4.5; the bucket-partition validation lives in
consumer.py/client.py, not in artifacts.

- ``passports/passport_record_index_v2.jsonl.gz`` — index schema
  ``3g.4.3/passport_record_index_v2``; every entry additionally
  carries ``exported_record_sha256``, a canonical-JSON hash of the
  exact sanitized exported passport record at that ordinal.
- ``passports/passports_v2.jsonl.gz`` — regenerated with
  deterministic gzip (MTIME=0, fixed level, stable JSON); identical
  logical content, reproducible bytes.
- ``manifest.json`` — ``package_contract_version: 3g.4.6``.

The existing ``s2s_foundation_package/`` (3g.4.1) and
``s2s_foundation_package_3g4_2/`` are NEVER modified. All upstream
artifacts (v3.2.2 views, passports source, graphs, manifests) are
copied byte-identically; the frozen selection engine is untouched.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from experiments.cross_embodiment.milestone_3g import pamap2
from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    builder as builder341, builder_3g4_2, builder_3g4_3, export,
    recordindex, rowmaps)

M3G_DIR = Path(__file__).resolve().parents[1]
OUT_V2 = M3G_DIR / "outputs" / "v2"
OUT_V4 = M3G_DIR / "outputs" / "v4"
PKG_ROOT = Path(__file__).resolve().parent / "s2s_foundation_package_3g4_6"
ALLOWED_OUTPUT_ROOT = Path(__file__).resolve().parent

PACKAGE_CONTRACT_VERSION = "3g.4.6"
PACKAGE_ID = "pamap2-foundation-3g4v6"
SELECTION_POLICY_V322 = builder_3g4_2.SELECTION_POLICY_V322
SELECTION_V322_SHA256 = builder_3g4_2.SELECTION_V322_SHA256

SEMANTICS = dict(builder_3g4_3.SEMANTICS)
SEMANTICS["record_key_index"] = (
    "3g.4.3 uses passport_record_index_v2 "
    "(3g.4.3/passport_record_index_v2): identical occurrence binding "
    "as v1 plus exported_record_sha256 — a canonical-JSON SHA-256 of "
    "the exact sanitized exported passport record at each ordinal. "
    "content_hash remains the authoritative v3.2.2 selection "
    "fingerprint; exported_record_sha256 binds the index entry to "
    "the packaged passport bytes. Consumers verify it by streaming "
    "the passport artifact — swapped ordinals or altered records "
    "fail closed")
SEMANTICS["member_authorization"] = (
    "3g.4.3 fail-closed: missing member_diagnostics, "
    "qualifying_members, required_members, member_record_keys, "
    "group bucket or completeness data all deny; member "
    "qualification can never be None-and-authorized; "
    "temporal_window granularity proves bundle-level qualification")
SEMANTICS["coverage_gate"] = (
    "3g.4.3 exact retrieval requires literal-True coverage_ok, "
    "row_bounds_valid, row_index_basis_valid, row_bounds_state="
    "'valid' and row_index_basis='parsed_row_index'; absent, None, "
    "unknown or truthy non-Boolean values all deny. Only "
    "sample_count_and_row_span with full valid evidence retrieves")
SEMANTICS["retrieval_classes"] = (
    "retrieve_record/retrieve_segment are inspection-class paths "
    "(verdict + coverage gates, labelled); "
    "retrieve_training_record requires an explicit granularity and "
    "runs the same member authorization as "
    "permitted_training_member before any row is read")
SEMANTICS["temporal_authorization"] = (
    "3g.4.4 temporal_window granularity enforces BOTH the "
    "temporal group bucket/restrictions AND the corresponding "
    "multi-device bundle bucket/restrictions/qualification; "
    "member verdict must be known and consistent with the "
    "passport verdict; contract Booleans require literal True / "
    "type-is-bool; collection fields are type-validated; "
    "exact_row_retrievable reuses the strict coverage gate; "
    "restrictions are reported per scope")
SEMANTICS["device_window_gate_v345"] = (
    "3g.4.5 the device-window bucket is an authorization gate for "
    "EVERY granularity: blocked_retained/excluded deny, conditional "
    "or any non-empty device-window restriction requires literal-"
    "True acknowledgement, and a selected temporal group or bundle "
    "can never rehabilitate a denied device window")
SEMANTICS["member_reference_integrity_v345"] = (
    "3g.4.5 member_record_keys AND member_diagnostics record_keys "
    "are validated for BOTH multi_device_required branches: the "
    "requested record key must occur exactly once in each, the two "
    "must agree exactly, and _group_rev fails closed with "
    "SELECTION_MEMBERSHIP_AMBIGUOUS on duplicate/cross-group/"
    "cross-label record-key mappings")
SEMANTICS["restriction_scopes_v345"] = (
    "3g.4.5 restrictions_by_scope always carries record, "
    "device_window, temporal_window and multi_device_bundle; direct "
    "bundle authorization reports bundle restrictions under "
    "multi_device_bundle (never temporal_window); successful "
    "retrieve_training_record preserves all four scopes and adds "
    "all_restrictions")
SEMANTICS["bucket_partition_v346"] = (
    "3g.4.6 every record key has EXACTLY ONE device-window bucket "
    "assignment and every group id EXACTLY ONE temporal/bundle "
    "bucket assignment: complete partitions are validated (known "
    "bucket labels, ids lists, no duplicates, no unknown or "
    "missing members, restriction maps reference known ids with "
    "list-of-string values) before any reverse index is built or "
    "cached; duplicates/conflicts -> SELECTION_MEMBERSHIP_AMBIGUOUS, "
    "missing/unknown/malformed -> SELECTION_MEMBERSHIP_UNAVAILABLE")
SEMANTICS["retrieval_classes_v344"] = (
    "successful inspection retrieval returns "
    "retrieval_class=inspection_only (NOT a training permission); "
    "retrieve_training_record returns "
    "retrieval_class=training_authorized only after member "
    "authorization succeeds")
SEMANTICS["deterministic_gzip"] = (
    "3g.4.3 gzip artifacts use MTIME=0, fixed compression level 9, "
    "no embedded filename and stable sorted-key JSON — identical "
    "logical content produces byte-identical files "
    "(Python 3.9 gzip module scope)")

KNOWN_LIMITATIONS = list(builder_3g4_3.KNOWN_LIMITATIONS) + [
    "3g.4.2 packages keep index v1 semantics (no per-record "
    "exported hash); only 3g.4.3+ packages carry index v2",
    "3g.4.0-3g.4.4 packages keep their original authorization "
    "semantics; only 3g.4.5 enforces the device-window bucket "
    "gate, dual-branch member-reference validation and exact "
    "restriction scopes",
    "3g.4.0-3g.4.5 packages keep their original bucket-resolution "
    "semantics (last-write-wins); only 3g.4.6 validates complete "
    "bucket partitions",
    "deterministic gzip is scoped to artifacts written by this "
    "builder (index v2 + sanitized passports); copied upstream "
    "artifacts keep their original bytes",
]


class PackageBuildError(builder341.PackageBuildError):
    pass


def _sha256(path: Path) -> str:
    return builder341._sha256(path)


def _n_records(path: Path):
    return builder341._n_records(path)


def _assemble(dest: Path) -> dict:
    """Populate ``dest`` with the 3g.4.6 package."""
    artifact_entries = []
    for rel, src, schema, sanitize in builder_3g4_2.ARTIFACTS:
        if rel == "passports/passports_v2.jsonl.gz":
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            export.export_passports_deterministic(src, target)
        else:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
        n = _n_records(target)
        artifact_entries.append({
            "path": rel,
            "sha256": _sha256(target),
            "schema": schema,
            "n_records": n,
        })

    n_exported = _n_records(dest / "passports/passports_v2.jsonl.gz")
    refs = builder_3g4_2._load_v322_record_references()
    entries = recordindex.build_index_entries_v2(
        OUT_V2 / "passports_v2.jsonl.gz",
        dest / "passports/passports_v2.jsonl.gz", refs)
    idx_path = dest / recordindex.INDEX2_REL
    recordindex.write_index(idx_path, entries)
    artifact_entries.append({
        "path": recordindex.INDEX2_REL,
        "sha256": _sha256(idx_path),
        "schema": recordindex.INDEX2_SCHEMA,
        "n_records": len(entries),
    })

    # Source pointers + row maps: identical deterministic content.
    import json as _json
    v1_manifest = _json.loads(
        (M3G_DIR / "outputs" / "reproducibility_manifest.json")
        .read_text())
    pointers = [{
        "subject_id": s["subject_id"],
        "artifact": f"{s['subject_id']}.dat",
        "artifact_sha256": s["sha256"],
        "n_rows_valid": s.get("n_rows_valid"),
        "resolution": "external; consumer supplies base directory",
    } for s in v1_manifest.get("subjects", [])]
    source_pointers = {
        "schema": builder_3g4_2.SOURCE_POINTERS_SCHEMA,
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
            "SOURCE_POINTERS_INVALID", "; ".join(problems))
    sp_path = dest / builder_3g4_2.SOURCE_POINTERS_REL
    sp_path.write_text(
        _json.dumps(source_pointers, indent=1, sort_keys=True)
        + "\n")
    artifact_entries.append({
        "path": builder_3g4_2.SOURCE_POINTERS_REL,
        "sha256": _sha256(sp_path),
        "schema": builder_3g4_2.SOURCE_POINTERS_SCHEMA,
        "n_records": len(pointers),
    })

    data_dir = pamap2.resolve_data_dir()
    rm_entries = [{
        "path": data_dir / s["artifact"],
        "subject_id": s["subject_id"],
        "expected_valid": s.get("n_rows_valid"),
        "expected_dropped": None,
    } for s in pointers]
    dropped_counts = {}
    valid_counts = {}
    import gzip as _gz
    with _gz.open(OUT_V2 / "passports_v2.jsonl.gz", "rt") as fh:
        seen = set()
        for line in fh:
            if not line.strip():
                continue
            r = _json.loads(line)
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
    rm_path.write_text(_json.dumps(row_map_doc, indent=1,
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
            "selection_input_passport_schema": "3g.2.0",
            "selection_policy": SELECTION_POLICY_V322,
            "legacy_selection": {
                "policy": builder_3g4_2.LEGACY_SELECTION_POLICY,
                "artifact": "views/corpus_views_v2.json",
                "note": ("compatibility view only; NOT reinterpreted "
                         "under v3.2.2 semantics"),
            },
            "record_key_index": {
                "artifact": recordindex.INDEX2_REL,
                "schema": recordindex.INDEX2_SCHEMA,
                "supersedes": recordindex.INDEX_REL,
                "contract": "3g.4.6 semantics on index v2",
                "generated_by": (
                    "selection._passport_segment_meta_v3_2_2 over "
                    "the original passport stream, cross-checked "
                    "against device_window.record_references, plus "
                    "exported_record_sha256 per ordinal"),
            },
            "graph_spec": "3g.3.0",
            "engine": {
                "module": "s2s_standard_v1_3.s2s_physics_v1_3",
                "scoring_version": 2,
                "note": ("descriptive provenance only; consumers do "
                         "not need engine internals"),
            },
        },
        "datasets": [{
            "dataset_id": "pamap2",
            "n_passports": 31851,
            "n_subjects": len(pointers),
            "source_pointers": builder_3g4_2.SOURCE_POINTERS_REL,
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
            "member_authorization": (
                "group-level selection never silently authorizes "
                "every member; 3g.4.3 denies on any missing "
                "structural evidence"),
        },
    }
    (dest / "manifest.json").write_text(
        _json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def _verify_built(root: Path) -> None:
    builder_3g4_2._verify_built(root)


def build_package(dest: Path = PKG_ROOT, *,
                  overwrite: bool = False,
                  allowed_root: Optional[Path] = None) -> dict:
    """Same safety/publish model as the 3g.4.2 builder."""
    root = Path(allowed_root) if allowed_root is not None \
        else ALLOWED_OUTPUT_ROOT
    dest_res = builder341._validate_dest(Path(dest), root)
    tmp_pkg = Path(tempfile.mkdtemp(
        prefix=dest_res.name + ".building-", dir=dest_res.parent))
    try:
        manifest = _assemble(tmp_pkg)
        _verify_built(tmp_pkg)
    except Exception:
        shutil.rmtree(tmp_pkg, ignore_errors=True)
        raise
    try:
        builder_3g4_2._publish(tmp_pkg, dest_res, overwrite)
    except Exception:
        shutil.rmtree(tmp_pkg, ignore_errors=True)
        raise
    return manifest


if __name__ == "__main__":
    m = build_package(overwrite=True)
    print(f"[3g.4.6] built {PKG_ROOT} with {len(m['artifacts'])} "
          f"artifacts")
