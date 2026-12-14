"""7A.3 — deterministic builder for the RealWorld foundation
package ``s2s_foundation_package_realworld/`` (contract
``3g.4.7-realworld``).

Assembles the same artifact surface as 3G.4.6 where the contract
is dataset-generic (sanitized passports, v1/v3.2.2 views, record
index v2), plus a RealWorld-specific source layer:

- ``SOURCE_POINTERS.json`` — schema
  ``3g.4.7-realworld/source_pointers_v2``; one entry per
  (subject, activity-session, position) merged stream.
- ``provenance/source_row_maps_rw.json`` — schema
  ``3g.4.7-realworld/source_row_map_v1``; per-stream parsed→
  source row maps.

The frozen selection engine, package 3G.4.6 and all PAMAP2
artifacts are untouched.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

from experiments.cross_embodiment.milestone_3g.milestone_3g4 import (
    export, recordindex)
from experiments.cross_embodiment.milestone_realworld import (
    rowmaps_rw, spec_rw as spec)

HERE = Path(__file__).resolve().parent
OUT_V2 = HERE / "outputs" / "v2"
OUT_V1 = HERE / "outputs"
PKG = HERE / "s2s_foundation_package_realworld"

PACKAGE_CONTRACT_VERSION = "3g.4.7-realworld"
PACKAGE_ID = "realworld2016-foundation-3g4v7rw"
POINTERS_SCHEMA = "3g.4.7-realworld/source_pointers_v2"
SEMANTICS = {
    "record_key_index": ("3g.4.3/passport_record_index_v2 semantics "
                         "reused: passport_record_index_v2 binds "
                         "record_key to sanitized exported ordinal "
                         "+ exported_record_sha256"),
    "source_pointers": ("per-stream (participant:session:device) "
                        "merged acc+gyro CSV artifacts; external "
                        "resolution, sha256-verified"),
    "row_maps": ("per-stream parsed_row_index -> source_row_index "
                 "maps over merged CSVs"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _n_records(path: Path) -> int:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return sum(1 for line in f if line.strip())


def _stream_inventory() -> list:
    """(stream_key, artifact, sha256, n_rows_valid, drops,
    container) for every merged stream."""
    man = json.loads(
        (OUT_V1 / "reproducibility_manifest.json").read_text())
    out = []
    for subj in man["subjects"]:
        sid = subj["subject_id"]
        for st in subj["streams"]:
            if "error" in st:
                continue
            key = f"{sid}:{st['session']}:{st['device']}"
            # rescan merged CSV for dropped source rows (strict
            # rule identical to realworld.load_merged_stream)
            csv_path = (Path(spec.EXTRACTED_DIR).expanduser()
                        / st["artifact"])
            drops = []
            n_source = 0
            header = False
            with open(csv_path) as f:
                for line in f:
                    sri = n_source
                    n_source += 1
                    if not header:
                        header = True
                        continue
                    parts = line.strip().split(",")
                    if not parts or parts == [""]:
                        drops.append(sri)
                    elif len(parts) != 8:
                        drops.append(sri)
                    else:
                        try:
                            [float(x) for x in parts[1:]]
                        except ValueError:
                            drops.append(sri)
            # source_row_index == merged-CSV file line number; the
            # header occupies index 0 (realworld.py convention:
            # "header_source_row_index": 0). The frozen rowmaps
            # helpers treat every listed index as non-parsed, so 0
            # is included alongside malformed data lines — this
            # yields the exact file-line mapping.
            drops = [0] + drops
            out.append({
                "stream_key": key,
                "subject_id": key,   # validator requires uniqueness
                "participant": sid,
                "session": st["session"],
                "device": st["device"],
                "artifact": st["artifact"],
                "artifact_sha256": st["sha256"],
                "n_rows_valid": st["n_rows_valid"],
                "n_source_rows": n_source,
                "container": st.get("container", {}),
                "_drops": drops,
            })
    return out


def assemble() -> dict:
    if PKG.exists():
        shutil.rmtree(PKG)
    for d in ("passports", "views", "provenance", "manifests",
              "reports"):
        (PKG / d).mkdir(parents=True, exist_ok=True)

    artifact_entries = []

    # --- sanitized deterministic passport export ---
    src_pp = OUT_V2 / "passports_v2.jsonl.gz"
    dst_pp = PKG / "passports" / "passports_v2.jsonl.gz"
    export.export_passports_deterministic(src_pp, dst_pp)
    artifact_entries.append({
        "path": "passports/passports_v2.jsonl.gz",
        "sha256": _sha256(dst_pp),
        "schema": "3g.2.0",
        "n_records": _n_records(dst_pp)})

    # --- views (byte copies) ---
    for rel, schema in (
            ("views/corpus_views_v3_2_2.json",
             "3g.2.selection.v3.2.2"),
            ("views/corpus_views_v2.json", "3g.2.selection.v1")):
        src = OUT_V2 / Path(rel).name
        dst = PKG / rel
        shutil.copyfile(src, dst)
        artifact_entries.append({
            "path": rel, "sha256": _sha256(dst),
            "schema": schema,
            "n_records": _n_records(dst)
            if rel.endswith(".jsonl.gz") else None})

    # --- record index v2 ---
    views_doc = json.loads(
        (OUT_V2 / "corpus_views_v3_2_2.json").read_text())
    refs = views_doc["device_window"]["record_references"]
    entries = recordindex.build_index_entries_v2(
        src_pp, dst_pp, refs)
    idx_path = PKG / recordindex.INDEX2_REL
    recordindex.write_index(idx_path, entries)
    artifact_entries.append({
        "path": recordindex.INDEX2_REL,
        "sha256": _sha256(idx_path),
        "schema": recordindex.INDEX2_SCHEMA,
        "n_records": len(entries)})

    # --- SOURCE_POINTERS (per-stream) ---
    streams = _stream_inventory()
    pointers = []
    row_map_streams = {}
    for s in streams:
        pointers.append({
            "subject_id": s["subject_id"],
            "stream_key": s["stream_key"],
            "participant": s["participant"],
            "session": s["session"],
            "device": s["device"],
            "artifact": s["artifact"],
            "artifact_sha256": s["artifact_sha256"],
            "n_rows_valid": s["n_rows_valid"],
            "container": s["container"],
            "resolution": "external; consumer supplies base "
                          "directory",
        })
        row_map_streams[s["stream_key"]] = {
            "stream_key": s["stream_key"],
            "artifact": s["artifact"],
            "source_sha256": s["artifact_sha256"],
            "n_source_rows": s["n_source_rows"],
            "n_parsed_rows": s["n_rows_valid"],
            "dropped_source_row_indices": s["_drops"],
        }
    # NOTE: export.validate_source_pointers (frozen 3G.4.x) requires
    # a "subjects" list with unique subject_id + bare-filename
    # artifact + sha256. Each RealWorld "subject" entry is one
    # (participant:session:device) stream; subject_id carries the
    # stream_key so consumer _pointer_for_key resolves it.
    pointers_doc = {
        "schema": POINTERS_SCHEMA,
        "dataset_id": spec.DATASET_ID,
        "note": ("raw merged-stream CSVs are NOT bundled; resolve "
                 "artifact names against a consumer-supplied "
                 "directory and verify sha256. An unverified or "
                 "missing source is never reported as verified. "
                 "Each stream derives deterministically from the "
                 "distribution zips recorded in 'container'. "
                 "'subjects' entries are per-stream; subject_id "
                 "equals stream_key."),
        "subjects": pointers,
        "streams": pointers,
    }
    sp_path = PKG / "SOURCE_POINTERS.json"
    sp_path.write_text(json.dumps(pointers_doc, indent=1))
    artifact_entries.append({
        "path": "SOURCE_POINTERS.json",
        "sha256": _sha256(sp_path),
        "schema": POINTERS_SCHEMA,
        "n_records": len(pointers)})

    rm_doc = {
        "schema": rowmaps_rw.ROW_MAP_SCHEMA,
        "dataset_id": spec.DATASET_ID,
        "note": ("per-stream parsed_row_index -> source_row_index "
                 "maps over merged acc+gyro CSVs; "
                 "source_row_index is the CSV file line number and "
                 "the header occupies index 0, so "
                 "dropped_source_row_indices always contains 0 "
                 "plus any malformed data lines"),
        "streams": row_map_streams,
    }
    rm_path = PKG / "provenance" / rowmaps_rw.ROW_MAP_FILENAME
    rm_path.write_text(json.dumps(rm_doc))
    artifact_entries.append({
        "path": f"provenance/{rowmaps_rw.ROW_MAP_FILENAME}",
        "sha256": _sha256(rm_path),
        "schema": rowmaps_rw.ROW_MAP_SCHEMA,
        "n_records": len(row_map_streams)})

    # --- manifests / reports ---
    v1man = json.loads(
        (OUT_V1 / "reproducibility_manifest.json").read_text())
    v2man = {
        "milestone": "7A.3-realworld-3g.2",
        "spec_version": spec.SPEC_VERSION,
        "selection_policy_version":
            "3g.2.selection.v3.2.2",
        "engine": {"module": spec.ENGINE_MODULE,
                   "file": spec.ENGINE_FILE,
                   "scoring_version": spec.SCORING_VERSION},
        "inputs": v1man.get("inputs", {}),
        "outputs": {
            "passports_v2": "v2/passports_v2.jsonl.gz",
            "corpus_views_v322":
                "v2/corpus_views_v3_2_2.json",
        },
        "totals": {"n_passports": _n_records(src_pp)},
    }
    m2 = PKG / "manifests" / "reproducibility_manifest_v2.json"
    m2.write_text(json.dumps(v2man, indent=1))
    artifact_entries.append({
        "path": "manifests/reproducibility_manifest_v2.json",
        "sha256": _sha256(m2), "schema": "manifest_v2",
        "n_records": None})

    summary = json.loads(
        (OUT_V2 / "assessment_summary_v2.json").read_text())
    rep = PKG / "reports" / "assessment_summary_v2.json"
    rep.write_text(json.dumps(summary, indent=1))
    artifact_entries.append({
        "path": "reports/assessment_summary_v2.json",
        "sha256": _sha256(rep), "schema": "report_v1",
        "n_records": None})

    # --- manifest.json ---
    n_pass = _n_records(dst_pp)
    manifest = {
        "package_id": PACKAGE_ID,
        "package_contract_version": PACKAGE_CONTRACT_VERSION,
        "created_from": {
            "engine": {"module": spec.ENGINE_MODULE,
                       "file": spec.ENGINE_FILE,
                       "scoring_version": spec.SCORING_VERSION},
            "passport_schema": "3g.2.0",
            "selection_input_passport_schema": "3g.2.0",
            "selection_policy": "3g.2.selection.v3.2.2",
            "spec_version": spec.SPEC_VERSION,
            "dataset_adapter":
                "experiments.cross_embodiment."
                "milestone_realworld.realworld",
        },
        "datasets": [{
            "dataset_id": spec.DATASET_ID,
            "n_passports": n_pass,
            "n_subjects": len({s["participant"]
                               for s in pointers}),
            "n_streams": len(pointers),
            "source_pointers": "SOURCE_POINTERS.json",
        }],
        "semantics": SEMANTICS,
        "consumer_contract": {
            "enforcement": "contractual, not cryptographic",
            "integrity": "open(verify=False) permits labelled "
                         "diagnostic inspection only",
            "member_authorization": "group-level selection never "
                                    "silently authorizes every "
                                    "member",
            "no_universal_score": True,
            "consumer": "consumer_realworld.RealWorldPackage "
                        "(3g.4.7 row-bounds fix + per-stream "
                        "source layer)",
        },
        "known_limitations": [
            "RealWorld HAR human inertial evidence only",
            "robot use cases BLOCKED_NOT_ESTABLISHED",
            "per-position device clocks; window alignment by "
            "session ordinal",
            "gyro units undocumented; used as recorded",
            "semantic labels are unverified protocol annotations",
            "merged acc+gyro CSVs are deterministic derived "
            "artifacts; provenance to distribution zips recorded "
            "in SOURCE_POINTERS.container",
            "3g.3 sequence graphs not generated for this package",
        ],
        "artifacts": artifact_entries,
    }
    (PKG / "manifest.json").write_text(json.dumps(manifest,
                                                  indent=1))
    return {"package": str(PKG), "n_passports": n_pass,
            "n_artifacts": len(artifact_entries),
            "n_streams": len(pointers)}


if __name__ == "__main__":
    print(json.dumps(assemble(), indent=1))
