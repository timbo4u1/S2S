"""Milestone 3G.3 Phase 4 runner — evidence-backed G_act v2, scope-
hardened G_obs v2 and completeness-checked selection views v2.

Reads the SAME 3G.2 v2 passports as 3G.3; writes NEW versioned
artifacts under outputs/v4/. Historical v3 artifacts are never
touched. For PAMAP2 the expected result is preserved: zero supported
transitions (all four mandatory conditions NOT_ASSESSED) and zero
complete-but-unverified bundles beyond the WARNING association cap.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cross_embodiment.milestone_3g import (pamap2, spec,
                                                     selection,
                                                     temporal_audit)
from experiments.cross_embodiment.milestone_3g.milestone_3g3 import \
    action_graph, evidence as evidence_mod, obs_graph, spec3g3

M3G_DIR = Path(__file__).resolve().parents[1]
OUT_V2 = M3G_DIR / "outputs" / "v2"
OUT_V4 = M3G_DIR / "outputs" / "v4"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_passports(path: Path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl_gz(path: Path, records) -> None:
    tmp = path.with_name(path.name[:-3])
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True,
                               separators=(",", ":")) + "\n")
    with open(tmp, "rb") as fi, gzip.open(str(tmp) + ".gz", "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    tmp.unlink()


_SHA256_HEX = frozenset("0123456789abcdefABCDEF")


class PassportProvenanceError(ValueError):
    """Raised when a passport's recorded source provenance cannot be
    bound to the exact raw subject file it was generated from.

    Carries ``failures``: a list of ``{"index", "participant",
    "failures": [{"field", "expected", "observed"}, ...]}`` records.
    No raw sensor values are included."""

    def __init__(self, failures):
        self.failures = list(failures)
        summary = "; ".join(
            f"passport[{f.get('index')}] participant="
            f"{f.get('participant')!r} fields="
            + ",".join(x["field"] for x in f["failures"])
            for f in self.failures[:10])
        if len(self.failures) > 10:
            summary += f"; ... and {len(self.failures) - 10} more"
        super().__init__(
            "passport source provenance validation failed "
            f"({len(self.failures)} passport(s)): {summary}")


def _is_sha256_hex(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in _SHA256_HEX for c in value))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _load_subjects_verified(data_dir=None):
    """Load every ``subject*.dat`` once and enforce subject-level
    integrity before any passport is matched:

    - ``subject_id`` (file stem) must be unique across loaded files;
    - the strict parser's accounting invariant must hold:
      ``n_source_rows == n_rows_valid + n_rows_dropped_malformed``.
    """
    sds = {}
    for path in pamap2.subject_files(data_dir):
        sd = pamap2.load_subject(path)
        if sd.subject_id in sds:
            other = sds[sd.subject_id]
            raise PassportProvenanceError([{
                "index": None, "participant": sd.subject_id,
                "failures": [{
                    "field": "subject_id",
                    "expected": "unique subject_id per loaded file",
                    "observed": (f"duplicate subject_id "
                                 f"{sd.subject_id!r} from "
                                 f"{Path(other.path).name} and "
                                 f"{Path(sd.path).name}"),
                }]}])
        expected_src = sd.n_rows_valid + sd.n_rows_dropped_malformed
        if sd.n_source_rows != expected_src:
            raise PassportProvenanceError([{
                "index": None, "participant": sd.subject_id,
                "failures": [{
                    "field": "parser_accounting",
                    "expected": ("n_source_rows == n_rows_valid + "
                                 "n_rows_dropped_malformed"),
                    "observed": (f"n_source_rows={sd.n_source_rows}, "
                                 f"n_rows_valid={sd.n_rows_valid}, "
                                 f"n_rows_dropped_malformed="
                                 f"{sd.n_rows_dropped_malformed}"),
                }]}])
        sds[sd.subject_id] = sd
    return sds


def _passport_provenance_failures(p, sd):
    """Return the list of provenance/bounds failures for one passport
    against its loaded ``SubjectData``. Empty list means fully bound."""
    fails = []
    src = p.get("source") or {}
    artifact = src.get("artifact")
    if artifact != Path(sd.path).name:
        fails.append({"field": "source.artifact",
                      "expected": Path(sd.path).name,
                      "observed": artifact})
    sha = src.get("sha256")
    if not _is_sha256_hex(sha):
        fails.append({
            "field": "source.sha256",
            "expected": "64-character hexadecimal SHA-256",
            "observed": ("missing" if sha is None else
                         f"malformed ({type(sha).__name__}, "
                         f"len={len(sha) if isinstance(sha, str) else '-'})"),
        })
    elif sha.lower() != sd.sha256.lower():
        fails.append({"field": "source.sha256",
                      "expected": sd.sha256,
                      "observed": sha})
    for f in ("n_rows_valid", "n_rows_dropped_malformed"):
        v = src.get(f)
        exp = getattr(sd, f)
        if not _is_int(v) or v != exp:
            fails.append({"field": f"source.{f}",
                          "expected": exp,
                          "observed": ("missing" if v is None else v)})
    if "n_source_rows" in src:
        v = src["n_source_rows"]
        exp = sd.n_rows_valid + sd.n_rows_dropped_malformed
        if not _is_int(v) or v != exp:
            fails.append({"field": "source.n_source_rows",
                          "expected": exp, "observed": v})
    seg = p.get("segment") or {}
    # Historical 3g.1/3g.2 passports predate the row_index_basis field;
    # their row_start/row_end_exclusive are defined as parsed-array
    # positions (see pamap2.window_source_rows consumers and the Phase-2
    # audit). An absent basis is accepted as that historical basis; any
    # other recorded basis is rejected.
    basis = seg.get("row_index_basis", "parsed_row_index")
    if basis != "parsed_row_index":
        fails.append({"field": "segment.row_index_basis",
                      "expected": "parsed_row_index",
                      "observed": basis})
    s, e = seg.get("row_start"), seg.get("row_end_exclusive")
    ns = seg.get("n_samples")
    if not _is_int(s) or s < 0:
        fails.append({"field": "segment.row_start",
                      "expected": "integer >= 0",
                      "observed": s})
    if not (_is_int(e) and _is_int(s)):
        fails.append({"field": "segment.row_end_exclusive",
                      "expected": "integer > row_start",
                      "observed": e})
    elif e <= s:
        fails.append({"field": "segment.row_end_exclusive",
                      "expected": f"integer > row_start ({s})",
                      "observed": e})
    elif e > sd.n_rows_valid:
        fails.append({"field": "segment.row_end_exclusive",
                      "expected": f"integer <= n_rows_valid "
                                  f"({sd.n_rows_valid})",
                      "observed": e})
    if _is_int(s) and _is_int(e) and e > s:
        if not _is_int(ns) or ns != e - s:
            fails.append({"field": "segment.n_samples",
                          "expected": e - s, "observed": ns})
    return fails


def _subject_source_identities(sds):
    """Manifest-safe per-subject source identities (basenames and
    hashes only — no machine-specific absolute paths, no sensor data)."""
    return [{
        "participant": sd.subject_id,
        "artifact": Path(sd.path).name,
        "sha256": sd.sha256,
        "n_source_rows": sd.n_source_rows,
        "n_rows_valid": sd.n_rows_valid,
        "n_rows_dropped_malformed": sd.n_rows_dropped_malformed,
        "parser": "milestone_3g.pamap2.load_subject/file_sha256 "
                  "(strict 54-column parser)",
        "spec_version": spec.SPEC_VERSION,
    } for sd in sorted(sds.values(), key=lambda x: x.subject_id)]


def _enrich_passports_temporal(passports, data_dir=None):
    """Return ``(enriched_passports, subject_sources)`` where each
    passport copy carries the per-window temporal evidence the unified
    G_obs classifier requires:

    - ``segment.source_row_*`` fields from
      ``pamap2.window_source_rows`` (original source_row_index basis);
    - full-interval anomaly counts (n_duplicate/n_reversal/
      n_sub_nominal/n_off_nominal/n_long_gap) from
      ``temporal_audit.assess_window_temporal``.

    Correction 2A: every passport is first bound to the exact raw
    source file recorded in its ``source`` block — participant→file
    resolution, artifact basename, SHA-256, row counts and parsed-window
    bounds are all validated BEFORE any temporal evidence is computed.
    ALL passports are validated before ANY enrichment is applied; any
    failure raises :class:`PassportProvenanceError` and no partially
    enriched passport set is ever returned.

    The historical v2 passport FILES are not modified — enrichment is
    deterministic, derived from the provenance-bound raw sources and
    the same parser/audit functions used by the Phase-2 impact audit,
    and is applied to copies only."""
    sds = _load_subjects_verified(data_dir)
    validated = []
    failures = []
    for i, p in enumerate(passports):
        participant = (p.get("scope") or {}).get("participant")
        sd = sds.get(participant)
        if sd is None:
            failures.append({
                "index": i, "participant": participant,
                "failures": [{
                    "field": "subject_file",
                    "expected": "loaded subject*.dat matching "
                                "scope.participant",
                    "observed": "no matching subject file",
                }]})
            continue
        pf = _passport_provenance_failures(p, sd)
        if pf:
            failures.append({"index": i, "participant": participant,
                             "failures": pf})
            continue
        seg = p["segment"]
        validated.append((p, sd, int(seg["row_start"]),
                          int(seg["row_end_exclusive"])))
    if failures:
        raise PassportProvenanceError(failures)

    out = []
    for p, sd, s, e in validated:
        src = pamap2.window_source_rows(sd, s, e)
        audit = temporal_audit.assess_window_temporal(
            sd.timestamps_s[s:e], src)
        q = dict(p)
        q["segment"] = dict(p["segment"])
        q["segment"].update({
            "row_index_basis": "parsed_row_index",
            "source_row_index_basis": src.get("basis",
                                              "unavailable"),
            "source_row_start": src.get("source_row_start"),
            "source_row_end_inclusive":
                src.get("source_row_end_inclusive"),
            "source_row_span": src.get("source_row_span"),
            "dropped_rows_inside_span":
                src.get("dropped_rows_inside_span"),
            "consecutive_source_rows":
                src.get("consecutive_source_rows"),
        })
        dims = dict(p["dimensions"])
        ti = dict(dims["temporal_integrity"])
        det = dict(ti.get("details", {}))
        det.update({k: int(audit["details"].get(k, 0)) for k in (
            "n_duplicate", "n_reversal", "n_sub_nominal",
            "n_off_nominal", "n_long_gap")})
        det["window_temporal_assessment"] = \
            "full_interval_audit_phase2"
        ti["details"] = det
        dims["temporal_integrity"] = ti
        q["dimensions"] = dims
        out.append(q)
    return out, _subject_source_identities(sds)


def run(data_dir=None) -> dict:
    OUT_V4.mkdir(parents=True, exist_ok=True)
    v2_gz = OUT_V2 / "passports_v2.jsonl.gz"
    passports = _load_passports(v2_gz)
    passports, temporal_sources = _enrich_passports_temporal(
        passports, data_dir)

    # --- G_obs v2 (scope-complete grouping + unified hardened
    #     temporal classification) ---
    g_obs = obs_graph.build_g_obs_v2(passports)
    obs_summary = obs_graph.graph_summary(g_obs)
    _write_jsonl_gz(OUT_V4 / "observed_sequence_nodes_v2.jsonl.gz",
                    g_obs["nodes"])
    _write_jsonl_gz(OUT_V4 / "observed_sequence_edges_v2.jsonl.gz",
                    g_obs["edges"])
    (OUT_V4 / "observed_sequence_graph_v2.json").write_text(
        json.dumps({k: v for k, v in g_obs.items()
                    if k not in ("nodes", "edges")}, indent=1))

    # --- candidate registry v2 + evidence-backed G_act v2 ---
    # PAMAP2 has no evidence source for any mandatory condition, so
    # the store is empty and every candidate is BLOCKED_NOT_ESTABLISHED.
    store = evidence_mod.make_evidence_store([])
    candidates = action_graph.build_candidates_v2(
        g_obs, spec3g3.PAMAP2_CONDITION_EVIDENCE,
        evidence_store=store)
    _write_jsonl_gz(
        OUT_V4 / "action_transition_candidates_v2.jsonl.gz",
        candidates)
    g_act = action_graph.build_g_act_v2(
        candidates, evidence_store=store, source_verifier=None,
        condition_profile=spec3g3.PAMAP2_CONDITION_PROFILE,
        g_obs=g_obs)
    (OUT_V4 / "action_transition_graph_v2.json").write_text(
        json.dumps(g_act, indent=1))

    # --- selection views v2 (frozen semantics, preserved for
    #     comparison) + v3/v3.1/v3.2/v3.2.1/v3.2.2 (Correction-3/3A/
    #     3A.1/3A.2/3A.3 hardened topology) ---
    views = selection.build_corpus_views_v2(passports)
    (OUT_V4 / "corpus_views_v2.json").write_text(
        json.dumps(views, indent=1))
    views_v3 = selection.build_corpus_views_v3(passports)
    (OUT_V4 / "corpus_views_v3.json").write_text(
        json.dumps(views_v3, indent=1))
    views_v3_1 = selection.build_corpus_views_v3_1(passports)
    (OUT_V4 / "corpus_views_v3_1.json").write_text(
        json.dumps(views_v3_1, indent=1))
    views_v3_2 = selection.build_corpus_views_v3_2(passports)
    (OUT_V4 / "corpus_views_v3_2.json").write_text(
        json.dumps(views_v3_2, indent=1))
    views_v3_2_1 = selection.build_corpus_views_v3_2_1(passports)
    (OUT_V4 / "corpus_views_v3_2_1.json").write_text(
        json.dumps(views_v3_2_1, indent=1))
    views_v3_2_2 = selection.build_corpus_views_v3_2_2(passports)
    (OUT_V4 / "corpus_views_v3_2_2.json").write_text(
        json.dumps(views_v3_2_2, indent=1))

    # --- report ---
    from collections import Counter
    cand_verdicts = Counter(c["verdict"] for c in candidates)
    (OUT_V4 / "transition_status_report_v2.json").write_text(
        json.dumps({
            "candidate_verdict_counts": dict(cand_verdicts),
            "n_candidates": len(candidates),
            "g_act_n_edges": g_act["n_edges"],
            "evidence_spec_version":
                evidence_mod.EVIDENCE_SPEC_VERSION,
            "condition_evidence_profile":
                spec3g3.PAMAP2_CONDITION_EVIDENCE,
            "note": ("zero supported edges preserved: all four "
                     "mandatory conditions NOT_ASSESSED for PAMAP2; "
                     "no evidence was fabricated"),
        }, indent=1))

    manifest = {
        "milestone": "3G.3-phase4",
        "graph_spec_version": obs_graph.G_OBS_SPEC_VERSION_V2,
        "selection_policy_version": selection.POLICY_VERSION_V3_2_2,
        "selection_policy_version_v3_2_1":
            selection.POLICY_VERSION_V3_2_1,
        "selection_policy_version_v3_2":
            selection.POLICY_VERSION_V3_2,
        "selection_policy_version_v3_1":
            selection.POLICY_VERSION_V3_1,
        "selection_policy_version_v3": selection.POLICY_VERSION_V3,
        "selection_policy_version_legacy_v2":
            selection.POLICY_VERSION_V2,
        "engine": {"modification": "none; no engine re-run"},
        "record_key_namespace": {
            "unique_segment_id": "sid:v1:<base64url(segment_id)>",
            "affected_record": "record:v1:<full_sha256>:<ordinal>",
            "uniqueness_assertion":
                "len(record_keys) == len(set(record_keys))",
        },
        "fingerprint_contract": {
            "serialization": "strict JSON-native canonical JSON",
            "rejected": ["sets", "tuples", "non-string keys",
                         "NaN", "Infinity", "objects"],
            "default_str": False,
        },
        "coverage_basis_semantics": {
            "sample_count_only": ("valid n_samples; row bounds "
                                  "unavailable; coverage_ok=True "
                                  "does not imply row-span validation"),
            "sample_count_and_row_span": ("valid sample count and "
                                          "valid row span"),
            "invalid": "malformed or inconsistent sample/row evidence",
            "row_bounds_valid_null_distinct":
                "row_bounds_valid=None is distinct from True",
        },
        "inputs": {
            "v2_passports": "outputs/v2/passports_v2.jsonl.gz",
            "v2_passports_sha256": _sha256_file(v2_gz),
            "temporal_evidence": ("per-window source_row_* and "
                                  "full-interval anomaly counts "
                                  "recomputed in-memory from raw "
                                  "PAMAP2 via pamap2."
                                  "window_source_rows + "
                                  "temporal_audit.assess_window_"
                                  "temporal; passport files "
                                  "unmodified"),
            "temporal_evidence_sources": temporal_sources,
        },
        "supersedes": {
            "g_obs": "outputs/v3/ (3g.3.0 artifacts preserved)",
            "candidates": "outputs/v3/ candidates_v1 preserved",
            "g_act": "outputs/v3/ graph_v1 preserved",
            "views": "outputs/v2/corpus_views_v2.json "
                     "(3g.2.selection.v1 preserved)",
            "views_v3": "outputs/v4/corpus_views_v3.json "
                        "(3g.2.selection.v3 preserved)",
            "views_v3_1": "outputs/v4/corpus_views_v3_1.json "
                          "(3g.2.selection.v3.1 preserved)",
            "views_v3_2": "outputs/v4/corpus_views_v3_2.json "
                          "(3g.2.selection.v3.2 preserved)",
            "views_v3_2_1": "outputs/v4/corpus_views_v3_2_1.json "
                            "(3g.2.selection.v3.2.1 preserved)",
        },
        "outputs": {
            "g_obs_nodes": "observed_sequence_nodes_v2.jsonl.gz",
            "g_obs_edges": "observed_sequence_edges_v2.jsonl.gz",
            "g_obs_meta": "observed_sequence_graph_v2.json",
            "candidates":
                "action_transition_candidates_v2.jsonl.gz",
            "g_act": "action_transition_graph_v2.json",
            "views": "corpus_views_v2.json",
            "views_v3": "corpus_views_v3.json",
            "views_v3_1": "corpus_views_v3_1.json",
            "views_v3_2": "corpus_views_v3_2.json",
            "views_v3_2_1": "corpus_views_v3_2_1.json",
            "views_v3_2_2": "corpus_views_v3_2_2.json",
            "transition_report":
                "transition_status_report_v2.json",
        },
        "totals": {
            "n_g_obs_nodes": g_obs["n_nodes"],
            "n_g_obs_edges": g_obs["n_edges"],
            "n_gap_nodes": g_obs["n_gap_nodes"],
            "n_candidates": len(candidates),
            "g_act_edges": g_act["n_edges"],
        },
    }
    for k, fn in list(manifest["outputs"].items()):
        manifest["outputs"][k + "_sha256"] = _sha256_file(
            OUT_V4 / fn)
    (OUT_V4 / "reproducibility_manifest_v4.json").write_text(
        json.dumps(manifest, indent=1))

    print(f"[3g.3p4] G_obs v2: {g_obs['n_nodes']} nodes, "
          f"{g_obs['n_edges']} edges")
    print(f"[3g.3p4] candidates v2: {len(candidates)} "
          f"{dict(cand_verdicts)}; G_act v2 edges: "
          f"{g_act['n_edges']}")
    return {"g_obs": obs_summary, "candidates": dict(cand_verdicts),
            "g_act_edges": g_act["n_edges"]}


if __name__ == "__main__":
    run()
