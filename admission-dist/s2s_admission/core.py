#!/usr/bin/env python3
"""
s2s-admission core — public product port (Milestone 8.2.4).

Generalizes the internally validated 8.2.2 admission engine
(`s2s.dataset_admission.v1`) to the `s2s.profile.v1` dataset-profile
format so it runs without any specific dataset's private artifacts.

Verdicts (unchanged semantics):
  ADMISSIBLE              — evidence + requirements both satisfied
  CONDITIONAL             — Stage-1 conditional episode admitted only
                            with explicit acknowledgement; restrictions
                            carried into the manifest
  INADMISSIBLE            — proven ineligible; requirements can never
                            rescue it
  BLOCKED_NOT_ESTABLISHED — requirements need a property the evidence
                            cannot establish (UNKNOWN / NOT_ASSESSED)

UNKNOWN is never converted to PASS. Requirements tighten admission
only; they cannot override Stage-1 restrictions.
"""
import hashlib
import json
from pathlib import Path

from . import ADMISSION_VERSION, PROFILE_VERSION
from .profile_schema import (ProfileValidationError,
                             validate_episode_schema,
                             validate_profile)
from .requirements import (RequirementsError, load_requirements,
                           validate_requirements)


class ProfileInconsistentError(Exception):
    """The profile's declared eligibility verdicts contradict its
    evidence hard gates (detectable inconsistency — NOT proof of
    adapter misrepresentation of raw source data, which the engine
    cannot verify).

    `.mismatches` / `.affected_episode_indices` are machine-readable.
    """

    def __init__(self, mismatches, dataset_id=None):
        self.mismatches = list(mismatches)
        self.dataset_id = dataset_id
        self.affected_episode_indices = sorted(
            {m["episode_index"] for m in self.mismatches})
        summary = "; ".join(
            f"episode {m['episode_index']}: {m['issue']}"
            for m in self.mismatches[:5])
        super().__init__(
            "profile evidence/eligibility inconsistency: " + summary)

    def to_dict(self):
        return {"error": "profile_inconsistent",
                "dataset_id": self.dataset_id,
                "affected_episode_indices":
                    self.affected_episode_indices,
                "consistency_mismatches": self.mismatches}


# ---------------------------------------------------------------------------
# hashing / canonicalization
# ---------------------------------------------------------------------------
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_obj(obj):
    return hashlib.sha256(json.dumps(
        obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _resolve_content_path(profile_dir, content_path):
    """Resolve an episode ``content_path`` against the profile
    directory, enforcing containment.

    Returns the canonical resolved Path. Raises ValueError with a
    machine-readable reason:
      content_path_empty / content_path_absolute /
      content_outside_profile_dir
    Symlinks are followed; a symlink whose target escapes the
    (resolved) profile directory is rejected. ``..`` segments that
    stay inside are permitted."""
    if not content_path:
        raise ValueError("content_path_empty")
    p = Path(content_path)
    if p.is_absolute():
        raise ValueError("content_path_absolute")
    base = Path(profile_dir).resolve()
    fp = (base / p).resolve()
    try:
        fp.relative_to(base)
    except ValueError:
        raise ValueError("content_outside_profile_dir")
    return fp


# ---------------------------------------------------------------------------
# profile loading + structural validation
# ---------------------------------------------------------------------------
def load_profile(path):
    """Load and validate a s2s.profile.v1 document.

    Typed schema validation (`profile_schema.validate_profile`) is
    enforced: malformed types, missing required fields and duplicate
    episode indices raise ProfileValidationError (a ValueError) with
    machine-readable diagnostics. Unknown extension fields are
    preserved and reported via ``profile["_profile_warnings"]``."""
    p = Path(path)
    profile = json.loads(p.read_text())
    validate_profile(profile)
    # content-path containment: every declared content_path must
    # resolve inside the profile directory (rejects absolute paths,
    # .. escapes and symlink escapes at load time)
    content_errors = []
    for i, e in enumerate(profile.get("episodes") or []):
        cp = e.get("content_path") if isinstance(e, dict) else None
        if cp is None:
            continue
        try:
            _resolve_content_path(p.parent, cp)
        except ValueError as exc:
            content_errors.append({
                "path": f"$.episodes[{i}].content_path",
                "expected": "relative path inside the profile "
                            "directory",
                "actual": cp, "code": "invalid_value",
                "message": str(exc)})
    if content_errors:
        raise ProfileValidationError(content_errors)
    profile["_profile_path"] = str(p)
    profile["_profile_sha256"] = sha256_file(p)
    return profile


def inspect_profile(profile):
    """Human/machine summary of a loaded profile."""
    from collections import Counter
    validate_profile(profile)
    counts = Counter(e["eligibility"]["verdict"] for e in
                     profile["episodes"])
    prov = profile["episodes"][0]["evidence"]["provenance"] \
        if profile["episodes"] else {}
    return {
        "dataset_id": profile.get("dataset_id"),
        "profile_version": profile.get("profile_version"),
        "profile_sha256": profile["_profile_sha256"],
        "n_episodes": len(profile["episodes"]),
        "eligibility_counts": dict(counts),
        "identity": profile.get("identity", {}),
        "known_limitations": profile.get("known_limitations", []),
        "action_contract": profile.get("action_contract", {}),
        "temporal": profile.get("temporal", {}),
        "modalities": profile.get("modalities", {}),
        "metadata": profile.get("metadata", {}),
        "sample_provenance": prov,
        "profile_warnings": profile.get("_profile_warnings", []),
    }


def _episode_consistency_issue(e):
    """Hard-gate re-check mirroring the frozen eligibility gates:
    INADMISSIBLE declared but evidence shows a verified pair with
    consistent dims is suspicious; CONDITIONAL/ADMISSIBLE with an
    unverified pair, missing dim, or failed finiteness is impossible.
    Returns a mismatch dict or None."""
    prov = e["evidence"]["provenance"]
    act = e["evidence"]["action_integrity"]
    hard_fail = (
        not prov.get("verified_pair")
        or act.get("dim") is None
        or act.get("all_finite") is False
    )
    verdict = e["eligibility"]["verdict"]
    if hard_fail and verdict in ("ADMISSIBLE", "CONDITIONAL"):
        return {
            "episode_index": e["episode_index"],
            "declared": verdict,
            "issue": "hard_evidence_failure_but_eligible_verdict"}
    return None


def assess_profile(profile):
    """Re-verify declared eligibility verdicts against evidence hard
    gates (fail-closed sanity check) and report the assessment."""
    from collections import Counter
    validate_profile(profile)
    episodes = []
    mismatches = []
    counts = Counter()
    for e in profile["episodes"]:
        verdict = e["eligibility"]["verdict"]
        counts[verdict] += 1
        issue = _episode_consistency_issue(e)
        if issue:
            mismatches.append(issue)
        episodes.append({
            "episode_index": e["episode_index"],
            "record_id": e["record_id"],
            "eligibility": e["eligibility"],
            "evidence_sections_present": sorted(
                e["evidence"].keys()),
            "selection_preference_key":
                e["selection_preference"].get("key"),
        })
    return {
        "profile_version": PROFILE_VERSION,
        "admission_version": ADMISSION_VERSION,
        "dataset_id": profile["dataset_id"],
        "profile_sha256": profile.get("_profile_sha256"),
        "profile_warnings": profile.get("_profile_warnings", []),
        "n_episodes": len(episodes),
        "verdict_counts": dict(counts),
        "consistency_mismatches": mismatches,
        "assess_consistent": not mismatches,
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# requirements validation — semantics identical to 8.2.2
# ---------------------------------------------------------------------------
def _ev(e):
    return e["evidence"]


# ---------------------------------------------------------------------------
# established-state semantics (0.1.1 blocker fix TS-1)
# ---------------------------------------------------------------------------
# Sentinels that never establish a property. Compared on the stripped,
# upper-cased value; "" (blank) is always unestablished.
_UNESTABLISHED_TOKENS = frozenset({
    "", "UNKNOWN", "ABSENT", "NOT_ASSESSED", "UNASSESSED", "N/A", "NA",
    "NONE", "NULL", "UNSPECIFIED", "UNVERIFIED", "PENDING", "TBD",
})

# Categorical fields: only these tokens count as established. Anything
# else — including unrecognized strings — is BLOCKED, never assumed.
_ESTABLISHED_CAMERA_SYNC = frozenset({
    "VERIFIED", "SYNCED", "VERIFIED_SYNC", "HARDWARE_SYNC"})
_ESTABLISHED_TIMESTAMPS = frozenset({
    "PRESENT", "VERIFIED", "AVAILABLE"})
_ESTABLISHED_PIPELINE = frozenset({
    "INCLUDED", "PRESENT", "IN_PIPELINE", "VERIFIED"})


def _established(value, allowed=None):
    """True iff `value` is an established evidence state.

    Blank strings, documented unknown/unestablished sentinels and
    (for categorical fields) any token outside `allowed` are NOT
    established. `allowed=None` means free-text: any non-empty,
    non-sentinel string establishes the property."""
    if not isinstance(value, str):
        return False
    v = value.strip().upper()
    if v in _UNESTABLISHED_TOKENS:
        return False
    if allowed is not None and v not in allowed:
        return False
    return True


def validate_episode(episode, r, r_sha):
    """Admission decision for one profile episode under requirements R.
    episode: one element of profile['episodes'].

    The requirements mapping is strictly validated and the episode's
    own evidence/eligibility consistency is enforced — a detected
    inconsistency raises ProfileInconsistentError rather than
    producing a decision."""
    validate_requirements(r, require_schema=False)
    validate_episode_schema(episode)
    issue = _episode_consistency_issue(episode)
    if issue:
        raise ProfileInconsistentError([issue])
    ev = _ev(episode)
    elig = episode["eligibility"]["verdict"]
    req = r.get("requires", {})
    out = {
        "episode_index": episode["episode_index"],
        "record_id": episode.get("record_id"),
        "stage1_verdict": elig,
        "admission": None,
        "reasons": [],
        "restrictions": list(
            episode["eligibility"].get("restrictions", [])),
        "conditional_acknowledged": False,
    }

    if elig == "INADMISSIBLE":
        out["admission"] = "INADMISSIBLE"
        out["reasons"] = list(
            episode["eligibility"].get("reasons", []))
        return out

    def blocked(reason):
        if out["admission"] != "INADMISSIBLE":
            out["admission"] = "BLOCKED_NOT_ESTABLISHED"
        out["reasons"].append(reason)

    def inadmissible(reason):
        out["admission"] = "INADMISSIBLE"
        out["reasons"].append(reason)

    prov = ev["provenance"]
    act = ev["action_integrity"]
    tmp = ev["temporal"]
    md = ev["metadata"]

    if req.get("verified_pair") and prov.get("verified_pair") is not True:
        inadmissible("verified_pair_required")
    if req.get("action_dim") is not None:
        if act.get("dim") is None:
            blocked("action_dim_not_established")
        elif act.get("dim") != req["action_dim"]:
            inadmissible("action_dim_mismatch")
    if req.get("min_steps") is not None:
        n_steps = prov.get("n_steps")
        if n_steps is None:
            n_steps = prov.get("n_steps_rlds")
        if n_steps is None:
            blocked("min_steps_not_established")
        elif n_steps < req["min_steps"]:
            inadmissible("below_min_steps")
    if req.get("units_required") \
            and not _established(act.get("units")):
        blocked("action_units_UNKNOWN_requirement_unverifiable")
    if req.get("frame_required") \
            and not _established(act.get("reference_frame")):
        blocked("action_reference_frame_UNKNOWN_requirement_unverifiable")
    if req.get("timestamps_required") \
            and not _established(tmp.get("rlds_timestamps"),
                                _ESTABLISHED_TIMESTAMPS):
        blocked("timestamps_absent_requirement_unverifiable")
    if req.get("camera_sync_required"):
        cam = tmp.get("camera_sync")
        if not _established(cam, _ESTABLISHED_CAMERA_SYNC) \
                or "NOT_ASSESSED" in str(cam).upper():
            blocked("camera_sync_NOT_ASSESSED_requirement_unverifiable")
    if req.get("embodiment_required") \
            and not _established(md.get("embodiment")):
        blocked("embodiment_UNKNOWN_requirement_unverifiable")
    if "camera" in req.get("modalities", []) \
            and not _established(tmp.get("images_in_bc_pipeline"),
                                 _ESTABLISHED_PIPELINE):
        blocked("camera_modality_excluded_unsynced")
    if "state_action" in req.get("modalities", []) \
            and not prov.get("verified_pair"):
        inadmissible("state_action_modality_requires_verified_pair")

    forbidden = r.get("forbidden_restrictions", [])
    restr_text = " ".join(out["restrictions"])
    hit = [f for f in forbidden if f.lower() in restr_text.lower()]
    if hit:
        inadmissible("forbidden_restriction_present:" + ",".join(hit))
        return out

    if elig == "CONDITIONAL":
        if out["admission"] in ("INADMISSIBLE",
                                "BLOCKED_NOT_ESTABLISHED"):
            return out
        ack = r.get("acknowledge_conditional", False)
        policy = r.get("conditional_policy",
                       "allow_with_acknowledgement")
        if policy == "reject" or not ack:
            inadmissible(
                "conditional_restrictions_not_acknowledged_by_R")
            return out
        out["conditional_acknowledged"] = True
        out["admission"] = "CONDITIONAL"
        return out

    if out["admission"] is None:
        out["admission"] = "ADMISSIBLE"
    return out


def validate_dataset(profile, rpath):
    """Apply requirements R to every episode of a loaded profile.

    Hard gates, in order:
      1. requirements document strictly schema-validated
         (RequirementsError on any deviation);
      2. profile schema + evidence/eligibility consistency enforced
         (ProfileValidationError / ProfileInconsistentError — no
         decisions are produced).
    """
    validate_profile(profile)
    r, r_sha = load_requirements(rpath)
    assess = assess_profile(profile)
    if not assess["assess_consistent"]:
        raise ProfileInconsistentError(
            assess["consistency_mismatches"],
            dataset_id=profile.get("dataset_id"))
    decisions = [validate_episode(e, r, r_sha)
                 for e in profile["episodes"]]
    from collections import Counter
    counts = Counter(d["admission"] for d in decisions)
    return {
        "requirements_path": str(rpath),
        "requirements_sha256": r_sha,
        "requirements_id": r.get("experiment_id"),
        "admission_version": ADMISSION_VERSION,
        "counts": dict(counts),
        "n_episodes": len(decisions),
        "decisions": decisions,
    }


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def build_manifest(profile, requirements_path):
    """Build a deterministic admission manifest for `profile` under
    the requirements document at `requirements_path`.

    Decisions are always generated by the trusted engine path
    (`validate_dataset`) — caller-supplied decision files are not
    accepted. Both the requirements-schema and profile-consistency
    gates apply."""
    validation = validate_dataset(profile, requirements_path)
    return _manifest_from_validation(validation, profile)


def _manifest_from_validation(validation, profile):
    """Deterministic manifest over the profile's episodes."""
    by_idx = {e["episode_index"]: e for e in profile["episodes"]}
    entries = []
    for d in sorted(validation["decisions"],
                    key=lambda x: x["episode_index"]):
        e = by_idx[d["episode_index"]]
        entries.append({
            "episode_index": d["episode_index"],
            "record_id": e["record_id"],
            "source_ref": e["source_ref"],
            "content_sha256": e.get("content_sha256"),
            "content_path": e.get("content_path"),
            "admission": d["admission"],
            "eligibility_verdict": d["stage1_verdict"],
            "reasons": d["reasons"],
            "restrictions": d["restrictions"],
            "conditional_acknowledged": d["conditional_acknowledged"],
            "selection_preference_key":
                e["selection_preference"].get("key"),
        })
    admitted = [e["episode_index"] for e in entries
                if e["admission"] in ("ADMISSIBLE", "CONDITIONAL")]
    manifest = {
        "manifest_version": "s2s.admission_manifest.v1",
        "admission_version": ADMISSION_VERSION,
        "profile": {
            "dataset_id": profile["dataset_id"],
            "profile_version": profile["profile_version"],
            "sha256": profile["_profile_sha256"],
        },
        "requirements": {
            "path": validation["requirements_path"],
            "sha256": validation["requirements_sha256"],
            "experiment_id": validation["requirements_id"],
        },
        "counts": validation["counts"],
        "n_episodes": len(entries),
        "n_admitted": len(admitted),
        "admitted_episode_indices": admitted,
        "episodes": entries,
        "notes": [
            "CONDITIONAL admissions carry restrictions that MUST be "
            "preserved by downstream consumers",
            "UNKNOWN evidence properties remain UNKNOWN; metrics must "
            "not assume verified units or frames",
            "collection outcome flags are not verified task outcomes",
        ],
    }
    manifest["manifest_sha256"] = sha256_obj(
        {k: v for k, v in manifest.items()
         if k != "manifest_sha256"})
    return manifest


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------
def _semantic_decision_mismatches(manifest, validation):
    """Compare manifest episode entries against freshly recomputed
    engine decisions. Returns a list of mismatch dicts."""
    mismatches = []
    man_by_idx = {e["episode_index"]: e for e in manifest["episodes"]}
    val_by_idx = {d["episode_index"]: d for d in validation["decisions"]}
    for idx, d in sorted(val_by_idx.items()):
        me = man_by_idx.get(idx)
        if me is None:
            mismatches.append({"episode_index": idx,
                               "issue": "decision_missing_from_manifest"})
            continue
        bad = [k for k, ok in {
            "record_id": me.get("record_id") == d["record_id"],
            "stage1_verdict": me.get("eligibility_verdict")
            == d["stage1_verdict"],
            "admission": me.get("admission") == d["admission"],
            "reasons": me.get("reasons") == d["reasons"],
            "restrictions": me.get("restrictions")
            == d["restrictions"],
            "conditional_acknowledged":
                me.get("conditional_acknowledged")
                == d["conditional_acknowledged"],
        }.items() if not ok]
        if bad:
            mismatches.append({"episode_index": idx,
                               "fields": bad})
    for idx in man_by_idx:
        if idx not in val_by_idx:
            mismatches.append({"episode_index": idx,
                               "issue": "manifest_episode_not_in_"
                                        "recomputed_decisions"})
    if manifest.get("counts") != validation["counts"]:
        mismatches.append({"issue": "counts_mismatch",
                           "manifest": manifest.get("counts"),
                           "recomputed": validation["counts"]})
    expected_admitted = sorted(
        idx for idx, d in val_by_idx.items()
        if d["admission"] in ("ADMISSIBLE", "CONDITIONAL"))
    if sorted(manifest.get("admitted_episode_indices", [])) \
            != expected_admitted:
        mismatches.append({"issue": "admitted_episode_indices_mismatch"})
    return mismatches


def verify_manifest(manifest_path, profile=None, requirements_path=None):
    """Independent verification of an admission manifest.

    Two independent result classes are reported separately:

    - ``integrity``: manifest self-hash, profile hash, per-episode
      identity vs the profile, content re-hash, conditional
      restriction/acknowledgement preservation, count consistency.
    - ``semantic``: every recorded admission decision is recomputed
      by the trusted engine path from the supplied profile and the
      exact requirements document (identified by SHA-256 +
      experiment_id). Requires both ``profile`` and a readable
      ``requirements_path`` (defaults to the path recorded in the
      manifest when it still exists).

    ``all_passed`` is true ONLY when integrity passes AND semantic
    decision correctness was actually verified. Hashes are not
    signatures; verification does not authenticate who created a
    profile and cannot prove an adapter faithfully represented raw
    source data.
    """
    m = json.loads(Path(manifest_path).read_text())
    report = {"manifest_path": str(manifest_path), "checks": {}}

    profile_valid = True
    if profile is not None:
        try:
            validate_profile(profile)
        except ProfileValidationError as exc:
            profile_valid = False
            report["checks"]["profile_schema_valid"] = False
            report["profile_validation_error"] = exc.to_dict()
        else:
            report["checks"]["profile_schema_valid"] = True

    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    report["checks"]["manifest_sha256_valid"] = (
        sha256_obj(body) == m.get("manifest_sha256"))

    if profile is not None and profile_valid:
        report["checks"]["profile_sha256_valid"] = (
            profile["_profile_sha256"] == m["profile"]["sha256"])
        by_idx = {e["episode_index"]: e for e in profile["episodes"]}
        id_ok, id_bad = 0, []
        for e in m["episodes"]:
            src = by_idx.get(e["episode_index"])
            ok = (src is not None
                  and e["record_id"] == src["record_id"]
                  and e["source_ref"] == src["source_ref"]
                  and e.get("content_sha256")
                  == src.get("content_sha256"))
            if ok:
                id_ok += 1
            else:
                id_bad.append(e["episode_index"])
        report["checks"]["episode_identities_verified"] = id_ok
        report["checks"]["episode_identities_failed"] = id_bad

        # content re-hash: episodes may declare content_path relative
        # to the profile directory. Every declared path must resolve
        # inside the (resolved) profile directory — absolute paths,
        # .. escapes, escaping symlinks, empty paths, missing files
        # and non-regular files all fail.
        pdir = Path(profile["_profile_path"]).parent
        ok_n, bad = 0, []
        for e in m["episodes"]:
            cp = e.get("content_path")
            if cp is None:
                continue
            try:
                fp = _resolve_content_path(pdir, cp)
            except ValueError as exc:
                bad.append({"episode_index": e["episode_index"],
                            "reason": str(exc)})
                continue
            if not fp.exists():
                bad.append({"episode_index": e["episode_index"],
                            "reason": "content_missing"})
                continue
            if not fp.is_file():
                bad.append({"episode_index": e["episode_index"],
                            "reason": "content_not_regular_file"})
                continue
            if sha256_file(fp) == e.get("content_sha256"):
                ok_n += 1
            else:
                bad.append({"episode_index": e["episode_index"],
                            "reason": "content_hash_mismatch"})
        report["checks"]["content_files_rehashed_ok"] = ok_n
        report["checks"]["content_files_rehashed_failed"] = bad

    cond = [e for e in m["episodes"]
            if e["admission"] == "CONDITIONAL"]
    report["checks"]["conditional_admissions"] = [
        e["episode_index"] for e in cond]
    report["checks"]["conditional_all_have_restrictions"] = all(
        e["restrictions"] for e in cond)
    report["checks"]["conditional_all_acknowledged"] = all(
        e["conditional_acknowledged"] for e in cond)

    from collections import Counter
    c = Counter(e["admission"] for e in m["episodes"])
    report["checks"]["admission_counts"] = dict(c)
    report["checks"]["admitted_list_consistent"] = (
        sorted(e["episode_index"] for e in m["episodes"]
               if e["admission"] in ("ADMISSIBLE", "CONDITIONAL"))
        == sorted(m["admitted_episode_indices"]))

    integrity_ok = all(
        v for k, v in report["checks"].items()
        if isinstance(v, bool)) and not any(
        report["checks"].get(k) for k in
        ("episode_identities_failed", "content_files_rehashed_failed"))
    report["integrity_passed"] = integrity_ok

    # -- semantic verification: recompute decisions via the engine ----
    semantic = {"performed": False, "decisions_match": False,
                "mismatches": []}
    if profile is None:
        semantic["reason"] = "profile_not_supplied"
    elif not profile_valid:
        semantic["reason"] = "profile_schema_invalid"
    else:
        req_path = requirements_path or \
            m.get("requirements", {}).get("path")
        if not req_path or not Path(req_path).exists():
            semantic["reason"] = "requirements_not_available"
        else:
            semantic["requirements_path"] = str(req_path)
            try:
                validation = validate_dataset(profile, req_path)
            except (RequirementsError, ProfileValidationError,
                    ProfileInconsistentError,
                    ValueError, OSError) as exc:
                semantic["error"] = str(exc)
                if isinstance(exc, ProfileInconsistentError):
                    semantic["consistency_mismatches"] = \
                        exc.mismatches
            else:
                semantic["performed"] = True
                semantic["requirements_sha256"] = \
                    validation["requirements_sha256"]
                semantic["requirements_identity_match"] = (
                    validation["requirements_sha256"]
                    == m.get("requirements", {}).get("sha256")
                    and validation["requirements_id"]
                    == m.get("requirements", {}).get("experiment_id"))
                semantic["mismatches"] = \
                    _semantic_decision_mismatches(m, validation)
                if not semantic["requirements_identity_match"]:
                    semantic["mismatches"].append(
                        {"issue": "requirements_identity_mismatch"})
                semantic["decisions_match"] = not \
                    semantic["mismatches"]
    report["semantic"] = semantic
    report["decisions_verified"] = bool(
        semantic["performed"] and semantic["decisions_match"])

    report["all_passed"] = bool(
        integrity_ok and report["decisions_verified"])
    return report
