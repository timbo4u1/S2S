#!/usr/bin/env python3
"""
s2s-admission — evidence-gated dataset admission CLI (public MVP).

Commands:
  inspect   — dataset/profile identity, contracts, limitations
  assess    — per-episode evidence consistency + eligibility counts
  validate  — apply experiment requirements R (fail-closed admission)
  manifest  — deterministic admission manifest
  verify    — independent manifest + profile + content verification

All commands are read-only. JSON output is canonical; human summaries
go to stderr.

Usage:
  python -m s2s_admission inspect --profile synthetic   # bundled demo
  python -m s2s_admission inspect --profile /path/to/profile.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

from . import core
from . import signal_diagnostics


def _resolve_profile(spec):
    """'synthetic' resolves to the bundled demo profile shipped inside
    the package (works from wheel/sdist installs with no repo)."""
    if spec == "synthetic":
        try:
            from importlib import resources
            ref = resources.files(
                "s2s_admission.profiles.synthetic_profile") \
                / "profile.json"
            return str(ref)
        except Exception:
            # fallback for very old importlib.resources
            here = Path(__file__).resolve().parent / "profiles" \
                / "synthetic_profile" / "profile.json"
            return str(here)
    return spec


def _emit(obj, out_path=None, human=None):
    text = json.dumps(obj, indent=1, sort_keys=True)
    if out_path:
        Path(out_path).write_text(text + "\n")
        print(f"wrote {out_path}", file=sys.stderr)
    else:
        print(text)
    if human:
        print(human, file=sys.stderr)


_REQ_ALIASES = {
    "r1": "r1_unit_agnostic.json",
    "r2": "r2_synchronized_camera.json",
    "r3": "r3_no_stale.json",
}


def _resolve_requirements(spec, profile_path):
    """Allow 'r1'/'r2'/'r3' aliases resolved against the profile's own
    requirements/ directory (works for bundled + custom profiles)."""
    if spec in _REQ_ALIASES:
        return str(Path(profile_path).parent / "requirements"
                   / _REQ_ALIASES[spec])
    return spec


def _load(args):
    return core.load_profile(_resolve_profile(args.profile))


def cmd_inspect(args):
    t0 = time.time()
    profile = _load(args)
    ds = core.inspect_profile(profile)
    human = (f"dataset: {ds['dataset_id']}\n"
             f"episodes: {ds['n_episodes']}\n"
             f"eligibility: {ds['eligibility_counts']}\n"
             f"({time.time()-t0:.2f}s)")
    _emit(ds, args.output, human)


def cmd_assess(args):
    t0 = time.time()
    profile = _load(args)
    res = core.assess_profile(profile)
    human = (f"profile: {res['dataset_id']}\n"
             f"verdicts: {res['verdict_counts']}\n"
             f"consistency: "
             f"{'OK' if res['assess_consistent'] else 'MISMATCH'}\n"
             f"({time.time()-t0:.2f}s)")
    _emit(res, args.output, human)


def _load_or_assess(args):
    # assess output is derived; validation works directly on the
    # profile for determinism. --assess-file accepted for CLI
    # compatibility but not required.
    return _load(args)


def cmd_validate(args):
    t0 = time.time()
    profile = _load_or_assess(args)
    req = _resolve_requirements(args.requirements,
                                profile["_profile_path"])
    val = core.validate_dataset(profile, req)
    human = (f"requirements: {val['requirements_id']} "
             f"({val['requirements_sha256'][:12]}…)\n"
             f"admission counts: {val['counts']}\n"
             f"({time.time()-t0:.2f}s)")
    _emit(val, args.output, human)


def cmd_manifest(args):
    t0 = time.time()
    profile = _load(args)
    req = _resolve_requirements(args.requirements,
                                profile["_profile_path"])
    # decisions are always engine-generated; caller-supplied
    # validation files are not accepted (0.1.1)
    man = core.build_manifest(profile, req)
    human = (f"manifest: {man['manifest_sha256'][:16]}…\n"
             f"episodes: {man['n_episodes']}  "
             f"admitted: {man['n_admitted']}  "
             f"counts: {man['counts']}\n"
             f"({time.time()-t0:.2f}s)")
    _emit(man, args.output, human)


def cmd_verify(args):
    t0 = time.time()
    profile = _load(args) if args.profile else None
    req = None
    if args.requirements:
        req = (_resolve_requirements(args.requirements,
                                     profile["_profile_path"])
               if profile is not None else args.requirements)
    rep = core.verify_manifest(args.manifest, profile,
                               requirements_path=req)
    ok = rep["all_passed"]
    human = (f"integrity: {'PASSED' if rep['integrity_passed'] else 'FAILED'}  "
             f"decisions_verified: {rep['decisions_verified']}\n"
             f"verification: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'}\n"
             f"({time.time()-t0:.2f}s)")
    _emit(rep, args.output, human)
    if not ok:
        sys.exit(1)


def cmd_diagnose(args):
    """Optional signal-informativeness diagnostics (s2s.signal_diagnostics.v1).

    Read-only scan of numeric channels in a LeRobot v3 dataset root.
    Produces classifications of signal *shape* only — never admission
    verdicts and never modifies existing admission outcomes.
    """
    try:
        cfg = None
        if args.config:
            cfg = json.loads(Path(args.config).read_text())
        features = args.features.split(",") if args.features else None
        t0 = time.time()
        rep = signal_diagnostics.diagnose_lerobot_v3(
            args.dataset_root, config=cfg, features=features,
            batch_size=args.batch_size, max_rows=args.max_rows)
    except signal_diagnostics.DiagnosticConfigError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True))
        sys.exit(2)
    except signal_diagnostics.DiagnosticParameterError as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True))
        sys.exit(2)
    except signal_diagnostics.OptionalDependencyRequired as exc:
        print(json.dumps(exc.to_dict(), sort_keys=True))
        sys.exit(2)
    rep["runtime_s"] = round(time.time() - t0, 2)
    n_const = sum(1 for c in rep["channels"]
                  if c["classification"] == "CONSTANT")
    _emit(rep, args.output,
          human=(f"diagnostics {signal_diagnostics.DIAGNOSTIC_VERSION} "
                 f"coverage={rep['coverage']} rows={rep['rows_scanned']} "
                 f"channels={len(rep['channels'])} constant={n_const} "
                 f"({rep['runtime_s']}s)"))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="s2s-admission",
        description="S2S evidence-gated dataset admission (read-only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect",
                       help="dataset/profile identity + limitations")
    p.add_argument("--profile", required=True)
    p.add_argument("--output", "-o")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("assess",
                       help="per-episode evidence + eligibility")
    p.add_argument("--profile", required=True)
    p.add_argument("--output", "-o")
    p.set_defaults(fn=cmd_assess)

    p = sub.add_parser("validate", help="apply requirements R")
    p.add_argument("requirements", help="path to requirements JSON")
    p.add_argument("--profile", required=True)
    p.add_argument("--output", "-o")
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("manifest", help="build admission manifest")
    p.add_argument("requirements",
                   help="path to requirements JSON (or r1/r2/r3 alias)")
    p.add_argument("--profile", required=True)
    p.add_argument("--output", "-o")
    p.set_defaults(fn=cmd_manifest)

    p = sub.add_parser("verify", help="verify manifest + sources")
    p.add_argument("manifest")
    p.add_argument("--profile")
    p.add_argument("--requirements",
                   help="requirements JSON used for the manifest "
                        "(or r1/r2/r3 alias); defaults to the path "
                        "recorded in the manifest")
    p.add_argument("--output", "-o")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser(
        "diagnose",
        help="optional signal-shape diagnostics (NOT admission verdicts)")
    p.add_argument("--dataset-root", required=True,
                   help="local LeRobot v3 dataset directory")
    p.add_argument("--config",
                   help="diagnostics config JSON "
                        "(s2s.signal_diagnostics_config.v1)")
    p.add_argument("--features",
                   help="comma-separated feature names to scan "
                        "(default: all non-video numeric features)")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--max-rows", type=int, default=None,
                   help="cap rows scanned (coverage becomes SAMPLED)")
    p.add_argument("--output", "-o")
    p.set_defaults(fn=cmd_diagnose)

    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except core.ProfileValidationError as exc:
        print(json.dumps(exc.to_dict(), indent=1, sort_keys=True),
              file=sys.stderr)
        sys.exit(2)
    except core.ProfileInconsistentError as exc:
        print(json.dumps(exc.to_dict(), indent=1, sort_keys=True),
              file=sys.stderr)
        sys.exit(2)
    except core.RequirementsError as exc:
        print(json.dumps(exc.to_dict(), indent=1, sort_keys=True),
              file=sys.stderr)
        sys.exit(2)
    except (ValueError, OSError) as exc:
        # invalid profile JSON / unreadable files — user-input errors,
        # reported cleanly without a traceback
        print(json.dumps({"error": "invalid_input",
                          "message": str(exc)}, indent=1,
                         sort_keys=True), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
