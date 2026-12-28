#!/usr/bin/env python3
"""
`s2s-admission-lerobot` — convert a local LeRobot Dataset v3.0
directory into an `s2s.profile.v1` profile for the S2S admission
engine.

This command only *generates evidence*. Admission decisions are made
by the existing `s2s-admission` CLI:

    s2s-admission-lerobot inspect /path/to/lerobot_dataset \
        --output-dir /tmp/my_profile
    s2s-admission assess   --profile /tmp/my_profile/profile.json
    s2s-admission validate requirements.json \
        --profile /tmp/my_profile/profile.json
    s2s-admission manifest r1 --profile /tmp/my_profile/profile.json
    s2s-admission verify manifest.json \
        --profile /tmp/my_profile/profile.json

Exit codes: 0 success, 2 adapter/dataset error (structured JSON on
stderr or via --output).
"""
import argparse
import json
import sys
from pathlib import Path

from . import lerobot_v3
from . import training_selection


def _emit(obj, out_path=None):
    text = json.dumps(obj, indent=1, sort_keys=False)
    if out_path:
        Path(out_path).write_text(text + "\n")
    else:
        print(text)


def _err_payload(payload, out_path=None):
    if out_path:
        Path(out_path).write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload, indent=1), file=sys.stderr)
    return 2


def _err(exc, out_path=None):
    payload = exc.to_dict() if isinstance(exc, lerobot_v3.LeRobotAdapterError) \
        else {"error": "adapter_error", "message": str(exc)}
    return _err_payload(payload, out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="s2s-admission-lerobot",
        description="LeRobot Dataset v3.0 -> s2s.profile.v1 adapter "
                    "(local directories only)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "inspect",
        help="scan a local LeRobot v3 dataset and emit an "
             "s2s.profile.v1 profile + adapter report")
    p.add_argument("dataset_root",
                   help="path to a local LeRobot v3 dataset "
                        "(contains meta/info.json)")
    p.add_argument("--output-dir", "-o",
                   help="directory for profile.json + content/ "
                        "(default: <dataset_root>/s2s_admission_profile)")
    p.add_argument("--report", "-r",
                   help="write the machine-readable adapter report "
                        "to this path (default: <output-dir>/"
                        "adapter_report.json)")
    p.add_argument("--episodes", "-e",
                   help="comma-separated episode indices to include "
                        "(default: all episodes in metadata)")
    p.add_argument("--dataset-id",
                   help="override dataset_id (default: "
                        "lerobot-v3:<directory name>)")
    p.add_argument("--episode-identity-anchor",
                   help="optional s2s.episode_identity_anchor.v1 "
                        "sidecar JSON mapping global row index -> "
                        "source episode identity for independent "
                        "episode-identity verification "
                        "(VERIFIED/MISMATCH/NOT_VERIFIABLE; "
                        "report-only, never changes verdicts). "
                        "Bind it to this dataset with "
                        "`s2s-admission-lerobot fingerprint "
                        "<dataset_root>`")
    p.add_argument("--no-content",
                   action="store_true",
                   help="skip writing per-episode content extracts "
                        "(episodes will have no content_path)")
    sp = sub.add_parser(
        "fingerprint",
        help="print the dataset_fingerprint an "
             "s2s.episode_identity_anchor.v1 sidecar must bind to")
    sp.add_argument("dataset_root",
                    help="path to a local LeRobot v3 dataset "
                         "(contains meta/info.json)")
    sp.add_argument("--output", "-o",
                    help="write fingerprint JSON here (default: "
                         "stdout)")
    sp = sub.add_parser(
        "select",
        help="build a verified training episode selection from a "
             "verified s2s admission manifest")
    sp.add_argument("--manifest", required=True,
                    help="path to s2s.admission_manifest.v1 JSON")
    sp.add_argument("--profile",
                    help="profile.json used to create the manifest "
                         "(enables full verification; otherwise the "
                         "manifest-recorded requirements path is used "
                         "and profile checks are limited)")
    sp.add_argument("--requirements",
                    help="requirements JSON; defaults to the path "
                         "recorded in the manifest")
    sp.add_argument("--dataset-root",
                    help="local LeRobot v3 dataset root; when given, "
                         "selected episode indices are checked "
                         "against the dataset's episode metadata")
    sp.add_argument("--include-conditional",
                    action="store_true",
                    help="opt in to CONDITIONAL episodes (their "
                         "restrictions are recorded in the output)")
    sp.add_argument("--output", "-o",
                    help="write selection JSON here (default: stdout)")

    args = ap.parse_args(argv)

    try:
        if args.cmd == "inspect":
            out_dir = Path(args.output_dir) if args.output_dir \
                else Path(args.dataset_root) / "s2s_admission_profile"
            episodes = None
            if args.episodes:
                try:
                    episodes = [int(x) for x in
                                args.episodes.split(",") if x.strip()]
                except ValueError:
                    return _err(lerobot_v3.LeRobotAdapterError(
                        "invalid_episodes_arg",
                        "--episodes must be comma-separated integers"))
            profile, report = lerobot_v3.build_profile(
                args.dataset_root,
                out_dir=None if args.no_content else out_dir,
                episodes=episodes,
                dataset_id=args.dataset_id,
                episode_identity_anchor=args.episode_identity_anchor)
            if args.no_content:
                for e in profile["episodes"]:
                    e.pop("content_path", None)
                    e.pop("content_sha256", None)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "profile.json").write_text(
                json.dumps(profile, indent=1) + "\n")
            report_path = Path(args.report) if args.report \
                else out_dir / "adapter_report.json"
            report["profile_path"] = str(out_dir / "profile.json")
            _emit(report, str(report_path))
            counts = {}
            for e in profile["episodes"]:
                v = e["eligibility"]["verdict"]
                counts[v] = counts.get(v, 0) + 1
            print(f"profile: {out_dir / 'profile.json'}",
                  file=sys.stderr)
            print(f"episodes: {len(profile['episodes'])} "
                  f"verdicts={counts} "
                  f"identity={report['episode_identity']['status']} "
                  f"structural={report['structural_consistency']['status']}",
                  file=sys.stderr)
            print(f"report:  {report_path}", file=sys.stderr)
            return 0

        if args.cmd == "fingerprint":
            fp = lerobot_v3.compute_dataset_fingerprint(args.dataset_root)
            payload = {
                "dataset_fingerprint": fp,
                "anchor_version":
                    lerobot_v3.EPISODE_IDENTITY_ANCHOR_VERSION,
                "usage": "set dataset_binding.dataset_fingerprint to "
                         "this value in an "
                         "s2s.episode_identity_anchor.v1 sidecar",
            }
            _emit(payload, args.output)
            return 0

        if args.cmd == "select":
            selection, _report = training_selection.select_episodes(
                args.manifest,
                profile_path=args.profile,
                requirements_path=args.requirements,
                include_conditional=args.include_conditional,
                dataset_root=args.dataset_root)
            if args.output:
                training_selection.write_selection(selection,
                                                   args.output)
                print(f"selection: {args.output} "
                      f"({selection['counts']['selected']} episodes)",
                      file=sys.stderr)
            else:
                _emit(selection)
            return 0
    except training_selection.SelectionError as exc:
        return _err_payload(exc.to_dict(), args.output
                            if args.cmd == "select" else None)
    except lerobot_v3.LeRobotAdapterError as exc:
        return _err(exc)
    except Exception as exc:  # unexpected — still structured, no traceback
        return _err(exc)
    return 2


if __name__ == "__main__":
    sys.exit(main())
