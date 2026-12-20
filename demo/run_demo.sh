#!/usr/bin/env bash
# S2S admission synthetic demo — reproducible transcript generator.
# Usage: bash demo/run_demo.sh   (from repo root; Python 3.9+, stdlib only)
set -euo pipefail
P=profiles/synthetic_profile/profile.json
R=profiles/synthetic_profile/requirements
OUT=${1:-/tmp/s2s_demo_out}
mkdir -p "$OUT"

python -m s2s_admission inspect  --profile "$P" -o "$OUT/inspect.json"
python -m s2s_admission assess   --profile "$P" -o "$OUT/assess.json"
for r in r1_unit_agnostic r2_synchronized_camera r3_no_stale; do
  python -m s2s_admission validate "$R/$r.json" --profile "$P" \
      -o "$OUT/validation_$r.json"
done
python -m s2s_admission manifest "$R/r1_unit_agnostic.json" \
    --profile "$P" -o "$OUT/manifest_r1.json"
python -m s2s_admission verify "$OUT/manifest_r1.json" \
    --profile "$P" -o "$OUT/verify_r1.json"
echo "Demo outputs written to $OUT"
