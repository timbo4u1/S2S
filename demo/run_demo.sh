#!/usr/bin/env bash
# S2S admission synthetic demo — reproducible transcript generator.
# Usage: bash demo/run_demo.sh [outdir]   (from repo root;
# Python 3.9+, stdlib only — the package is stdlib-only)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/admission-dist${PYTHONPATH:+:$PYTHONPATH}"
OUT=${1:-/tmp/s2s_demo_out}
mkdir -p "$OUT"

python -m s2s_admission inspect  --profile synthetic -o "$OUT/inspect.json"
python -m s2s_admission assess   --profile synthetic -o "$OUT/assess.json"
for r in r1 r2 r3; do
  case "$r" in
    r1) f=r1_unit_agnostic ;;
    r2) f=r2_synchronized_camera ;;
    r3) f=r3_no_stale ;;
  esac
  python -m s2s_admission validate "$r" --profile synthetic \
      -o "$OUT/validation_${f}.json"
done
python -m s2s_admission manifest r1 --profile synthetic \
    -o "$OUT/manifest_r1.json"
python -m s2s_admission manifest r1 --profile synthetic \
    -o "$OUT/manifest_r1_b.json"
cmp "$OUT/manifest_r1.json" "$OUT/manifest_r1_b.json"
python -m s2s_admission verify "$OUT/manifest_r1.json" \
    --profile synthetic --requirements r1 -o "$OUT/verify_r1.json"
echo "Demo outputs written to $OUT"
