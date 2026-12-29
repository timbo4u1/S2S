#!/usr/bin/env bash
# Reproduction driver for PushT experiments 8.2.7.4 and 8.2.7.5.
# See REPRODUCIBILITY.md for the required directory layout.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"

echo "=== stage 1: verify inputs ==="
$PY scripts/verify_inputs.py --dataset "${PUSHT_DATA:-data/pusht_v3}" \
    ${WHEEL:+--wheel "$WHEEL"} ${EXPECT_INSTALLED:+--expect-installed}

echo
echo "=== stage 2a: 8.2.7.4 detection+selection (no training) ==="
# requires repro_8_2_7_4/ layout; see REPRODUCIBILITY.md
if [ -d "${REPRO_74:-repro_8_2_7_4}" ]; then
  (cd "${REPRO_74:-repro_8_2_7_4}" && $PY src/s2s_vs_random.py verify \
     && $PY src/s2s_vs_random.py prepare && $PY src/s2s_vs_random.py report)
else
  echo "repro_8_2_7_4/ not present - skipped (see REPRODUCIBILITY.md)"
fi

echo
echo "=== stage 2b: 8.2.7.5 detection-only (Phase A) ==="
if [ -d "${REPRO_75:-repro_8_2_7_5}" ]; then
  (cd "${REPRO_75:-repro_8_2_7_5}" && \
     $PY src/phase_a.py baseline && $PY src/phase_a.py corrupt \
     && $PY src/phase_a.py detect)
else
  echo "repro_8_2_7_5/ not present - skipped (see REPRODUCIBILITY.md)"
fi

echo
echo "=== stage 3: reduced smoke test (both harnesses) ==="
for h in "${REPRO_74:-repro_8_2_7_4}" "${REPRO_75:-repro_8_2_7_5}"; do
  [ -d "$h" ] && $PY scripts/smoke_test.py --harness "$h" \
      --steps "${SMOKE_STEPS:-200}" --eval-seeds "${SMOKE_SEEDS:-200000,200001}"
done

echo
echo "=== stage 4: full training (manual; long-running) ==="
echo "  cd repro_8_2_7_4 && python src/s2s_vs_random.py train"
echo "  cd repro_8_2_7_5 && python src/phase_a.py detect && python src/phase_b.py train"
echo
echo "=== stage 5: compare to historical results ==="
echo "  python scripts/summarize_results.py --exp74 <results.json> --exp75 <results.json>"
