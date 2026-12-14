#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GENETIC_DIR="$(cd "${HERE}/../.." && pwd)"
SCRATCH_ROOT="${AGY_LPT_SCRATCH:-/cosma/apps/durham/dc-jess1/.tmp/agy_lpt}"
BASELINE_BIN="${BASELINE_BIN:-/cosma/apps/durham/dc-jess1/.tmp/genetIC_lpt_baseline}"

if [ -f /cosma/apps/durham/dc-jess1/venvs/main/bin/activate ]; then
  # shellcheck disable=SC1091
  source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
mkdir -p "${SCRATCH_ROOT}"

if [ ! -x "${GENETIC_DIR}/genetIC" ]; then
  echo "Building genetIC via build_cosma.sh..."
  "${GENETIC_DIR}/build_cosma.sh"
fi

python3 "${HERE}/check_lpt.py" \
  --genetic "${GENETIC_DIR}/genetIC" \
  --baseline "${BASELINE_BIN}" \
  --camb "${HERE}/../camb_transfer_kmax40_z0.dat" \
  --scratch-dir "${SCRATCH_ROOT}/suite_work" \
  --summary-json "${SCRATCH_ROOT}/lpt_test_summary.json" \
  "$@"
