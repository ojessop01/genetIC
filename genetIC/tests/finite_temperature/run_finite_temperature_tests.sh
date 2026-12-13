#!/usr/bin/env bash
# Run genetIC's first-order finite-temperature tests (finite_temperature command).
#
# Usage:   ./run_finite_temperature_tests.sh
#          IC=/path/to/genetIC IC_ORIG=/path/to/pre-port/genetIC ./run_finite_temperature_tests.sh
#
# IC_ORIG (optional) is a genetIC binary from before the port; ft01's cold and off runs are repeated with it in
# regress_orig/ to check they are byte-identical. Needs python with numpy and h5py, e.g.
#          source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IC="${IC:-${HERE}/../../genetIC}"
IC_ORIG="${IC_ORIG:-/cosma/apps/durham/dc-jess1/genetIC-lpt-relative-modes/genetIC/genetIC}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"

run_dir() {  # run every parameter file in a directory with a given binary
  local bin="$1" dir="$2"
  for param in "${dir}"/*.txt; do
    local name
    name="$(basename "${param}" .txt)"
    [ "${name}" = "photogenic" ] && continue   # written by the tipsy output, not a parameter file
    [[ "${name}" == *.grafic_temperature ]] && continue   # written by grafic finite-temperature output
    printf 'running %-14s %s\n' "$(basename "${dir}")" "${name}"
    # genetIC resolves paths in the parameter file relative to the working directory
    ( cd "${dir}" && "${bin}" "$(basename "${param}")" > "${name}.log" 2>&1; echo $? > "${name}.status" )
  done
}

# input for another cosmology (Omega_b changed in the header), for ft04's error_cosmology
sed 's/^# Omega_b = 0.04897$/# Omega_b = 0.049/' "${HERE}/ft_camb_z99.txt" > "${HERE}/ft_camb_z99_otherOb.txt"
# version-1 input (without vbc_rms), for ft04's error_stream_v1_input
python -c '
import sys
lines = open(sys.argv[1]).read().splitlines()
lines[0] = "# genetIC finite-temperature CAMB input, version 1"
iv = next(i for i, l in enumerate(lines) if l.startswith("vbc_rms "))
im = next(i for i, l in enumerate(lines) if l.startswith("modes "))
open(sys.argv[2], "w").write("\n".join(lines[:iv] + lines[im:]) + "\n")
' "${HERE}/ft_camb_z99.txt" "${HERE}/ft_camb_z99_v1.txt"

for d in ft01_single ft02_zoom ft03_lpt ft04_errors ft05_bigbox ft06_streaming ft07_grafic_temp ft08_streaming_accept; do
  run_dir "${IC}" "${HERE}/${d}"
done

if [ -x "${IC_ORIG}" ]; then
  rm -rf "${HERE}/regress_orig"
  mkdir -p "${HERE}/regress_orig"
  # only runs without the new commands: those must be unchanged (the cold runs use camb_relative, whose relative modes
  # are put on genetIC's delta_m normalisation and so differ from a binary without that)
  # ft01's off run loads camb_relative with every mode off; the reference binary may not know the command, and with
  # every mode off the output must be the same without it
  grep -v -E '^[[:space:]]*camb_relative' "${HERE}/ft01_single/off.txt" > "${HERE}/regress_orig/off.txt"
  cp "${HERE}/ft07_grafic_temp/off_grafic.txt" "${HERE}/regress_orig/"
  run_dir "${IC_ORIG}" "${HERE}/regress_orig"
else
  echo "pre-port binary ${IC_ORIG} not found: regression checks will fail" >&2
fi

echo
python "${HERE}/check_finite_temperature.py"
