#!/usr/bin/env bash
# Run genetIC's baryon-CDM relative-mode tests (isocurvature / streaming_velocity).
#
# Usage:   ./run_relative_mode_tests.sh            # all tests
#          ./run_relative_mode_tests.sh rm01 rm03  # a subset
#          IC=/path/to/genetIC ./run_relative_mode_tests.sh
#
# Needs python with numpy, scipy, h5py and matplotlib, e.g.
#          source /cosma/apps/durham/dc-jess1/venvs/main/bin/activate
#
# For each rm* directory, every *.txt parameter file is run with genetIC (log -> <name>.log, exit status ->
# <name>.status), then check_relative_modes.py prints PASS/FAIL lines and writes <dir>/diagnostic.png.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IC="${IC:-${HERE}/../../genetIC}"
IC="$(cd "$(dirname "${IC}")" && pwd)/$(basename "${IC}")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"

if [ ! -x "${IC}" ]; then
  echo "genetIC binary not found at ${IC} (build it with ../../build_cosma.sh, or set IC=...)" >&2
  exit 2
fi

selected=("$@")
[ ${#selected[@]} -eq 0 ] && selected=(rm01 rm02 rm03 rm04 rm05 rm06 rm07 rm08 rm09 rm10 rm11 rm12 rm13 rm14 rm15 rm16 rm17 rm18)

for tag in "${selected[@]}"; do
  for dir in "${HERE}"/${tag}_*/; do
    [ -d "${dir}" ] || { echo "no test directory for ${tag}" >&2; exit 2; }
    for param in "${dir}"*.txt; do
      name="$(basename "${param}" .txt)"
      [ "${name}" = "photogenic" ] && continue
      [[ "${name}" == *.grafic_temperature ]] && continue
      # optional directives in a parameter file: "# run-args: <extra genetIC arguments>", "# omp-threads: <n>"
      run_args="$(sed -n 's/^# run-args: *//p' "${param}")"
      threads="$(sed -n 's/^# omp-threads: *//p' "${param}")"
      printf 'running %-28s %s\n' "$(basename "${dir}")" "${name}"
      # genetIC resolves paths in the parameter file relative to the working directory
      ( cd "${dir}" && OMP_NUM_THREADS="${threads:-${OMP_NUM_THREADS}}" "${IC}" "$(basename "${param}")" ${run_args} \
          > "${name}.log" 2>&1; echo $? > "${name}.status" )
      status="$(cat "${dir}${name}.status")"
      if [ "${status}" != "0" ] && [ "${tag}" != "rm05" ] && [[ "${name}" != error_* ]]; then
        echo "  genetIC exited with status ${status}; last lines of ${dir}${name}.log:" >&2
        tail -5 "${dir}${name}.log" >&2
      fi
    done
  done
done

echo
python "${HERE}/check_relative_modes.py" "${selected[@]}"
