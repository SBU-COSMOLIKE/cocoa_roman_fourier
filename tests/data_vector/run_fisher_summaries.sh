#!/bin/bash
# Run-local LCDM Fisher references for shear and the full Fourier vector.

source "${CORE_DIR:?}/shared_test_units/archive_incomplete_step.sh" || return 1
source "${CORE_DIR:?}/shared_test_units/fisher_resume.sh" || return 1

if [ "${WITH_FISHER:?}" = 1 ]; then
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  for LABEL in shear shear_tatt 3x2pt 3x2pt_tatt; do
    CONFIG="${RUN_ABS:?}/survey_fisher/${LABEL}_benchmark.yaml"
    OUTPUT="${RUN_ABS:?}/survey_fisher/${LABEL}/fom_summary"
    # ${LABEL%_tatt} is LABEL without a trailing _tatt (% removes the
    # pattern from the end of the value): the probe of the label.
    #   shear -> shear, shear_tatt -> shear, 3x2pt -> 3x2pt,
    #   3x2pt_tatt -> 3x2pt
    PROBE="${LABEL%_tatt}"
    run_step "fisher_prepare_${LABEL}" 1 \
      "${CORE_DIR:?}/shared_test_units/survey_reporting.py" fisher \
      --project "${PROJECT_DIR:?}" \
      --case "${LABEL}" \
      --output "${CONFIG}" \
      || { error "STEP FAILED: fisher_prepare_${LABEL}"; return 1; }
    run_fisher_step "fisher_summary_lcdm_${LABEL}" "${OUTPUT}" contours "${RANKS:?}" \
      "${TESTS_DIR:?}/check_fom_convergence.py" \
      --mpi \
      --configuration "${CONFIG}" \
      --output "${OUTPUT}" \
      --probe "${PROBE}" \
      --save-fisher-contours \
      || return 1
  done
fi
unset -v LABEL CONFIG OUTPUT PROBE
unset -v RUN_ABS
