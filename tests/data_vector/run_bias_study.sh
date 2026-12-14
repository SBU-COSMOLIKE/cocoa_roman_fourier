#!/bin/bash
# Sourced in stage 2 after survey_draws has saved the joint point banks.
# Each label uses its own mask, prior, Fourier vector and full covariance.

if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

for LABEL in 2x2pt 3x2pt 2x2pt_tatt 3x2pt_tatt w0wa_3x2pt; do
  run_step "bias_check_${LABEL}" 1 \
    "${CORE_DIR:?}/shared_test_units/survey_bias.py" \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --check \
    || { error "STEP FAILED: bias_check_${LABEL}"; return 1; }
  run_step "bias_compare_${LABEL}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_bias.py" \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --mpi \
    || warning "TEST FAILED: bias_compare_${LABEL}"
done
unset -v LABEL
