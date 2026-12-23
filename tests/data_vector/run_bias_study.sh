#!/bin/bash
# Sourced in stage 2 after survey_draws has saved the joint point banks.
# Each label uses its own mask, prior, Fourier vector and full covariance.

if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

# Three steps per label (survey_reporting.py bias): bias_check_LABEL checks the
# inputs, bias_fisher_LABEL builds the joint Fisher and the point bank,
# bias_compare_LABEL compares the projections on those points.
#
# The free-bias forecast and its comparisons read tests/baseline_yamls
# (the 2x2pt cases inherit the parent 3x2pt controls there), so the
# selections that this run writes later into the working YAMLs do not
# invalidate them. Other studies read the working YAMLs as usual.
# A restart still checks the saved work: when any of the three steps
# finished in an earlier attempt, survey_reporting.py bias checks the
# saved files in a subshell with the step settings, its output in
# logs/bias_verify_LABEL.log. --verify checks the saved Fisher and point
# bank; --verify-results also the saved predictions and scores. ! inverts
# the status, so the branch runs when the check fails; it appends a 0
# line for each of the three steps, and run_step runs all three again:
#   check passes -> the "1" lines stay; run_step skips the three steps
#   check fails  -> "bias_check_LABEL 0", ... appended; the steps run
#
# LABEL runs over the cases with galaxy clustering (gg). Cosmic shear
# has none: survey_reporting.py bias refuses a case without gg, and a
# case with cluster-galaxy clustering (cg), which does not support a
# nonzero quadratic bias b2.
for LABEL in 2x2pt 3x2pt 2x2pt_tatt 3x2pt_tatt w0wa_3x2pt; do
  if step_done "bias_check_${LABEL}" || step_done "bias_fisher_${LABEL}" || \
      step_done "bias_compare_${LABEL}"; then
    BIAS_VERIFY_OPTION=--verify
    if step_done "bias_compare_${LABEL}"; then
      BIAS_VERIFY_OPTION=--verify-results
    fi
    if ! (
      step_environment
      "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/worker_process.py" \
        "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
        --project "${PROJECT_DIR:?}" --case "${LABEL}" --run "${RUN_DIR:?}" \
        "${BIAS_VERIFY_OPTION}"
    ) > "${RUN_DIR:?}/logs/bias_verify_${LABEL}.log" 2>&1; then
      printf '  Refreshing bias study for %s.\n' "${LABEL}"
      printf 'bias_check_%s 0\nbias_fisher_%s 0\nbias_compare_%s 0\n' \
        "${LABEL}" "${LABEL}" "${LABEL}" >> "${PROGRESS:?}" \
        || { error "WRITE ${PROGRESS}"; return 1; }
    fi
  fi
  run_step "bias_check_${LABEL}" 1 \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --check \
    || { error "STEP FAILED: bias_check_${LABEL}"; return 1; }
  run_step "bias_fisher_${LABEL}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --fisher --mpi \
    || { error "STEP FAILED: bias_fisher_${LABEL}"; return 1; }
  run_step "bias_compare_${LABEL}" "${RANKS:?}" \
    "${CORE_DIR:?}/shared_test_units/survey_reporting.py" bias \
    --project "${PROJECT_DIR:?}" \
    --case "${LABEL}" \
    --run "${RUN_DIR:?}" \
    --mpi \
    || warning "TEST FAILED: bias_compare_${LABEL}"
done
unset -v LABEL BIAS_VERIFY_OPTION
