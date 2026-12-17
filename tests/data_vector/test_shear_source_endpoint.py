"""Check the Roman Fourier shear integral at the last source sample.

At broad point 40 the intrinsic alignment amplifies a jump in source bin 8.
Compare the two reference integration orders with the original photo-z shifts
and with five-sigma shifts, including a larger shift in another bin.

Run from an activated Cocoa/ directory with

    python -m pytest -q \
        projects/roman_fourier/tests/data_vector/test_shear_source_endpoint.py
"""

import os
from pathlib import Path
import sys

os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(PROJECT / "interface"))

import cocoa_test_utils as u
from accuracy_run import CASES
import cosmolike_roman_fourier_interface as ci
import numpy as np
from shared_test_units import survey_driver as survey_accuracy, survey_points_and_blocks as survey_joint_draws
from shared_test_units.survey_points_and_blocks import LIMIT


def _shear_vector(native, read, factor):
    """Set the shear quadrature multiplier and copy the masked prediction.

    Arguments:
      native = the ordinary numerical controls of the shear likelihood.
      read   = the compiled masked data-vector getter.
      factor = multiplier of the shear integration order.

    Returns a one-dimensional array. The new setting stays active.
    """
    ci.init_accuracy_boost(
        accuracy_boost=native["accuracyboost"],
        integration_accuracy=native["integration_accuracy"],
        integration_accuracy_ss=factor,
    )
    return np.array(read(), dtype=float, copy=True)


def test_shear_source_endpoint():
    """Check convergence and exact restoration with one CAMB calculation."""
    case = CASES["shear"]
    info = survey_accuracy.configuration(project=PROJECT, case=case)
    setting = survey_accuracy.controls(info)
    native = setting["native"]
    trial = survey_accuracy.model_input(info=info, setting=setting)
    name, = trial["likelihood"]
    read, read_mask, read_precision, _ = survey_accuracy.survey(ci=ci, case=case)

    # Row 40 follows the 25 focused rows in the projection check.
    broad = survey_joint_draws.draw_broad_points(info=info, seed=10137)
    point = broad[15]
    assert point["roman_A1_2"] > 4.8
    sigma = info["params"]["roman_DZ_S8"]["prior"]["scale"]
    assert sigma == info["params"]["roman_DZ_S6"]["prior"]["scale"]
    shifts = [point[f"roman_DZ_S{i}"] for i in range(1, 9)]

    with u.make_model(info=trial) as model:
        result = model.logposterior(point, cached=False)
        assert np.isfinite(result.logpost)
        source = np.loadtxt(model.likelihood[name].source_file)
        assert source[-1, -1] > 0.0
        np.testing.assert_array_equal(source[-1, 1:-1], 0.0)

        original = np.array(read(), dtype=float, copy=True)
        precision = np.array(read_precision(), dtype=float)
        assert 540 == np.count_nonzero(read_mask())
        assert precision.shape == (original.size, original.size)

        for sixth, eighth in (
            (shifts[5], shifts[7]),
            (shifts[5], 5 * sigma),
            (shifts[5], -5 * sigma),
            (5 * sigma, -5 * sigma),
        ):
            bias = shifts.copy()
            bias[5], bias[7] = sixth, eighth
            ci.set_nuisance_shear_photoz(bias=bias)
            coarse = _shear_vector(native=native, read=read, factor=4.)
            fine = _shear_vector(native=native, read=read, factor=8.)
            restored = _shear_vector(native=native, read=read, factor=4.)
            np.testing.assert_array_equal(restored, coarse)
            score = survey_accuracy.distance(
                left=coarse, right=fine, precision=precision,
            )
            assert score < LIMIT, (
                f"Shear ×4 vs ×8 at point 40 with shifts {sixth}, {eighth} "
                f"in bins 6 and 8 gave Δχ² = {score:.6g}"
            )

        ci.set_nuisance_shear_photoz(bias=shifts)
        restored = _shear_vector(
            native=native, read=read, factor=native["integration_accuracy_ss"],
        )
        np.testing.assert_array_equal(restored, original)
