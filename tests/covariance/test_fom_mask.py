"""Check the project's scale-cut mask against covariance rows.

The Fourier mask marks retained band powers for each 3x2pt
observable; the test preserves their native row order.

Run from Cocoa/:

  python -m pytest projects/roman_fourier/tests/covariance/test_fom_mask.py
"""

from pathlib import Path
import sys

import numpy as np

# This file is under tests/covariance: parents[2] is the project.
# PROJECT.parents[1] is Cocoa, which contains the shared core.
PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(PROJECT / "covariance"))
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(CORE))

from shared_test_units.common import make_model
from shared_test_units.covariance_suites import assembled
import survey_inputs
import roman_fourier_covariance as survey
from shared_test_units.covariance_fom_and_checks import _derivative_inputs, _layout, _resolve


def test_roman_fourier_retained_mask_keeps_observable_identity():
    """Retained rows preserve every observable and angular-bin identity."""
    mask_file = PROJECT / "tests/frozen/data/roman_example.mask"
    # Column zero is the native row index; column one selects the bin.
    mask_table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(1485))
    mask = mask_table[:, 1].astype(bool)

    ci, _, settings, options = _resolve(project=PROJECT)
    inputs, center, _ = _derivative_inputs(project=PROJECT)
    name, = inputs["likelihood"]
    assert name == "roman_fourier.combo_3x2pt"
    assert inputs["likelihood"][name]["data_file"] == "roman_example.dataset"
    assert len(center) == 33

    with make_model(info=inputs) as model:
        layout = _layout(
            ci=ci,
            like=model.likelihood[name],
            space=options["space"],
            settings=settings,
        )

    assert layout["size"] == 1485
    retained = np.flatnonzero(mask[:1485])
    assert retained.size == 1359
    np.testing.assert_array_equal(layout["native_rows"], retained)
    np.testing.assert_array_equal(layout["covariance_rows"], retained)


def test_assembled_survey_amplitudes(tmp_path):
    assembled.check_assembled_survey_amplitudes(
        survey_inputs.ci, tmp_path,
        lens_stretch=survey_inputs.LENS_STRETCH,
    )


def test_project_fourier_forecast_area_and_signal():
    assembled.check_project_fourier_forecast_area_and_signal(
        survey_inputs.ci, survey,
        expected_area_sr=2415.0*(np.pi/180.0)**2,
    )
