"""Check real-space and Fourier covariance assembly and comparison to likelihood data.

The shared checks run against this project's compiled interface.

Run from Cocoa/:

  python -m pytest projects/roman_fourier/tests/covariance/test_covariance_survey.py
"""

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.survey_and_cli import build_survey

import numpy as np
from cosmolike_notebook_utils.covariance.survey import observable_rows


def test_observable_layout():
    """Retain the Roman Fourier pairs and their 15 measured bands."""
    from test_command_line import survey

    settings = survey.configuration()
    excluded = [
        (4, 0), (5, 0), (6, 0), (6, 1), (6, 2),
        (7, 0), (7, 1), (7, 2), (7, 3),
    ]
    assert [tuple(pair) for pair in settings["excluded_gammat"]] == excluded
    rows = observable_rows(
        nlens=8,
        nsource=8,
        excluded_gammat=excluded,
    )
    # Real space has separate xi+ and xi- rows; Fourier uses one E row.
    assert rows.shape == (135, 3)
    assert 55 == np.sum(2 == rows[:, 0])
    assert 15 == len(settings["band_first"]) == len(settings["band_last"])
    assert 1485 == (36 + 55 + 8)*15


# Pytest collects the bound test functions assigned at module scope.
(
    test_compressed_transform,
    test_complete_connected_projection,
    test_band_rebinning_and_thread_determinism,
    test_supplied_formats_and_cuts,
    test_defined_null_rows_require_a_physical_mask,
    test_bad_file_indices_fail_before_selection,
) = build_survey(ci=ci, setup=survey_inputs)
