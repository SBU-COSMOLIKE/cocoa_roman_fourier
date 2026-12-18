"""Survey inputs for the shared MPI data-vector tests.

Each case names one likelihood and its active correlations. The driver
checks the priors before drawing focused and broad rows, then distributes
the comparisons across MPI ranks.
From an activated Cocoa directory run

    python projects/roman_fourier/tests/data_vector/accuracy_run.py check
"""

from dataclasses import replace
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))

from shared_test_units.survey_driver import Case, main


# At steep alignment tilts, shear also needs a tighter Boltzmann solver.
# Keep the two independent references common to shear and its joint probes.
CASES = {
    "shear": Case(
        example=1,
        probe="cosmic_shear",
        reference=".",
        refined_camb_reference=True,
    ),
    "2x2pt": Case(
        fourier_bands=True,
        example=2,
        probe="combo_2x2pt",
        reference="3x2pt",
        refined_camb_reference=True,
    ),
    "3x2pt": Case(
        fourier_bands=True,
        example=2,
        probe="combo_3x2pt",
        reference="3x2pt",
        sampler=2,
        refined_camb_reference=True,
    ),
    "w0wa_3x2pt": Case(
        fourier_bands=True,
        example=3,
        probe="combo_3x2pt",
        reference="3x2pt",
        sampler=3,
        lcdm="3x2pt",
        refined_camb_reference=True,
    ),
}


# These additional optical checks use the nonzero TATT parameters of
# the project's frozen regression tests. They never rewrite MCMC examples.
for label, case in list(CASES.items()):
    if not case.lcdm and "N" not in case.active:
        CASES[label + "_tatt"] = replace(case, tatt=True)


if __name__ == "__main__":
    raise SystemExit(main(project=PROJECT, cases=CASES))
