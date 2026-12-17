"""Verify both Roman Fourier EMUL2 routes and their paired predictions.

Six Evaluate/MCMC checks inspect the actual density and distance providers
and request sigma8 at redshift zero. The two survey comparisons use CAMB
and the hybrid matter emulator at 25 broad and 25 Fisher-focused points
per probe, varying cosmology and nuisance parameters together. Each pair
uses the same survey inverse covariance. The advisory test reports every
distance outside 0.2 and requires a complete reference calculation.

A failure of test_emul2_runtime_providers names the yaml: a quantity
comes from another provider than the EMUL2 route declares, the posterior
is not finite, or the compiled library does not run OMP_NUM_THREADS
threads after an evaluation. The E5 comparisons (TestHybridEmulator)
report large distances without failing; they fail when a point table
lacks rows or the comparison is incomplete (a missing CAMB prediction,
no valid vector), and pytest skips them when the emulator code or
networks are not installed.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/roman_fourier/tests/data_vector/test_emul2.py
"""

import os
import sys
import unittest

import pytest

# The tests/ folder (one level up) holds cocoa_test_utils.py; insert(0, ...)
# puts it first on the module search path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# OpenMP reads OMP_NUM_THREADS when the compiled libraries load; setdefault
# sets it only when the user has not set it.
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))


@pytest.mark.parametrize(
    "filename",
    [
        "EXAMPLE_EMUL2_EVALUATE1.yaml",
        "EXAMPLE_EMUL2_EVALUATE2.yaml",
        "EXAMPLE_EMUL2_EVALUATE3.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC1.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC3.yaml",
    ],
)
def test_emul2_runtime_providers(filename):
    """Check the original Roman Fourier model, then its explicit sigma8(z=0) request.

    The model is first built from the yaml as it is: H0 must come from the
    input parameters and rdrag from emulrdrag, and the posterior must be
    finite at the yaml's evaluate point (an MCMC yaml: at a valid random
    point). Then sigma8 at z = 0 is requested, which emulmps must supply,
    and the point is evaluated again.

    Arguments:
      filename = the yaml, relative to the project folder; pytest runs the
                 function once per entry of the parametrize list.
    """
    from pathlib import Path
    import cocoa_test_utils as u
    import cosmolike_roman_fourier_interface as ci
    from shared_test_units.emul2_provider_check import check_runtime_providers

    project = Path(__file__).resolve().parents[2]
    original, sigma8, thread_counts = check_runtime_providers(
        u, ci, project / filename, filename,
    )
    print(
        f"{filename}: {original}, sigma8_z(0)={sigma8:.4f}, "
        f"native OpenMP after build and both evaluations={thread_counts}"
    )



class TestHybridEmulator(unittest.TestCase):
    """Compare the hybrid matter emulator on fixed survey benchmarks.

    The points come from the saved benchmark tables, not from the frozen
    reference state of the other tests in this folder. The test runs when
    the candidate code and networks are installed. Broad-prior
    accuracy exceedances and individual nonfinite candidate predictions are
    advisory. Missing CAMB predictions or a comparison with no valid vectors
    fail the test. Saved Fisher contours do not affect the numerical verdict.
    """

    def test_e5_hybrid_emulator_accuracy(self):
        """Compare the cosmic-shear benchmark."""
        self._compare_hybrid_emulator("shear")

    def test_e5_hybrid_emulator_3x2pt(self):
        """Compare the full 3×2pt benchmark."""
        self._compare_hybrid_emulator("3x2pt")

    def _compare_hybrid_emulator(self, probe):
        """Run the saved 25 broad and 25 focused points for one probe.

        Arguments:
          probe = "shear" for tests/fisher_reference/ or "3x2pt" for
                  tests/fisher_reference/3x2pt/; passed on as --probe.

        Returns:
          nothing; the test fails when the driver exits with a nonzero
          status, which under --advisory means an incomplete calculation.
        """
        from datetime import datetime, timezone
        from pathlib import Path

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        sys.path.insert(0, str(root / "external_modules/code/cosmolike_core"))
        from shared_test_units.emul2_comparison import run_hybrid_comparison

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (
            stamp + "_" + str(os.getpid()))
        benchmark = project / "tests/fisher_reference"
        if probe == "3x2pt":
            benchmark /= "3x2pt"
        focused = benchmark / "focused_25_emulator.txt"
        prior = benchmark / "prior_25_joint.txt"
        run_hybrid_comparison(
            self, project, output, ((prior, 25), (focused, 25)),
            ("--probe", probe, "--local-points", str(focused),
             "--limit", "0.2"),
            f"E5 hybrid emulator vector accuracy ({probe}):",
        )


if "__main__" == __name__:
    unittest.main(verbosity=2)
