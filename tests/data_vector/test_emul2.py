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
    from ctypes import CDLL
    from pathlib import Path

    import numpy as np
    import cocoa_test_utils as u
    import cosmolike_roman_fourier_interface as ci
    from cobaya.yaml import yaml_load_file
    from shared_test_units.emulator import check_emul2_providers

    u.require_cocoa_environment()
    project = Path(__file__).resolve().parents[2]
    info = yaml_load_file(str(project / filename))
    sampler = info.pop("sampler")
    info.pop("output", None)
    # CDLL opens the loaded interface a second time (the loader returns
    # the copy already in memory), so omp_get_max_threads reports the
    # OpenMP thread count the interface's next parallel region will use
    get_threads = CDLL(ci.__file__).omp_get_max_threads
    expected_threads = int(os.environ["OMP_NUM_THREADS"])
    with u.make_model(info) as model:
        thread_counts = [get_threads()]
        original = check_emul2_providers(model)
        assert "input" == original["H0"]
        assert "emulrdrag" == original["rdrag"]
        if "evaluate" in sampler:
            point = sampler["evaluate"]["override"]
            posterior = model.logposterior(point, cached=False)
        else:
            # draws points from the reference distribution of each sampled
            # parameter (its prior when the yaml gives no ref), seed 42,
            # until one has a finite posterior
            point, posterior = model.get_valid_point(
                max_tries=50 * model.prior.d(),
                random_state=np.random.default_rng(42),
            )
        assert np.isfinite(posterior.logpost), filename
        thread_counts.append(get_threads())
        assert original == check_emul2_providers(model)

        # Exercise the additional normalization only after verifying the
        # unmodified model: adding a requirement can change Cobaya's suppliers.
        model.add_requirements({"sigma8_z": {"z": [0.0]}})
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        posterior = model.logposterior(point, cached=False)
        assert np.isfinite(posterior.logpost), filename
        thread_counts.append(get_threads())
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        sigma8 = np.asarray(model.provider.get_sigma8_z([0.0]))
        assert (1,) == sigma8.shape and np.isfinite(sigma8[0]) and 0 < sigma8[0]
        print(
            f"{filename}: {original}, sigma8_z(0)={sigma8[0]:.4f}, "
            f"native OpenMP after build and both evaluations={thread_counts}"
        )
        assert thread_counts[1:] == [expected_threads] * 2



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
        from shared_test_units.worker_process import run_worker

        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Hybrid emulator inputs are not installed: " + ", ".join(missing),
            )

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (stamp + "_" + str(
            os.getpid(),
        ))
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print(
            f"E5 hybrid emulator vector accuracy ({probe}):",
            output,
            flush=True,
        )
        # frozen names the saved benchmark folder (fisher_reference/), not
        # the tests/frozen/ reference state of the other tests.
        frozen = project / "tests/fisher_reference"
        if "3x2pt" == probe:
            frozen /= "3x2pt"
        focused = frozen / "focused_25_emulator.txt"
        prior = frozen / "prior_25_joint.txt"
        # The pass counts are quoted out of 25 points per table: a table with a
        # missing row would change that denominator even when every CAMB
        # evaluation succeeds. The list keeps the non-empty lines that are
        # not the "#" column header.
        for path, count in ((prior, 25), (focused, 25)):
            rows = [
                s
                for s in path.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        result = run_worker(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--probe",
                probe,
                "--local-points",
                str(focused),
                "--limit",
                "0.2",
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


if "__main__" == __name__:
    unittest.main(verbosity=2)
