"""Check numerical accuracy of the Roman Fourier-space predictions.

One scan varies a single numerical setting at the joint NLA fiducial.
Six checks compare MCMC and refined predictions for cosmic shear, 2×2pt
and 3×2pt under NLA and TATT. The measured quantity is the quadratic
prediction distance delta.T @ precision @ delta on the retained data,
where delta is the difference of the two predictions and precision the
inverse covariance of the masked data vector.

The combined accuracy check reports the 50 broad-prior draws. It requires
25 complete draws inside the conditional 31D ΛCDM Fisher region to meet
the strict prediction-distance threshold of 0.2. The separate native integration
scan holds CAMB fixed and compares nine quadratures with level 7 at five
high-clustering-amplitude draws and five additional high-alignment-exponent
draws. Distances outside the target on this stress sample are advisory.

What a failure means. The one-setting scan, the six checks A1-A6 and the
native integration scan print their distances and do not fail on their
size. The N-random-models check fails when one of its 25 focused draws
reaches delta chi2 = 0.2; the message lists those rows.
test_focused_native_accuracy fails when, at one of the 25 draws
of its probe, the MCMC quadrature differs from level 7 by delta chi2 of
0.2 or more, or when the MCMC quadrature or level 7 differs that much
from the finer setting (NATIVE_EXTENDED_FINER), or when the saved draws
no longer match their pin; the message names the Fisher row.
TestAccuracyBoundaries fails when the compiled library accepts or
rejects the wrong integration_accuracy levels.

Run the tests from the Cocoa/ folder (start_cocoa.sh sourced). The
native integration scan takes hours, so pytest skips it unless
COCOA_TEST_NATIVE_SCAN=1:

    python -m pytest -s projects/roman_fourier/tests/data_vector/test_accuracy.py

Started as a script, the first argument selects one mode:

    python projects/roman_fourier/tests/data_vector/test_accuracy.py MODE ...

    --native-mpi --native-output NEW_FOLDER
        the native integration scan on MPI ranks
        (TestNativeIntegrationAccuracy);
    --redraw-native TABLE_FOLDER
        redraw the native figure from saved tables, without a model;
    diagnose [--mpi] [--seed N] ...
        the complete-model cost diagnostic
        (shared_test_units/accuracy_and_grid.py; diagnose --help lists
        its options).

A mode on MPI ranks starts with mpirun:

    mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/roman_fourier/tests/data_vector/test_accuracy.py \\
        --native-mpi --native-output NEW_FOLDER
"""

import os
import sys

# The MPI modes split their work over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# COCOA_NATIVE_MPI=1 tells the shared native suite
# (shared_test_units/native_integration.py) to use MPI.COMM_WORLD.
if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
# sys.argv[1:2] is a list holding the first argument, or an empty list
# when there is none (a slice never raises IndexError). diagnose may run
# on MPI ranks (with --mpi); on one process the variable is harmless.
if sys.argv[1:2] == ["diagnose"]:
    os.environ["COBAYA_NOMPI"] = "1"
# A mode without MPI support, started by mpirun on R ranks, would run R
# identical copies that write the same files; stop such a launch. An MPI
# launcher puts the number of ranks into the environment before Python
# starts, so no mpi4py import is needed to read it: OMPI_COMM_WORLD_SIZE
# (Open MPI), PMI_SIZE (MPICH and Intel MPI), PMIX_SIZE (PMIx launchers,
# such as Slurm's srun) and MV2_COMM_WORLD_SIZE (MVAPICH2). The check runs
# only when the file is started as a script; pytest imports it.
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        diagnostic_mpi = sys.argv[1:2] == ["diagnose"] and "--mpi" in sys.argv
        if not native_mpi and not diagnostic_mpi:
            raise SystemExit("MPI launch requires --native-mpi or diagnose --mpi.")

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")


# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units import accuracy_and_grid as native_accuracy
import numpy as np
import shared_test_units as cct
from shared_test_units import projection_suites
from shared_test_units.suites import nmodels_draw

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)


TestAccuracyBoundaries = native_accuracy.boundary_suite(script=__file__, verbose=False)
NATIVE_FAMILIES = native_accuracy.NATIVE_FAMILIES


def _native_points():
    """Choose separate high-clustering-amplitude and high-IA Roman states.

    All fifty Roman draws vary the cosmology and nuisances. Select the five
    largest fiducial-normalized galaxy clustering amplitudes, followed by
    the five largest NLA redshift exponents among the remaining points.
    Stable sorting breaks ties by original row order.

    Returns:
      ten (seed, point) pairs: the seed of the draw and the dictionary of
      its sampled parameters; the five amplitude rows come first.
    """
    points, held = nmodels_draw(u=u, example="example2")
    assert 50 == len(points) and not any(held)
    table, _ = u.NMODELS_POINT_TABLES["example2"]
    with np.load(os.path.join(u.TESTS_DIR, table), allow_pickle=False) as saved:
        seeds = saved["seeds"].copy()
    fiducial = u.load_frozen_point("example2")
    amplitudes = [
        cct.largest_amplitude_ratio(point=point, fiducial=fiducial)
        for point in points
    ]
    # sorted(range(n), key=amplitudes.__getitem__) orders the row indices
    # 0, ..., n-1 by amplitudes[index]; reverse=True puts the largest first,
    # and [:5] keeps five. remaining = the other 45 row indices, in order.
    rows = sorted(range(len(points)), key=amplitudes.__getitem__, reverse=True)[:5]
    remaining = [index for index in range(len(points)) if index not in rows]
    exponents = [point["roman_A1_2"] for point in points]
    remaining.sort(key=exponents.__getitem__, reverse=True)
    rows.extend(remaining[:5])
    selected = []
    for index in rows:
        selected.append((int(seeds[index]), points[index]))
    return selected


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="Roman Fourier space",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
    finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
    # Seed 147 has a level-7 reference that changes under refinement; keep its
    # raw scores and timings while excluding it from accuracy selection.
    excluded_seed=147,
)


def _native_reference(
    example,  # example key selecting the probe's Fisher reference
):
    """Return the directory and checksum of the probe's 25 saved joint draws.

    The checksum keeps every quadrature candidate at the same cosmologies
    and nuisance parameters. The returned directory holds the full draws
    and the bounded Fisher calibration that supplied them.

    Arguments:
      example = example1 (cosmic shear) or example2 (3x2pt).

    Returns:
      (directory, pin): tests/fisher_reference/ or its 3x2pt/ subfolder,
      and the SHA-256 pin that its focused_nuisance_25.npz must match.
    """
    directory = os.path.join(u.TESTS_DIR, "fisher_reference")
    if "example2" == example:
        return (
            os.path.join(directory, "3x2pt"),
            "d1c68fff7b035069eb0e2a742d13996f3a963aaae3dc7e28f8b6201ae19c1c43",
        )
    assert "example1" == example
    return (
        directory,
        "7e844c33c00b22917a5c605bed93b2869aac127014d0a0cf035f7abeafce4a19",
    )


test_focused_native_accuracy = native_accuracy.fourier_focused_test(
    u=u, reference=_native_reference,
)


if __name__ == "__main__":
    native_accuracy.fourier_main(u=u, native_suite=TestNativeIntegrationAccuracy)
