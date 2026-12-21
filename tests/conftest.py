"""Register the --high and --mask command line options of these tests.

pytest imports a file named conftest.py before it collects the tests of
that folder and its subfolders, and calls the functions with the reserved
names pytest_addoption and pytest_configure at fixed moments (they are
"hooks"). The file must sit in each project's tests folder, so it cannot
move; its content is the shared implementation in
cosmolike_core/shared_test_units/, bound here the same way
cocoa_test_utils.py binds the test harness.

--high=1 repeats the CFASTPT-vs-FASTPT sweeps (tests 15-17) at the
high-accuracy settings. --mask selects the scale-cut mask of those sweeps
and of the Halofit-vs-EE2 checks: "frozen" (the default, the contract
mask) or "ones" (every data point kept), the choices of this project's
harness (its fastpt_masks tuple).
"""

import os
import sys
import pytest

# The tests folder is not a package (a folder Python imports as a unit,
# marked by an __init__.py); inserting it first on the module search path
# lets the project shim resolve wherever pytest was launched from (the
# shim itself puts cosmolike_core on the path).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u


def pytest_addoption(parser):
    """Register --high and --mask on pytest's parser.

    The shared implementation and its documentation live in
    shared_test_units.conftest_addoption.

    Arguments:
      parser = pytest's option parser (supplied by pytest).

    Returns:
      nothing; the options become readable through config.getoption.
    """
    u._cct.conftest_addoption(parser, u._H.fastpt_masks)
    parser.addoption("--mpi-classes", action="store_true",
                     help="Distribute whole fiducial test classes over MPI ranks")
    parser.addoption("--mpi-fastpt", action="store_true",
                     help="Distribute FAST-PT probes and alignment points")
    parser.addoption("--mpi-nmodels", action="store_true",
                     help="Distribute N-models parameter points over MPI ranks")


def pytest_configure(config):
    """Copy the option values where the test classes read them.

    The tests are unittest.TestCase classes, which cannot receive pytest
    fixtures, so the values travel as environment variables. The shared
    implementation and its documentation live in
    shared_test_units.conftest_configure.

    Arguments:
      config = pytest's configuration object (supplied by pytest).

    Returns:
      nothing; the environment of this process gains COCOA_FASTPT_HIGH
      and COCOA_FASTPT_MASK.
    """
    u._cct.conftest_configure(config)
    modes = ("--mpi-classes", "--mpi-fastpt", "--mpi-nmodels")
    if 1 < sum(config.getoption(mode) for mode in modes):
        raise pytest.UsageError("Choose one MPI work distribution.")
    if config.getoption("--mpi-fastpt") or config.getoption("--mpi-nmodels"):
        from mpi4py import MPI
        if config.getoption("--mpi-nmodels"):
            u.NMODELS_COMM = MPI.COMM_WORLD
        else:
            u.FASTPT_COMM = MPI.COMM_WORLD


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep each selected class and its shared fixture on one MPI rank."""
    if config.getoption("--mpi-fastpt"):
        from shared_test_units.worker_process import distribute_fastpt

        distribute_fastpt(config, items, u.FASTPT_COMM)
    if config.getoption("--mpi-classes"):
        from mpi4py import MPI
        from shared_test_units.worker_process import distribute_classes
        distribute_classes(config=config, items=items, comm=MPI.COMM_WORLD)
