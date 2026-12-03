"""Minimize -2 log posterior for hybrid configuration 3 (3x2pt, w0wa).

A hybrid example takes the background expansion and the matter power
spectra from trained neural-network emulators instead of a Boltzmann code
such as CAMB; cosmolike still computes the survey projections, the galaxy
bias and the intrinsic alignments.
Configuration 3 is the roman_fourier.combo_3x2pt likelihood (cosmic
shear, galaxy-galaxy lensing and galaxy clustering, NLA intrinsic
alignments) of EXAMPLE_EMUL2_EVALUATE3.yaml, with w0wa dark energy:
w and w0pwa = w0 + wa are sampled.

This file only starts the shared driver, run() in
external_modules/code/cosmolike_core/cocoa_hybrid_sampling.py, whose
docstring lists every option. The driver reads the evaluate YAML (--input
selects another) and evaluates its sampler.evaluate.override point first.
It then searches for the smallest -2 log posterior = -2 (log prior + log
likelihood), starting from that point, with an annealed emcee ensemble: a
cloud of points (walkers) explored at decreasing temperatures, so the late
stages behave like a hill climber. --nstw sets the steps per walker in
each temperature stage.

Results go to projects/roman_fourier/chains/; the driver refuses to
overwrite an existing result, so each run needs a new --outroot.

From the Cocoa/ folder with Cocoa activated, this command evaluates the
fiducial point and prints the sampled-parameter order without sampling:

    python ./projects/roman_fourier/min/EXAMPLE_EMUL2_MINIMIZE3.py --check

The project README gives the MPI commands: mpirun -n 2 ... starts two
cooperating copies of this script (MPI ranks); one coordinates and the
others evaluate the model.
"""

from pathlib import Path
import sys

# project = the roman_fourier folder: resolve() makes the path of this
# file absolute, and parents[1] climbs two folders (parents[0] is min/,
# parents[1] is roman_fourier/); project.parents[1], two levels up, is
# the Cocoa/ folder, which holds the shared core.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
# insert(0, ...) puts the core first on Python's module search path, so the
# import below finds cocoa_hybrid_sampling there. Nothing numerical may be
# imported before it: that module fixes the BLAS thread counts (one thread
# per MPI rank) before numpy loads.
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ is "__main__" only when this file runs as a script (on every MPI
# rank), not when another module imports it.
if __name__ == "__main__":
    run(
        mode="minimize",
        project=project,
        example=3,
    )
