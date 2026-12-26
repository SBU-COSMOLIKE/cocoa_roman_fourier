"""Check the non-Limber clustering, galaxy-galaxy lensing and shear predictions.

Below a multipole cap (lmax_nonlimber, 225 in this project), the
clustering spectra C_l^gg and the galaxy-galaxy lensing spectra C_l^gs
are computed without the Limber approximation, which fails at low l for
kernels that overlap in redshift. With adopt_limber_ss: 0, the cosmic
shear spectra C_l^ss use the FKEM projection below the same cap. The
tests, each documented next to its class:

  - TestNonLimberGG, TestNonLimberGGL: each Limber flag reaches the C
    code and changes only its own block of the data vector;
  - TestNonLimberLowrankGG: the distance between the FKEM and low-rank
    SVD clustering engines at the frozen fiducial keeps its measured
    value;
  - TestNonLimberTolerance: the early-exit tolerance, the FKEM hand-off
    and the noise they put into finite-difference derivatives. With
    shear_checks=True it adds the optional FKEM cosmic-shear checks
    10-14. Tests 10 and 11 need the real-space shear early exit, so
    they skip on this Fourier data vector. Tests 12-14 apply here: FKEM
    against Limber C_ss near the cap, the accuracy-boost scaling of the
    shear tolerance, and the production vector, bit for bit, after the
    shear checks;
  - TestSsGsScaleCut: the UV-fraction scale cut of C_ss and C_gs.

A failure means that a non-Limber setting does not reach the C code,
changes the wrong block, leaves state behind, or moves the frozen chi2
or a measured delta chi2. Each message names the setting or the check.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/roman_fourier/tests/data_vector/test_nonlimber.py

Started as a script, the file runs one of these modes instead:

    --bias-study STAGE ...
        one stage of the quadratic-bias engine study
        (shared_test_units/nonlimber_bias.py lists the stages);
    --plot-scale-cuts FOLDER
        run the three scale-cut checks and draw their figure into FOLDER;
    --redraw-scale-cuts FOLDER
        redraw that figure from the saved cut grids, without a model.

Without these options, unittest runs the test classes.
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
from pathlib import Path
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import cosmolike_roman_fourier_interface as ci

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# The galaxy clustering (gg) spectrum C_ell^gg enters the data vector
# through w(theta) in real space and directly in Fourier space. The Limber
# approximation reduces the exact projection, a double integral over the
# two radial kernels with spherical Bessel functions, to one integral along
# the line of sight with P(k) evaluated at k = (ell + 1/2)/chi; it is
# accurate when the kernels vary slowly on the radial scale chi/ell, so it
# degrades at low ell and for narrow kernels. The likelihood yaml key
# adopt_limber_gg chooses how C_ell^gg is computed:
#
#   adopt_limber_gg: 0 (the default): below ell = 225 the FKEM
#       projection, computed by cosmolike's C_cl_tomo with the split of
#       Fang, Krause, Eifler & MacCrann (arXiv:1911.11947): an FFTLog
#       integral of the linear power spectrum plus, in Limber, what
#       linear theory misses. In Fourier space each band center takes
#       the Limber value plus the non-Limber correction interpolated
#       linearly between the two integer multipoles around it.
#   adopt_limber_gg: 1: the Limber approximation at every multipole.
#
# The lens galaxy redshift distributions are narrow, so the Limber
# approximation fails at low ell for the clustering auto spectra; this
# project defaults to FKEM because the delta chi2 below
# is too large to absorb. This test measures what Limber would cost.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in this pytest
# process (one model per setting, all with example2's dimensions, so the
# flag must reach the compiled library and its caches must rebuild): the
# default, the other setting and the default again. It computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 a Limber model would
# score against a data set generated with non-Limber clustering. It prints
# the total and the contribution of each lens bin, delta_b^T C^-1 delta_b
# with delta_b the bin's own block of delta (zero elsewhere); the cross
# terms between bins are left out, so the contributions need not add up to
# the total.
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the clustering cache notices the change (an out-of-date cache gives
#      zero);
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal between the two
#      evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default evaluation reproduces the frozen reference chi2
#      (checked last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    measured=3.476402519,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The galaxy-galaxy lensing (ggl) spectrum C_ell^gs enters the data vector
# through gamma_t(theta) in real space and directly in Fourier space. The
# Limber approximation reduces the exact projection, a double integral over
# the two radial kernels with spherical Bessel functions, to one integral
# along the line of sight with P(k) evaluated at k = (ell + 1/2)/chi; it is
# accurate when the kernels vary slowly on the radial scale chi/ell, so it
# degrades at low ell and for narrow kernels. The likelihood yaml key
# adopt_limber_gs chooses how C_ell^gs is computed:
#
#   adopt_limber_gs: 0 (the default): below ell = 225 the FKEM
#       projection, computed by cosmolike's C_gs_tomo with the split of
#       Fang, Krause, Eifler & MacCrann (arXiv:1911.11947): an FFTLog
#       integral of the linear power spectrum plus, in Limber, what
#       linear theory misses. In Fourier space each band center takes
#       the Limber value plus the non-Limber correction interpolated
#       linearly between the two integer multipoles around it.
#   adopt_limber_gs: 1: the Limber approximation at every multipole.
#
# The Limber approximation fails at low ell for the lens-source pairs
# whose kernels overlap in redshift (lens bin = source bin, or the
# source bin in front of the lens bin, where the signal is the intrinsic
# alignment of the sources times the lens density); this project defaults
# to FKEM because the delta chi2 below is too large to
# absorb (galaxy clustering has its own key, adopt_limber_gg; see
# test_nonlimber.py). This test measures what Limber would cost.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in this pytest
# process (one model per setting, all with example2's dimensions, so the
# flag must reach the compiled library and its caches must rebuild):
# non-Limber, Limber and non-Limber again. It computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 the Limber model
# would score against a data set generated with non-Limber ggl. It prints
# the total and the contribution of each lens-source pair,
# delta_p^T C^-1 delta_p with delta_p the pair's own block of delta (zero
# elsewhere); the cross terms between pairs are left out, so the
# contributions need not add up to the total.
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the ggl cache notices the change (an out-of-date cache gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default (non-Limber) evaluation reproduces the frozen
#      reference chi2 (checked last, so an out-of-date snapshot cannot hide
#      checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    measured=1.237624471,
    default=0,
)


# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# The likelihood yaml key nonlimber_lowrank_gg picks the engine behind
# the non-Limber galaxy clustering C_l^gg, entering the data
# vector directly in Fourier space (active when
# adopt_limber_gg: 0):
#
#   nonlimber_lowrank_gg: 0 - FKEM (Fang, Krause, Eifler & MacCrann,
#       arXiv:1911.11947): an FFTLog integral of the separable linear
#       spectrum plus a Limber correction for nonlinear power. This is
#       the Roman Fourier MCMC setting.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D_nonlimber_svd.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog below the independent SVD clustering cap. The unequal-time
#       power uses a geometric mean of the equal-time galaxy powers. RSD and
#       magnification keep the FKEM treatment.
#
# The measured distance compares the full survey predictions at these two
# engine and cap settings. It is a regression at one fiducial cosmology.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process (FKEM, SVD, FKEM again) and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(FKEM) - dv(SVD),
#
# with C^-1 the masked inverse covariance. It also reports each
# engine's steady-state evaluation time (informational).
#
# Assertions (the shared factory's five checks):
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C
#      code and the clustering cache notices the change;
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal;
#   3. switching back to FKEM reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 10%: a change in either non-Limber
#      engine, the kernels, or the covariance shows up here;
#   5. the FKEM default reproduces the frozen reference chi2 (checked
#      last, so an out-of-date snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# Frozen fiducial engine comparison. Rank five uses SVD cap 150. The current
# FKEM comparison uses the shared cap from the frozen likelihood.
DCHI2_MEASURED = 0.02589806764

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (likelihood keys nonlimber_tolerance_gg = 0.002 and
# nonlimber_tolerance_gs = 0.01 by default; 0 = no early exit). The
# shared factory (cosmolike_core/shared_test_units/suites.py,
# nonlimber_tolerance_suite) documents the checks. The CPL Example 3 varies w0 and w0+wa:
#
#     This project's 3x2pt data vector is in Fourier space:
#     C_gg_tomo_ells and C_gs_tomo_ells never take the early exit,
#     so test 3 checks that the tolerance changes nothing and test
#     4 is skipped; the FKEM hand-off (5) and the SVD noise (6)
#     apply to the Fourier vector.
#
#     shear_checks=True adds the FKEM cosmic-shear checks 10-14. The
#     Fourier shear spectra C_ss_tomo_ells never take the early exit
#     either, so tests 10 and 11, which need the real-space shear exit,
#     are skipped. Tests 12-14 apply: FKEM against Limber C_ss at
#     l = cap - 2, cap - 1 and cap (cap = lmax_nonlimber, 225), the
#     accuracy-boost scaling of the shear tolerance, and the production
#     vector, bit for bit, after the shear checks.
#
# The stencil noise is the whitened fourth difference of five evaluations
# (cosmolike_notebook_utils.fisher.get_stencil_noise, step h = 0.025) of
# the w0, wa and roman_B1_8 columns.
#
# At the stored fiducial, the hand-off check compares FKEM caps 150 and
# 200 with the numerical bounds supplied below. Its one-sided fourth-
# difference bound is a regression diagnostic, not a proof that a hand-off
# contribution is absent. Smooth fourth-order curvature also contributes.
#
# The SVD comparison sets the same galaxy-shear FKEM cap in both runs:
# only the galaxy-clustering engine changes. The measured fourth differences
# must satisfy this project's unchanged relative margin and absolute floor.
# The controlled comparison and validation are recorded in
# `tests/nonlimber_matched_caps_20261119.json`.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

def _ordinary_nonlimber_inputs(
    example,  # CPL Evaluate YAML name, read from the test YAML folder
    tatt,  # the diagnostic uses the example's NLA settings
):
    """Read sampled w0, w0+wa and lens bias at the Roman Fourier CPL fiducial.

    The shared tolerance suite calls this function for the configuration
    and the point it evaluates. baseline_yamls.yaml_path gives the run's
    working copy inside a test run (COCOA_TEST_YAMLS set), else the copy
    in tests/baseline_yamls/, so the test uses the run's settings.

    Arguments:
      example = the CPL Evaluate yaml, named relative to the project
                folder (for example "EXAMPLE_EVALUATE3.yaml").
      tatt    = True asks for TATT intrinsic alignment; this comparison
                runs with NLA only, so True fails the assertion below.

    Returns:
      (info, point): the Cobaya input dictionary without its sampler
      block, and the {parameter: value} point of its evaluate override.
    """
    from cobaya.yaml import yaml_load_file

    from shared_test_units.baseline_yamls import yaml_path

    assert not tatt
    path = yaml_path(tests_dir=Path(__file__).resolve().parents[1], relative=example)
    info = yaml_load_file(str(path))
    point = info.pop("sampler")["evaluate"]["override"]
    return info, point


# The bounds noise_bound, handoff_margin and svd_margin come from this
# project's measurement (the comment block above). The CPL example sets the
# CAMB tolerances halofit_tol = 1e-7 and HMCode_sigma_tol = 1e-6, which need
# CAMB built with the halofit tolerance patch (tests/README.md). With them,
# the w0, wa and roman_B1_8 columns stay below noise_bound = 0.005 at caps
# 150 and 200, and the hand-off and SVD tests pass. The section on the
# non-Limber early-exit tolerance checks of tests/data_vector/README.md gives
# the measured values.
TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="EXAMPLE_EVALUATE3.yaml",
    bias_parameter="roman_B1_8",
    expected_defaults=(0.002, 0.01),
    expected_lmax_nonlimber=225,
    evaluate_inputs=_ordinary_nonlimber_inputs,
    interface=ci,
    change_bound=None,
    noise_bound=0.005,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.1,
    shear_checks=True,
)


# Unit test: the UV-fraction scale cut of C_ss and C_gs (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each Fourier spectrum C_l into
# the part sourced by modes below a cut k_max/D(z) (the IR part) and the
# rest (the UV part), and keeps a band power while the UV fraction
# |C_UV|/(|C_UV| + |C_IR|) stays below alpha = 0.05. k_max is quoted at
# z = 0 in h/Mpc, and D is the linear growth factor with D(0) = 1. The
# kept bands of a spectrum are a prefix in l; its last band center is
# l_max(k_max). This file checks the cut of cosmic shear C_ss on its
# Limber projection and of galaxy-galaxy lensing C_gs on both
# projections adopt_limber_gs selects (Limber, and the FKEM non-Limber
# split).
#
# The likelihood also computes shear with FKEM below lmax_nonlimber
# when adopt_limber_ss: 0, as in the frozen fiducial. The scale-cut
# driver of C_ss uses Limber at every band center even then, and
# check 1 below compares it with C_ss_tomo_limber, the Limber spectra.
#
# The checks (the shared factory fourier_ss_gs_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 3x2pt fiducial:
#   1. window off, the scale-cut drivers against the data-vector path
#      (C_gs) and against C_ss_tomo_limber (C_ss), bit for bit;
#   2. C_IR + C_UV = C;
#   3. for C_ss with the intrinsic alignment off, C_IR agrees with an
#      independent numpy Limber integral;
#   4. at k_max = 50 h/Mpc the UV fraction is below alpha in every band;
#   5. l_max does not decrease with k_max, and the kept bands form nested
#      prefixes in l;
# and the next ordinary evaluation after the cut gives the data vector
# of before bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestSsGsScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestSsGsScaleCut = u.fourier_ss_gs_scale_cut_suite(
    u,
    name="TestSsGsScaleCut",
    example="example2",
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        from shared_test_units.nonlimber_bias import BiasStudy

        # The eight quadratic biases join the 31 sampled coordinates of the
        # joint ΛCDM example. Derivatives use the measured higher settings.
        study = BiasStudy(
            likelihood="roman_fourier.combo_3x2pt",
            survey_name="Roman Fourier",
            linear_names=tuple(f"roman_B1_{i}" for i in range(1, 9)),
            bias_names=tuple(f"roman_B2_{i}" for i in range(1, 9)),
            dimension=39,
            amplitude=2.1,
            cap=225,
            radial=4,
            fisher_integration=1,
            sizes_getter="compute_data_vector_3x2pt_fourier_sizes",
            fisher_camb={
                "AccuracyBoost": 2.,
                "k_per_logint": 50,
                "kmax": 10,
                "lens_potential_accuracy": 1.,
            },
        )
        study.main(u=u, ci=ci, argv=sys.argv[1:])
    elif "--plot-scale-cuts" in sys.argv[1:] or "--redraw-scale-cuts" in sys.argv[1:]:
        import argparse
        import tempfile
        from shared_test_units.figures import plot_fourier_scale_cuts

        parser = argparse.ArgumentParser(description="Plot the Fourier UV-fraction cuts.")
        actions = parser.add_mutually_exclusive_group(required=True)
        actions.add_argument(
            "--plot-scale-cuts",
            type=Path,
            metavar="DIRECTORY",
            help="Evaluate the frozen shear and two galaxy-lensing projections.",
        )
        actions.add_argument(
            "--redraw-scale-cuts",
            type=Path,
            metavar="DIRECTORY",
            help="Redraw the three saved cut grids without evaluating a model.",
        )
        args = parser.parse_args()
        if args.plot_scale_cuts is not None:
            # Freeze verification may change the working directory to Cocoa.
            directory = args.plot_scale_cuts.resolve()
            directory.mkdir(parents=True, exist_ok=True)
            # Publish only a complete, verified set. A failed assertion leaves
            # any previous plots and arrays in the user's directory intact.
            # The with block deletes the temporary folder at its end.
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                stage = Path(temporary)
                case = u.fourier_ss_gs_scale_cut_suite(
                    u=u,
                    name="TestSsGsScaleCut",
                    example="example2",
                    output_directory=stage,
                )
                # case is a test class; case(methodName=NAME) builds one
                # instance of it that runs only the method NAME
                suite = unittest.TestSuite()
                for method in ("test_shear", "test_ggl_limber", "test_ggl_fkem"):
                    suite.addTest(case(methodName=method))
                result = unittest.TextTestRunner(verbosity=2).run(suite)
                if not result.wasSuccessful():
                    raise SystemExit(1)
                image = plot_fourier_scale_cuts(directory=stage)
                # Path.replace moves each file into directory and
                # overwrites a file of the same name there
                for file in stage.iterdir():
                    file.replace(directory / file.name)
                print(directory / image.name)
        else:
            print(plot_fourier_scale_cuts(directory=args.redraw_scale_cuts))
    else:
        unittest.main(verbosity=2)
