"""Angular projection, non-Limber clustering and lensing checks."""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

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
#   adopt_limber_gg: 0 (the default): below ell = 200 the exact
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
# project defaults to the exact projection because the delta chi2 below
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
#      and the clustering cache notices the change (a stale cache gives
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
#      (checked last, so a stale snapshot cannot hide checks 1-4).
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
#   adopt_limber_gs: 0 (the default): below ell = 200 the exact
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
# to the exact projection because the delta chi2 below is too large to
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
#      and the ggl cache notices the change (a stale cache gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default (non-Limber) evaluation reproduces the frozen
#      reference chi2 (checked last, so a stale snapshot cannot hide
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
#       spectrum plus, in Limber, what linear theory misses. The
#       default of every project.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog, so the density-density term needs no Limber hand-off
#       at any multipole. Built for thin spectroscopic lens bins; on
#       this project's wide bins it is a consistency check.
#
# Both are exact low-l projections, so the engine difference is small -
# the SVD's rank truncation against FKEM's Limber hand-off of the
# nonlinear density term - and the runtimes are comparable (wide bins
# bring few rank rows). This test freezes both statements.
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
#      last, so a stale snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# The engine delta chi2 of this project's frozen fiducial, measured
# with rank 5 and the SVD cap of 150; FKEM uses its separate cap
# of 200. The reference metadata records the validation thread count.
# See assertion 4 of the module docstring.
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
# nonlimber_tolerance_suite) documents the checks. On example2:
#
#     This project's 3x2pt data vector is in Fourier space:
#     C_gg_tomo_ells and C_gs_tomo_ells never take the early exit,
#     so test 3 checks that the tolerance changes nothing and test
#     4 is skipped; the FKEM hand-off (5) and the SVD noise (6)
#     apply to the Fourier vector.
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

# The bounds below come from this project's measurement (the values
# are in the comment of the module docstring above).
TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="example2",
    bias_parameter="roman_B1_8",
    expected_defaults=(0.002, 0.01),
    expected_lmax_nonlimber=200,
    change_bound=None,
    noise_bound=0.005,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.1,
)


# Unit test: the UV-fraction scale cut of C_ss and C_gs (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each Fourier spectrum C_l into
# the part sourced by modes below a cut k_max/D(z) (the IR part) and the
# rest (the UV part), and keeps a band power while the UV fraction
# |C_UV|/(|C_UV| + |C_IR|) stays below alpha = 0.05. k_max is quoted at
# z = 0 in h/Mpc, and D is the linear growth factor with D(0) = 1. The
# kept bands of a spectrum are a prefix in l; its last band center is
# l_max(k_max). This file checks the cut of cosmic shear C_ss (Limber,
# the only shear projection in cosmolike) and of galaxy-galaxy lensing
# C_gs on both projections adopt_limber_gs selects (Limber, and the FKEM
# non-Limber split).
#
# The checks (the shared factory fourier_ss_gs_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 3x2pt fiducial:
#   1. window off, the scale-cut drivers against the data-vector path,
#      bit for bit;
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


if "__main__" == __name__:
    unittest.main(verbosity=2)
