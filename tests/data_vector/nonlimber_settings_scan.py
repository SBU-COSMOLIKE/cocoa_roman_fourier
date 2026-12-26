"""Compare the production FKEM cap with 400 on the Roman Fourier spectra that use FKEM.

How to read this file
---------------------
Start at main. The end-to-end run uses --fourier-cap-scan and sends
both sets of points to fourier_scans.run. The two-cap calculation below
is a separate diagnostic. Follow _run_legacy_scan to scan_partition
for its predictions or refine_archive to repeat selected points on a
denser radial grid.

Every mode that builds a model reads the example's resolved
configuration (the run's working copy inside a test run). checked_controls
reads its numerical controls (NUMERICAL_KEYS, CAMB_NUMERICAL_KEYS) as they
are and fixes only the CAMB physics of REQUIRED_CAMB_PHYSICS and the
STRUCTURAL_SETTINGS. The production cap and radial boost of the two-cap
comparison are therefore those of the configuration; the upper cap is
UPPER_CAP.

Evaluate CAMB once per saved cosmology and reuse that physical state at both
caps. The cap change affects clustering, galaxy-shear and, with FKEM shear
(adopt_limber_ss: 0, the value of the resolved example2 configuration),
shear. The reported full prediction distance includes the signed
inverse-covariance cross term of the clustering block with the rest. With
Limber shear (adopt_limber_ss: 1), shear must be bitwise invariant. With
either shear projection, restoring the production controls must restore the
mean.

The default uses the 50 saved broad points. Use --combined for the 50 broad
and 25 conditional Fisher-region ΛCDM draws, or --focused for the latter
alone. Each scan writes its coordinates, predictions, precision and settings.
Use --refine-focused on a combined result to check a higher cap and radial grid.
Use --extrema to repeat both grids at the two largest original distances.
Use --redraw with the saved NPZ to reproduce its figure. A focused distance of 0.2
or larger fails the check after the arrays have been saved. Cap 400 supplies
a finite comparison and broad-tail results are advisory.

Words used here. FKEM is the non-Limber projection of Fang, Krause,
Eifler and MacCrann (arXiv:1911.11947); its cap lmax_nonlimber is the
multipole below which it replaces the Limber approximation. The radial
boost nonlimber_accuracyboost sets the number of comoving-distance nodes
of its FFTLog grid (read_radial_nodes). The prediction distance of two
masked vectors m_1 and m_2 is (m_1 - m_2)^T P (m_1 - m_2), with P the
masked inverse covariance (the precision). It splits into a clustering
part (gg), a part from the other entries (gs) and their signed cross term.
The gs part is galaxy-shear alone with Limber shear, and shear plus
galaxy-shear with FKEM shear.

--fourier-cap-scan is a separate study: the matched 3x2pt mean at caps up
to 5000 on the 50 broad and 25 focused points
(shared_test_units/fourier_scans.py); stage 2 of run_end_to_end.sh
runs it.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py \\
        --combined --dry-run
    mpirun -n 5 --bind-to none python -m mpi4py \\
        projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py \\
        --combined --mpi
    python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py \\
        --refine-focused NPZ_FILE

NPZ_FILE is the fkem_caps_combined.npz of a --combined scan. The records
go to --output (default projects/roman_fourier/chains/nonlimber_caps/).
"""
import argparse
from operator import itemgetter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# With --mpi the script splits the points over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process, so each
# rank builds its own model; Cobaya reads it when it is imported.
os.environ["COBAYA_NOMPI"] = "1"
# TESTS = the project's tests/ folder; it holds cocoa_test_utils.py, and
# the folder next to it, interface/, the compiled interface
TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent / "interface"))
import numpy as np
from cobaya.yaml import yaml_dump, yaml_load

import cocoa_test_utils as u
from shared_test_units.freeze import _read_freeze_source, configure_nmodels_threads
from shared_test_units.baseline_yamls import example_yaml_path, tests_path
from shared_test_units.nonlimber_bias import (
    native_projection_controls,
    paired_bias_distances,
)
from shared_test_units.projection_suites import _check_native_threads, _interface
from shared_test_units.suites import (
    _check_focused_distances,
    nmodels_current_info,
    nmodels_draw,
)


# The scan compares the configuration's production cap with a fixed higher cap.
EXAMPLE = "example2"
UPPER_CAP = 400
LIKELIHOOD = "roman_fourier.combo_3x2pt"
# Fixed CAMB physics: HMCode2020 nonlinear power and N_eff = 3.046.
REQUIRED_CAMB_PHYSICS = {
    "halofit_version": "mead2020",
    "nnu": 3.046,
    "standard_neutrino_neff": 3.046,
}
# CAMB numerical controls the YAML must state; the scan runs their values
# from the resolved configuration.
CAMB_NUMERICAL_KEYS = ("AccuracyBoost", "k_per_logint", "kmax")
# Fixed model choices: non-Limber clustering (gg) and galaxy-shear (gs),
# FKEM for clustering (nonlimber_lowrank_gg 0, no SVD) and NLA (IA_model 0).
STRUCTURAL_SETTINGS = {
    "adopt_limber_gg": 0,
    "adopt_limber_gs": 0,
    "nonlimber_lowrank_gg": 0,
    "IA_model": 0,
}
# Likelihood numerical controls, all read from the resolved configuration
# (the run's working copy inside a test run) and never fixed here.
NUMERICAL_KEYS = (
    "lmax_nonlimber", "accuracyboost", "internal_accuracyboost",
    "integration_accuracy", "integration_accuracy_ss", "integration_accuracy_gs",
    "integration_accuracy_gg", "nonlimber_accuracyboost", "nonlimber_zmax",
    "pk_z_refinement", "kmax_boltzmann", "nonlimber_lowrank_rank",
    "nonlimber_lowrank_lmax", "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
)


def checked_controls(info):
    """Read numerical controls from the resolved YAML; require fixed physics.

    Arguments:
      info = resolved Cobaya input of the example.

    Returns:
      (options, camb): the resolved likelihood block and CAMB extra_args.
      Their NUMERICAL_KEYS and CAMB_NUMERICAL_KEYS values are the settings
      the scan runs.

    Raises:
      ValueError when a key is missing, or when a value of
      REQUIRED_CAMB_PHYSICS or STRUCTURAL_SETTINGS differs.
    """
    camb = info["theory"]["camb"]["extra_args"]
    options = info["likelihood"][LIKELIHOOD]
    missing_camb = sorted((set(REQUIRED_CAMB_PHYSICS) | set(CAMB_NUMERICAL_KEYS)) - camb.keys())
    if missing_camb:
        raise ValueError(f"Missing explicit CAMB controls: {missing_camb}")
    for name, expected in REQUIRED_CAMB_PHYSICS.items():
        if camb[name] != expected:
            raise ValueError(f"CAMB {name}: expected {expected}, got {camb[name]}")
    missing_native = sorted((set(STRUCTURAL_SETTINGS) | set(NUMERICAL_KEYS)) - options.keys())
    if missing_native:
        raise ValueError(f"Missing resolved likelihood controls: {missing_native}")
    for name, expected in STRUCTURAL_SETTINGS.items():
        if options[name] != expected:
            raise ValueError(f"{name}: expected {expected}, got {options[name]}")
    return options, camb


def comparison_caps(info):
    """Use the resolved production cap and the planned upper comparison cap."""
    options, _ = checked_controls(info)
    return (int(options["lmax_nonlimber"]), UPPER_CAP)


def load_scan_inputs(
    focused,  # read only the 25 conditional Fisher draws
    archive=None,  # optional complete 75-point input file
    both=False,  # combine the two named project banks
):
    """Check the expanded model and read the exact named input coordinates.

    The model is the example2 configuration as the N-random-models check
    expands it; its CAMB physics and structural likelihood settings
    must hold, or the scan stops. The points are the 50 broad draws, the
    25 focused draws, both banks, or a saved archive of 50 broad and 25
    focused rows.

    Arguments:
      focused = True reads only the 25 conditional Fisher draws.
      archive = path of a saved 75-point input file, or None.
      both    = True appends the 25 focused draws to the 50 broad ones.

    Returns:
      (info, points, names, row_ids, labels, sources, center): the
      resolved Cobaya input, the list of {name: value} points, the 31
      parameter names, the seed or proposal index of each row, the group
      of each row ("broad" or "focused"), the SHA-256 digests of the
      input files, and the fiducial {name: value}.
    """
    # Step 1: the resolved model; its CAMB settings and the likelihood
    # structural settings must match the example
    info, center = nmodels_current_info(u=u, example=EXAMPLE)
    source = u.EXAMPLES[EXAMPLE]["provenance"]
    declared = _read_freeze_source(str(TESTS.parent), example_yaml_path(u, source))
    camb = info["theory"]["camb"]["extra_args"]
    if declared["theory"]["camb"]["extra_args"] != camb:
        raise ValueError("Expanded CAMB parameters differ from the source YAML.")
    checked_controls(info)
    # Step 2: the point bank; each table is pinned by a SHA-256 digest
    if focused:
        from shared_test_units.fourier_scans import archived_focused_points

        table, digest = u.NMODELS_FOCUSED_POINT_TABLES[EXAMPLE]
        points, actual_digest = archived_focused_points(
            u=u,
            example=EXAMPLE,
            info=info,
            center=center,
        )
        if actual_digest != digest:
            raise ValueError("The focused point pin changed during loading.")
        held = [False] * len(points)
        id_key = "proposal_indices"
        count = 25
    else:
        table, digest = u.NMODELS_POINT_TABLES[EXAMPLE]
        points, held = nmodels_draw(u=u, example=EXAMPLE)
        id_key = "seeds"
        count = 50
    with np.load(tests_path(u, table), allow_pickle=False) as bank:
        names = bank["names"].tolist()
        row_ids = bank[id_key]
        values = bank["values"]
        focus_fisher_sha = str(bank["fisher_sha256"]) if focused else None
    if (count, 31) != values.shape or set(names) != set(center) or any(held):
        raise ValueError("Expected complete, varying 31-parameter ΛCDM rows.")
    # the drawn points must equal the saved table row by row, and every
    # parameter must vary across the rows (np.ptp = maximum - minimum)
    ordered_rows = []
    for point in points:
        ordered_rows.append([point[name] for name in names])
    np.testing.assert_array_equal(values, ordered_rows)
    assert np.all(np.ptp(values, axis=0) > 0)
    labels = np.full(count, "focused" if focused else "broad")
    sources = {"focused" if focused else "broad": digest}
    if focused:
        sources["fisher"] = focus_fisher_sha
    if both:
        from shared_test_units.fourier_scans import archived_focused_points

        path, focused_sha = u.NMODELS_FOCUSED_POINT_TABLES[EXAMPLE]
        extra, actual_digest = archived_focused_points(
            u=u,
            example=EXAMPLE,
            info=info,
            center=center,
        )
        flags = [False] * len(extra)
        if actual_digest != focused_sha:
            raise ValueError("The focused point pin changed during loading.")
        if 25 != len(extra) or any(flags):
            raise ValueError("Expected 25 complete Fisher-region draws.")
        with np.load(tests_path(u, path), allow_pickle=False) as bank:
            row_ids = np.concatenate((row_ids, bank["proposal_indices"]))
            sources["fisher"] = str(bank["fisher_sha256"])
        points.extend(extra)
        labels = np.array(["broad"] * 50 + ["focused"] * 25)
        sources["focused"] = focused_sha
    if archive is not None:
        # The first 50 are the independent, checksum-pinned broad input. The
        # final 25 follow the full conditional Fisher metric in this column order.
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior
        from scipy.stats import chi2

        with np.load(archive, allow_pickle=False) as combined:
            np.testing.assert_array_equal(combined["names"], names)
            np.testing.assert_array_equal(combined["values"][:50], values)
            np.testing.assert_array_equal(combined["row_ids"][:50], row_ids)
            np.testing.assert_array_equal(combined["center"], [center[n] for n in names])
            labels = combined["groups"]
            np.testing.assert_array_equal(labels, ["broad"] * 50 + ["focused"] * 25)
            rows = combined["values"][50:]
            metric = combined["fisher_precision"]
            # cholesky raises unless the Fisher matrix is positive definite
            np.linalg.cholesky(metric)
            # The squared Mahalanobis distance of each focused row from the
            # center: offsets @ metric is (25, 31), and einsum "ij,ij->i"
            # multiplies it element by element with offsets and sums each
            # row, one number per row.
            offsets = rows - combined["center"]
            distances = np.einsum(
                "ij,ij->i",
                offsets @ metric,
                offsets,
            )
            np.testing.assert_allclose(
                distances,
                combined["mahalanobis2"],
                rtol=1.e-10,
            )
            # For a Gaussian in d = 31 dimensions this distance follows a
            # chi2 law with d degrees of freedom; chi2.ppf(.95, d) is its
            # 95% quantile, the edge of the joint 95% region.
            if not np.all((distances >= 0.) & (distances <= chi2.ppf(.95, len(names)))):
                raise ValueError("Focused inputs exceed the 31D joint Fisher region.")
            if digest != str(combined["broad_sha256"]) or (25, 31) != rows.shape:
                raise ValueError("Combined cap scan has an inconsistent source bank.")
            row_ids = combined["row_ids"]
            if (
                (75,) != row_ids.shape
                or not np.all(np.diff(row_ids[50:]) > 0)
                or not np.all(np.ptp(rows, axis=0) > 0)
            ):
                raise ValueError(
                    "Expected 25 distinct Fisher proposals with all coordinates varying."
                )
            # order[j] is the column of the prior's j-th parameter; logps is
            # finite only inside every prior range
            prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
            order = [names.index(n) for n in prior.params]
            for row in rows:
                if not np.isfinite(prior.logps(row[order])).all():
                    raise ValueError(
                        "Focused point is outside the complete analysis prior."
                    )
                named_values = zip(
                    names,
                    row,
                    strict=True,
                )
                points.append(dict(named_values))
            sources["focused"] = str(combined["focused_sha256"])
            sources["fisher"] = str(combined["fisher_sha256"])
        sources["combined"] = u.sha256_of(archive)
    return (
        info,
        points,
        names,
        row_ids,
        labels,
        sources,
        center,
    )


def plot_cap_distances(path):
    """Draw the saved prediction distances and matching Fisher contours.

    Arguments:
      path = a record of main (fkem_caps_<group>.npz).

    Side effects:
      writes the triangle figure next to the record, with suffix .png.
    """
    import matplotlib
    from shared_test_units.figures import random_models_triangle
    from shared_test_units.plot_style import set_figure_style

    with np.load(path, allow_pickle=False) as data, matplotlib.rc_context():
        set_figure_style()
        names = data["names"].tolist()
        points = []
        for row in data["values"]:
            named_values = zip(
                names,
                row,
                strict=True,
            )
            points.append(dict(named_values))
        named_center = zip(
            names,
            data["center"],
            strict=True,
        )
        random_models_triangle(
            points=points,
            deltas=data["scores"][0],
            fiducial=dict(named_center),
            path=str(path.with_suffix(".png")),
            limit=.2,
            color_ceiling=1.,
            colorbarlabel=r"$\Delta\chi^2$",
            label=f"Roman Fourier – FKEM caps {data['caps'][0]} and {data['caps'][1]}",
            focused=data["groups"] == "focused",
            fisher_panel=json.loads(str(data["fisher_panel"])),
        )


def scan_partition(
    info,  # resolved Cobaya model
    points,  # complete cosmology and nuisance coordinates
    indices,  # input rows assigned to this process
    threads,  # native OpenMP team
    settings=None,  # ordered (radial boost, maximum multipole) pairs
    expected_precision=None,  # optional recorded inverse covariance for exact comparison
):
    """Return paired means, the survey precision and verified native layout.

    Each row is evaluated once through Cobaya (CAMB and the production
    settings), then at every (radial boost, cap) setting with the
    three early-exit tolerances (gg, gs and shear) at 0; CAMB does not
    run again. Three checks follow:
      - the first setting must give the production vector bit for bit,
        but only when it equals the production (radial boost, cap) and
        the production gg and gs early-exit tolerances are 0 (with FKEM
        shear, the shear tolerance too);
      - with Limber shear (adopt_limber_ss: 1), every setting must leave
        the shear block unchanged; FKEM shear (adopt_limber_ss: 0)
        changes with the cap and the radial grid, so this check is
        skipped;
      - the production controls must give back the production vector at
        the end, with either shear projection.

    Arguments:
      info               = resolved Cobaya input of the example.
      points             = list of {name: value} points (all rows).
      indices            = the rows this process evaluates.
      threads            = OpenMP threads of the compiled library.
      settings           = list of (radial boost, cap) pairs; None means
                           the resolved production radial boost and cap,
                           followed by that boost at cap 400.
      expected_precision = inverse covariance the model must reproduce
                           exactly, or None.

    Returns:
      (results, precision, runtime): results = list of (row index, list
      of masked vectors, one per setting); precision = the masked inverse
      covariance, 1485 x 1485 with zero rows at the masked entries;
      runtime = dict of the CAMB and native settings that ran, the block
      sizes, the band centers and the precision's SHA-256.
    """
    ci = _interface(u)
    if settings is None:
        options, _ = checked_controls(info)
        settings = [(options["nonlimber_accuracyboost"], cap)
                    for cap in comparison_caps(info)]
    results = []
    controls = []
    radial_nodes = []
    # Step 1: the model; its runtime settings, precision and data-vector
    # layout must be the expected ones
    with u.make_model(info) as model:
        likelihood = model.likelihood[LIKELIHOOD]
        options, camb = checked_controls(info)
        for name in (*STRUCTURAL_SETTINGS, *NUMERICAL_KEYS):
            if options[name] != getattr(likelihood, name):
                raise ValueError(f"Unexpected runtime value for {name}")
        precision = np.asarray(ci.get_inv_cov_masked())
        if expected_precision is not None:
            np.testing.assert_array_equal(precision, expected_precision)
        sizes = ci.compute_data_vector_3x2pt_fourier_sizes()
        ell = ci.get_binning_fourier_space()
        # The Fourier 3x2pt layout: 36 shear pairs, 55 galaxy-shear pairs
        # and 8 clustering bins, each in 15 bands; the mask keeps 1359 of
        # the 1485 entries (a masked entry has a zero precision row).
        active = precision.diagonal() > 0
        expected_sizes = [
            540,  # cosmic shear
            825,  # galaxy–shear
            120,  # galaxy clustering
        ]
        if (
            expected_sizes != list(sizes)
            or (sum(sizes), sum(sizes)) != precision.shape
            or 1359 != np.count_nonzero(active)
            or 15 != len(ell)
        ):
            raise ValueError(f"Invalid Roman Fourier layout or mask: {sizes}")
        # Step 2, per row: one Cobaya evaluation (CAMB runs), then every
        # setting through the compiled interface alone
        for index in indices:
            u.evaluate_chi2(model, points[index])
            ci.set_omp_threads(n=threads)
            _check_native_threads(ci=ci, expected=threads)
            production = np.asarray(ci.compute_data_vector_masked()).ravel()
            # on the first row only: the CAMB settings that ran
            if not results:
                _, transfers = model.theory["camb.transfers"].get_CAMB_transfers()
                params = transfers.Params
                realized = [
                    float(params.Accuracy.AccuracyBoost),
                    int(params.Transfer.k_per_logint),
                    float(params.Transfer.kmax),
                    float(params.N_eff),
                ]
                np.testing.assert_allclose(
                    realized,
                    [
                        camb["AccuracyBoost"],
                        camb["k_per_logint"],
                        max(camb["kmax"],
                            options["kmax_boltzmann"] * options["accuracyboost"]),
                        camb["nnu"],
                    ],
                    rtol=0,
                    atol=1e-10,
                )
                if options["nonlimber_zmax"] != ci.get_nonlimber_zmax():
                    raise ValueError("Unexpected non-Limber redshift endpoint")
            # no early exit, so every setting runs the full non-Limber range
            ci.init_nonlimber_tolerance(gg_tol=0., gs_tol=0.)
            ci.init_nonlimber_tolerance_ss(ss_tol=0.)
            pair = []
            for radial, cap in settings:
                ci.init_nonlimber_accuracy_boost(nonlimber_boost=float(radial))
                nodes = read_radial_nodes(
                    ci=ci, boost=radial,
                    accuracyboost=options["accuracyboost"],
                    zmax=options["nonlimber_zmax"],
                )
                ci.init_lmax_nonlimber(lmax=cap)
                actual = native_projection_controls(ci)
                expected_controls = (
                    cap,
                    options["nonlimber_lowrank_lmax"],
                    options["nonlimber_lowrank_gg"],
                    options["nonlimber_lowrank_rank"],
                )
                if expected_controls != actual:
                    raise ValueError(f"Unexpected projection controls: {actual}")
                np.testing.assert_array_equal(ci.get_nonlimber_tolerance(), [0., 0.])
                if ci.get_nonlimber_tolerance_ss() != 0.:
                    raise ValueError("Shear early exit remained enabled")
                pair.append(np.asarray(ci.compute_data_vector_masked()).ravel())
                if not results:
                    controls.append(actual)
                    radial_nodes.append(nodes)
            # When the first setting is production, it must reproduce the
            # Cobaya vector; with FKEM shear this check also needs a
            # production shear tolerance of 0.
            # Limber shear does not depend on the cap or the radial grid,
            # so only Limber shear must keep the shear block bit for bit
            # at every setting. FKEM shear (adopt_limber_ss: 0) changes
            # with them, and the full residual then holds shear too.
            if (settings[0] == (options["nonlimber_accuracyboost"],
                                options["lmax_nonlimber"])
                    and options["nonlimber_tolerance_gg"] == 0
                    and options["nonlimber_tolerance_gs"] == 0
                    and (options.get("adopt_limber_ss", 1) or
                         options.get("nonlimber_tolerance_ss", 0.0002) == 0)):
                np.testing.assert_array_equal(pair[0], production)
            if options.get("adopt_limber_ss", 1):
                for vector in pair[1:]:
                    np.testing.assert_array_equal(pair[0][:sizes[0]], vector[:sizes[0]])
            if not np.isfinite(pair).all():
                raise ValueError(f"Nonfinite prediction at row {index}")
            # the likelihood's own controls must give back the production
            # vector bit for bit
            ci.init_nonlimber_accuracy_boost(
                nonlimber_boost=likelihood.nonlimber_accuracyboost,
            )
            ci.init_nonlimber_tolerance(
                gg_tol=likelihood.nonlimber_tolerance_gg,
                gs_tol=likelihood.nonlimber_tolerance_gs,
            )
            ci.init_nonlimber_tolerance_ss(
                ss_tol=float(getattr(likelihood, "nonlimber_tolerance_ss", 0.0002)),
            )
            ci.init_lmax_nonlimber(lmax=likelihood.lmax_nonlimber)
            returned = np.asarray(ci.compute_data_vector_masked()).ravel()
            np.testing.assert_array_equal(returned, production)
            if not results:
                print(
                    f"Partition starting at row {index + 1}: CAMB boost/kper/kmax/Neff "
                    f"{realized}, FKEM/SVD controls {controls}, "
                    f"OpenMP {threads}, BLAS 1, "
                    f"{sum(active)} retained entries; production restored bitwise.",
                    flush=True,
                )
            results.append((index, pair))
            print(f"Completed row {index + 1}/{len(points)}", flush=True)
    runtime = {
        "camb_boost_kper_kmax_neff": realized,
        "native_caps_svd_cap_engine_rank": controls,
        "omp": threads,
        "blas": 1,
        "radial_nodes": radial_nodes,
        "sizes": list(sizes),
        "ell": list(ell),
        "precision_sha256": hashlib.sha256(precision.tobytes()).hexdigest(),
    }
    return (
        results,
        precision,
        runtime,
    )


def read_radial_nodes(
    ci,  # compiled Roman Fourier interface
    boost,  # radial multiplier requested from that interface
    accuracyboost,  # resolved likelihood global boost
    zmax,  # resolved likelihood non-Limber redshift endpoint
):
    """Check the radial grid in structs.h's Ntable after the native setter runs.

    TablePrefix mirrors, in ctypes, the first fields of the C struct
    Ntable (structs.h), in the same order and with the same C types, up
    to the radial grid controls. ctypes.CDLL opens the loaded interface
    again (the loader returns the copy already in memory), and in_dll
    reads the global variable Ntable of that library through the mirror.

    Arguments:
      ci    = the compiled interface.
      boost = the radial boost just passed to init_nonlimber_accuracy_boost.
      accuracyboost, zmax = numerical settings from the resolved YAML.

    Returns:
      NL_Nchi, the number of radial nodes.

    Raises:
      ValueError when NL_Nchi, NL_Nchi_boost or NL_zmax differ from the
      requested values.
    """
    import ctypes as ct

    class TablePrefix(ct.Structure):
        """Field layout through the radial grid controls of the native Ntable."""

        _fields_ = [
            ("random", ct.c_uint64),
            ("LMAX", ct.c_int),
            ("N_a", ct.c_int),
            ("N_k_lin", ct.c_int),
            ("N_k_nlin", ct.c_int),
            ("N_ell", ct.c_int * 2),
            ("Ntheta", ct.c_int),
            ("N_M", ct.c_int * 2),
            ("NL_Nell_block", ct.c_int),
            ("NL_Nchi", ct.c_int),
            ("NL_Nchi_boost", ct.c_double),
            ("NL_zmax", ct.c_double),
        ]

    table = TablePrefix.in_dll(ct.CDLL(ci.__file__), "Ntable")
    # The FFTLog grid starts from 512 nodes (set_nl_nchi in the
    # cosmolike non-Limber interface). Above a product of boosts of 1 it
    # rounds the product up to a power of two m and keeps 511 x m + 1
    # nodes; at or below 1 it keeps ceil(512 x product) nodes.
    # Example: accuracyboost 2 and boost 4 give 2^3 = 8 and 511 x 8 + 1 =
    # 4089 nodes.
    factor = accuracyboost * boost
    if factor > 1:
        expected_nodes = 511 * 2 ** math.ceil(math.log2(factor)) + 1
    else:
        expected_nodes = math.ceil(512 * factor)
    if (
        expected_nodes,
        boost,
        zmax,
    ) != (
        table.NL_Nchi,
        table.NL_Nchi_boost,
        table.NL_zmax,
    ):
        raise ValueError("The native radial grid differs from the requested settings.")
    return table.NL_Nchi


def refine_archive(
    source,  # combined 75-point cap comparison
    output,  # destination directory
    focused,  # use all 25 focused rows, otherwise the worst row of each group
    cap,  # highest comparison multipole
    radial,  # radial boost at the higher caps
    stability_cap,  # intermediate cap tested at the same radial resolution
    dry_run,  # validate inputs without evaluating the model
):
    """Compare higher caps at the same physical points and under the recorded metric.

    Return zero after saving all means and distances. A focused distance at or
    above 0.2 raises after the arrays and figure have been written.

    Arguments:
      source        = the combined 75-point cap comparison (.npz).
      output        = folder of the new record.
      focused       = True: all 25 focused rows at production controls,
                      (radial, stability_cap) and (radial, cap). False:
                      the worst broad and the worst focused row at radial
                      boosts at production and 8 and caps at production,
                      400, 600 and 1000.
      cap           = the highest cap, the reference of the comparison.
      radial        = radial boost at the higher caps.
      stability_cap = intermediate cap at the same radial boost.
      dry_run       = True checks the inputs and prints the plan only.

    Returns:
      0. The record, fkem_focused_cap<cap>_radial<radial>_stability<cap>.npz
      or fkem_cap_extrema.npz, and its figure go to output.
    """
    from itertools import combinations, product

    # Step 1: the settings and the name of the record
    info, center = nmodels_current_info(u=u, example=EXAMPLE)
    options, _ = checked_controls(info)
    source_caps = comparison_caps(info)
    production_boost = options["nonlimber_accuracyboost"]
    digest = u.sha256_of(source)
    if focused:
        if not source_caps[0] < stability_cap < cap:
            raise ValueError("The stability cap must be between the production and refined caps.")
        if production_boost > radial or 1024 < radial * options["accuracyboost"]:
            raise ValueError("The radial boost must be at least production and its grid at most 1024.")
        settings = [
            (production_boost, source_caps[0]),
            (radial, stability_cap),
            (radial, cap),
        ]
        filename = f"fkem_focused_cap{cap}_radial{radial}_stability{stability_cap}.npz"
        output = output / filename
    else:
        caps = tuple(dict.fromkeys((*source_caps, 600, 1000)))
        radial_levels = tuple(dict.fromkeys((production_boost, 8)))
        settings = list(product(radial_levels, caps))
        output = output / "fkem_cap_extrema.npz"
    if source.resolve() == output.resolve():
        raise ValueError("Choose a separate output path for the refinement.")
    # Step 2: the saved rows, which must come from this model and from the
    # pinned broad bank
    with np.load(source, allow_pickle=False) as archived:
        if yaml_load(str(archived["configuration"])) != info:
            raise ValueError("The live model differs from the saved cap comparison.")
        np.testing.assert_array_equal(archived["caps"], source_caps)
        labels = archived["groups"]
        np.testing.assert_array_equal(labels, ["broad"] * 50 + ["focused"] * 25)
        names = archived["names"].tolist()
        ordered_center = [center[name] for name in names]
        np.testing.assert_array_equal(archived["center"], ordered_center)
        sources = json.loads(str(archived["point_sha256"]))
        if sources["broad"] != u.NMODELS_POINT_TABLES[EXAMPLE][1]:
            raise ValueError("The broad point bank differs from the project input.")
        if focused:
            indices = np.flatnonzero(labels == "focused")
        else:
            indices = []
            for group in ("broad", "focused"):
                selected = np.flatnonzero(labels == group)
                group_scores = archived["scores"][0, selected]
                worst = np.argmax(group_scores)
                indices.append(selected[worst])
        rows = archived["values"][indices]
        row_ids = archived["row_ids"][indices]
        anchors = archived["means"][indices]
        metric = archived["precision"]
        labels = labels[indices]
    points = []
    for row in rows:
        named_values = zip(
            names,
            row,
            strict=True,
        )
        points.append(dict(named_values))
    print(f"Source SHA-256 {digest}", flush=True)
    print(f"Row IDs {row_ids.tolist()}, (radial boost, cap) {settings}", flush=True)
    if dry_run:
        return 0
    (
        records,
        precision,
        runtime,
    ) = scan_partition(
        info=info,
        points=points,
        indices=range(len(points)),
        threads=int(os.environ["OMP_NUM_THREADS"]),
        settings=settings,
        expected_precision=metric,
    )
    # Step 3: a setting the source scan also ran at the production radial
    # boost and one of its two caps must give its saved mean bit for bit
    means = np.array([vectors for _, vectors in records])
    for column, setting in enumerate(settings):
        if setting[0] == production_boost and setting[1] in source_caps:
            anchor_column = source_caps.index(setting[1])
            np.testing.assert_array_equal(means[:, column], anchors[:, anchor_column])
    # Step 4: every pair of settings (first < second), each distance split
    # as in main; clustering keeps only the clustering block of delta
    pairs = list(combinations(range(len(settings)), 2))
    scores = []
    for first, second in pairs:
        delta = means[:, first] - means[:, second]
        clustering = delta.copy()
        clustering[:, :sum(runtime["sizes"][:2])] = 0.
        components = paired_bias_distances(
            free_residual=delta,
            zero_residual=clustering,
            precision=precision,
        )
        scores.append(components)
    scores = np.array(scores)
    if not np.isfinite(scores).all() or np.any(0 > scores[:, :3]):
        raise ValueError("Invalid refinement distances.")
    # Step 5: the record and its figure; then every focused row must stay
    # below 0.2 against the reference setting
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        settings=settings,
        pairs=pairs,
        source_sha256=digest,
        source_rows=indices,
        names=names,
        values=rows,
        groups=labels,
        row_ids=row_ids,
        means=means,
        precision_source=source.name,
        precision_sha256=runtime["precision_sha256"],
        scores=scores,
        score_names=[
            "full",
            "gg",
            "gs",
            "cross",
        ],
        runtime=json.dumps(runtime),
        configuration=yaml_dump(info),
    )
    plot_refinement(output)
    print(f"Saved {output}", flush=True)
    if focused:
        reference_distances = []
        for first in (0, 1):
            comparison = pairs.index((first, 2))
            distances = scores[comparison, 0]
            reference_distances.append(distances)
            print(
                f"{settings[first]} versus {settings[2]}: "
                f"{sum(distances < .2)}/25 below 0.2; maximum {max(distances):.2g}",
                flush=True,
            )
        for distances in reference_distances:
            _check_focused_distances(distances=distances, limit=.2)
    return 0


def plot_refinement(path):
    """Plot each saved point's full prediction distance against the finest setting.

    Arguments:
      path = a record of refine_archive.

    Side effects:
      writes the figure next to the record, with suffix .png.

    Raises:
      ValueError when the legend overlaps the panel or the title.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    from shared_test_units.plot_style import set_figure_style

    with np.load(path, allow_pickle=False) as data:
        settings = data["settings"].tolist()
        final = len(settings) - 1
        pairs = data["pairs"].tolist()
        full = data["scores"][:, 0, :]
        distances = []
        for i in range(final):
            comparison = pairs.index([i, final])
            distances.append(full[comparison])
        distances = np.array(distances)
        groups = data["groups"]
    with matplotlib.rc_context():
        set_figure_style()
        fig, ax = plt.subplots(figsize=(max(7, 1.35 * final), 5.2))
        fig.subplots_adjust(
            left=.14,
            right=.97,
            bottom=.18,
            top=.74,
        )
        shifts = {"broad": -.12, "focused": .12}
        styles = {
            "broad": ("o", "#0072B2"),
            "focused": ("D", "#E69F00"),
        }
        for group, style in styles.items():
            marker, color = style
            rows = np.flatnonzero(groups == group)
            if not len(rows):
                continue
            shift = 0.
            if 2 == len(np.unique(groups)):
                shift = shifts[group]
            offsets = np.zeros(1)
            if 1 < len(rows):
                offsets = np.linspace(
                    -.13,
                    .13,
                    len(rows),
                )
            for i, scores in enumerate(distances):
                label = None
                if 0 == i:
                    label = f"{group.capitalize()} ({len(rows)})"
                ax.scatter(
                    i + shift + offsets,
                    scores[rows],
                    label=label,
                    marker=marker,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.35,
                    s=43,
                    zorder=3,
                )
        if 0 < np.min(distances):
            ax.set_yscale("log")
        else:
            ax.set_yscale("symlog", linthresh=1.e-5)
        if np.min(distances) <= .2 <= 1.5 * np.max(distances):
            ax.axhline(
                .2,
                linewidth=1,
                linestyle=":",
                color=".4",
            )
        radial, cap = settings[final]
        ax.set_title(f"Reference: FKEM cap {cap}, radial boost {radial}", fontsize=17)
        tick_labels = [f"{cap} / {radial}" for radial, cap in settings[:-1]]
        ax.set_xticks(range(final), tick_labels)
        ax.set_xlabel("FKEM multipole cap / radial boost", fontsize=15)
        ax.set_ylabel(r"Prediction distance $\Delta\chi^2$", fontsize=16)
        ax.tick_params(axis="both", labelsize=13)
        ax.set_xlim(-.55, final - .45)
        handles, labels = ax.get_legend_handles_labels()
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=15,
            bbox_to_anchor=(.55, .96),
        )
        fig.canvas.draw()
        boundary = legend.get_window_extent()
        overlaps_panel = boundary.overlaps(ax.get_window_extent())
        overlaps_title = boundary.overlaps(ax.title.get_window_extent())
        if overlaps_panel or overlaps_title:
            raise ValueError("The refinement legend overlaps the panel or title.")
        fig.savefig(path.with_suffix(".png"), dpi=180)
        plt.close(fig)


def main():
    """Run one serial or MPI scan and save its common-metric comparisons.

    Returns:
      0 on success, the process exit status. The modes --fourier-cap-scan,
      --refine-focused, --extrema and --redraw return from their own
      branch; the default scan writes fkem_caps_<group>.npz and its figure
      into --output.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute points across MPI ranks.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--focused",
        action="store_true",
        help="Use the 25 Fisher-region points.",
    )
    selection.add_argument(
        "--combined",
        action="store_true",
        help="Use both pinned project banks.",
    )
    selection.add_argument(
        "--points",
        type=Path,
        help="Saved 50 broad + 25 focused input archive.",
    )
    selection.add_argument(
        "--redraw",
        type=Path,
        help="Redraw an existing result without models.",
    )
    parser.add_argument(
        "--contours",
        type=Path,
        help="Conditional ΛCDM contours for --points.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the settings and point bank.",
    )
    parser.add_argument(
        "--fourier-cap-scan",
        action="store_true",
        help="Measure the matched 3x2pt mean at caps 800 through 5000.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TESTS.parent / "chains" / "nonlimber_caps",
    )
    selection.add_argument(
        "--refine-focused",
        type=Path,
        help="Refine 25 focused rows from a combined cap scan.",
    )
    selection.add_argument(
        "--extrema",
        type=Path,
        help="Compare eight settings on the worst prior and focused rows.",
    )
    parser.add_argument(
        "--reference-cap",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--reference-radial",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--stability-cap",
        type=int,
        default=600,
    )
    args = parser.parse_args()
    if args.fourier_cap_scan:
        if args.focused or args.combined or args.points or args.redraw:
            parser.error("--fourier-cap-scan reads both named point banks itself.")
        if args.refine_focused or args.extrema:
            parser.error("The Fourier cap scan cannot combine with legacy refinements.")
        from shared_test_units.fourier_scans import archived_focused_points, run

        u.require_cocoa_environment()
        configure_nmodels_threads(u=u)
        info, points, names, row_ids, groups, sources, center = load_scan_inputs(
            focused=False,
        )
        focused_points, focused_sha = archived_focused_points(
            u=u,
            example=EXAMPLE,
            info=info,
            center=center,
        )
        points.extend(focused_points)
        groups = np.concatenate((groups, np.full(25, "focused")))
        sources["focused"] = focused_sha
        inputs = {
            "project": "roman_fourier",
            "info": info,
            "points": points,
            "groups": groups,
            "sources": sources,
            "likelihood": LIKELIHOOD,
            "engine": 0,
            "sizes": (540, 825, 120),
            "bands": 15,
        }
        return run(
            u=u,
            inputs=inputs,
            output_dir=args.output.resolve(),
            mpi=args.mpi,
            dry_run=args.dry_run,
        )
    return _run_legacy_scan(args, parser)


def _run_legacy_scan(
    args,  # parsed CLI options
    parser,  # parser for mode-specific errors
):
    """Run the FKEM comparison, saved-row refinements, or redraw mode.

    Arguments:
      args   = parsed command-line options.
      parser = parser used to reject incompatible options.

    Returns:
      the process exit status.
    """
    if args.refine_focused or args.extrema:
        if args.mpi or int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
            parser.error("Run the saved-row refinement in one process.")
        u.require_cocoa_environment()
        configure_nmodels_threads(u=u)
        return refine_archive(
            source=args.refine_focused or args.extrema,
            output=args.output,
            focused=bool(args.refine_focused),
            cap=args.reference_cap,
            radial=args.reference_radial,
            stability_cap=args.stability_cap,
            dry_run=args.dry_run,
        )
    # a refinement record has the key "pairs"; a scan record has none
    if args.redraw:
        with np.load(args.redraw, allow_pickle=False) as saved:
            refinement = "pairs" in saved
        if refinement:
            plot_refinement(args.redraw)
        else:
            plot_cap_distances(args.redraw)
        return 0
    if not args.mpi and 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("Pass --mpi to split the points across ranks.")
    comm = None
    rank, size = 0, 1
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank, size = comm.rank, comm.size
    args.output = args.output.resolve()
    if args.points:
        args.points = args.points.resolve()
        if args.points == (args.output / "fkem_caps_combined.npz").resolve():
            parser.error("The output would overwrite the supplied point archive.")
    u.require_cocoa_environment()
    configure_nmodels_threads(u=u)
    (
        info,
        points,
        names,
        row_ids,
        labels,
        sources,
        center,
    ) = load_scan_inputs(
        focused=args.focused,
        archive=args.points,
        both=args.combined,
    )
    fisher_panel = None
    if "focused" in labels:
        from shared_test_units.figures import saved_nmodels_fisher_panel

        contours = args.contours or TESTS / u.EXAMPLES[EXAMPLE]["nmodels_focused_fisher"]
        with contours.open(encoding="utf-8") as stream:
            contour_digest = json.load(stream)["conditional_fisher_sha256"]
        if sources["fisher"] != contour_digest:
            parser.error("Contour and point files must use the same Fisher source.")
        fisher_panel = saved_nmodels_fisher_panel(contours)
        sources["contours"] = u.sha256_of(contours)
    group = labels[0]
    if args.points or args.combined:
        group = "combined"
    if 0 == rank:
        print(f"{len(points)} {group} points, source SHA-256 {sources}", flush=True)
        print(f"Resolved CAMB: {info['theory']['camb']['extra_args']}", flush=True)
        print(f"MCMC native controls: {checked_controls(info)[0]}", flush=True)
        print(f"Comparison caps: {comparison_caps(info)}", flush=True)
    if args.dry_run:
        return 0
    if len(points) < size:
        parser.error("Use at most one MPI rank per point.")
    # rank r takes the rows r, r + size, r + 2 size, ...
    indices = range(
        rank,
        len(points),
        size,
    )
    threads = int(os.environ["OMP_NUM_THREADS"])
    (
        local,
        precision,
        runtime,
    ) = scan_partition(
        info=info,
        points=points,
        indices=indices,
        threads=threads,
    )
    runtime["input_sha256"] = sources
    encoded_info = yaml_dump(info).encode()
    runtime["configuration_sha256"] = hashlib.sha256(encoded_info).hexdigest()
    # gather is a collective call: every rank sends (its rows, runtime);
    # rank 0 receives the list of all of them, the other ranks None. Every
    # rank must report the same runtime (precision digest, grids,
    # settings).
    part = (local, runtime)
    gathered = comm.gather(part, root=0) if comm else [part]
    if 0 != rank:
        return 0
    rows = []
    for predictions, actual in gathered:
        if actual != runtime:
            raise ValueError("MPI ranks used different survey metrics, grids or settings")
        rows.extend(predictions)
    # itemgetter(0) reads the saved point index. Sorting by it restores
    # the original input order after MPI returns the rows in rank order.
    rows.sort(key=itemgetter(0))
    np.testing.assert_array_equal([row[0] for row in rows], np.arange(len(points)))
    # delta = production cap minus cap 400 at every row; clustering = its
    # clustering block alone (the shear and galaxy-shear entries set to 0)
    means = np.array([row[1] for row in rows])
    delta = means[:, 0] - means[:, 1]
    clustering = delta.copy()
    clustering[:, :sum(runtime["sizes"][:2])] = 0.
    # Full difference = clustering + the rest of delta. With Limber shear
    # the rest is galaxy-shear alone (the shear block of delta is zero);
    # with FKEM shear (adopt_limber_ss: 0) it is shear plus galaxy-shear.
    # The score named "gs" is the distance of that rest. Evaluate every
    # term with the same masked inverse covariance and keep the signed
    # cross term.
    scores = paired_bias_distances(
        free_residual=delta,
        zero_residual=clustering,
        precision=precision,
    )
    if not np.isfinite(scores).all() or np.any(0 > scores[:3]):
        raise ValueError("Invalid survey prediction distances.")
    args.output.mkdir(exist_ok=True, parents=True)
    target = args.output / f"fkem_caps_{group}.npz"
    ordered_rows = []
    for point in points:
        ordered_rows.append([point[name] for name in names])
    np.savez_compressed(
        target,
        names=names,
        values=ordered_rows,
        row_ids=row_ids,
        point_sha256=json.dumps(sources),
        groups=labels,
        caps=comparison_caps(info),
        means=means,
        center=[center[n] for n in names],
        fisher_panel=json.dumps(fisher_panel),
        precision=precision,
        scores=scores,
        score_names=[
            "full",
            "gg",
            "gs",
            "cross",
        ],
        configuration=yaml_dump(info),
        runtime=json.dumps(runtime, sort_keys=True),
    )
    plot_cap_distances(target)
    for label in np.unique(labels):
        values = scores[0, labels == label]
        print(
            f"{label}: {sum(values < .2)}/{len(values)} below 0.2; "
            f"maximum {max(values):.2g}"
        )
    print(f"Saved paired FKEM predictions and control readbacks to {target}")
    if "focused" in labels:
        _check_focused_distances(distances=scores[0, labels == "focused"], limit=.2)
    return 0


if "__main__" == __name__:
    sys.exit(main())
