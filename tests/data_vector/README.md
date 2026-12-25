# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests check three things:

- the Roman Fourier-space likelihood (cosmic shear, galaxy–shear and
  galaxy clustering as angular power spectra in multipole bands) reads
  its inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the data vector.

In this guide, "joint 3×2pt" combines cosmic shear, galaxy–shear
and galaxy clustering in one data vector. Joint draws vary the sampled
cosmology and nuisance parameters together, retaining their correlations.

The same test code runs in several CosmoLike projects. The shared
test units README of Cosmolike Core, section "Running a project's
data-vector tests", sorts the tests into four categories (numerical
accuracy, emulators, general checks and sensitivity to physics choices)
and names the pages that explain the shared checks once; its section
"Reading a prediction comparison" defines the prediction distance
$`\Delta\chi^2`$ and its limit, 0.2. This guide records what Roman
Fourier space runs and what it measured, and the commands that differ.

Some checks are advisory: they report their distances and have no pass
limit. The advisory checks are the accuracy checks of
`test_accuracy.py` and the E5 hybrid-emulator comparison. Every other
check asserts its stated condition.

The tests compare against a saved snapshot of the project, the folder
`tests/frozen/`; in this guide, "frozen" means "stored in that
snapshot".

The appendix section [FAQ: What do the survey terms mean?](#terms)
defines the Roman Fourier space bins, probes and likelihoods.

# Table of contents

1. [Running the tests](#run_tests)
    1. [End-to-end run](#end_to_end)
    2. [Numerical selections](#numerical_selections)
    3. [How the run works](#how-the-run-works)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Emulator provider checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [All-settings cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    12. [The non-Limber checks](#nonlimber_checks)
        1. [Cap comparison](#nonlimber_caps)
        2. [Fourier cap scan](#fourier_cap_scan)
        3. [Galaxy clustering with free quadratic bias](#nonlimber_bias)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [Running the FoM checks](#fom_running)

### Common questions

5. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
6. [Appendices about the stored inputs](#appendix_inputs)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)

## Running the tests <a name="run_tests"></a>

Every output of the tests goes below `chains/`, the untracked folder
`projects/roman_fourier/chains/`; this guide writes output paths from
`chains/` on.

To run every pytest check of this folder, run the commands of the
shared test units README of Cosmolike Core, section "Running only the
pytest checks", with `COCOA_PROJECT=roman_fourier`. Some checks run in a child
process: the parent test checks the exit status and the assertions, so
an error message from the C library alone proves nothing.

**Threads.** Most scripts of this project read
`COCOA_TEST_OMP_THREADS` (default 4), which the shared section "Running
a project's data-vector tests" explains. A section of this guide that
needs another count sets both variables in its first step; the commands
of a section without its own thread step use the four threads of the
shared steps.

### Run the end-to-end tests <a name="end_to_end"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the end-to-end tests", with `COCOA_PROJECT=roman_fourier`. The
driver sets `COCOA_TEST_OMP_THREADS` of each step from
`OMP_NUM_THREADS`. The [covariance tests](../covariance/README.md) have
a separate runner. They hold the data-vector derivatives fixed and vary
the covariance.

### What the numerical selections measure <a name="numerical_selections"></a>

The checks use the cosmic shear, 2×2pt and 3×2pt **Fourier band powers**.
They start from the survey's global accuracy boost of 2, power-spectrum
redshift refinement of 2 and non-Limber radial boost of 4. The radial grid
extends to redshift 5. The shear check uses Evaluate 1. The matched
ΛCDM and w₀wₐ MCMC comparison uses examples 2 and 3.

The additional TATT tests use the project's specified alignment amplitudes
for coordinates fixed by the example. A fixed TATT coefficient tests the
model response at that value. It does not measure a forecast marginalized
over that coefficient.

**Which points set the accuracy?** Each probe is scored at 25 focused
points, which set the MCMC setting ($`\Delta\chi^2 < 0.2`$ at every one),
and at 25 broad points, which guide the postprocessing setting; the
2×2pt diagnostic uses the 3×2pt controls with its own masked data
vector. The [numerical runner](run_numerical_accuracy.sh) evaluates every
candidate at the same points. The shared test units README of Cosmolike
Core, sections "Test points and the selection rule" and "Reading a
prediction comparison", explains how the points are drawn and how a scan
selects.

**Table 1.** What each comparison of the numerical selections changes, and the record that holds its result.

| Question | What changes | Where to read the result |
| --- | --- | --- |
| Which observable is sensitive to integration? | One local multiplier changes at a time. Other blocks must keep their original predictions in the block check. | `blocks.json` and `grid_selection.json` |
| Is Limber accurate enough? | Compare Limber with a low-multipole non-Limber calculation for cosmic shear, galaxy clustering and galaxy–shear where present. Only galaxy clustering uses the SVD comparison. | `projection_checks.json` |
| Is the target accurate enough? | Compare the reference prediction with a second, more finely sampled prediction at the same physical point. This measures how much the target itself moved. | `distances.json`, `reference_to_finer` |
| Is the MCMC setting accurate enough? | Compare each candidate with the more finely sampled prediction. Report focused and broad errors separately. | `results.json` and `accuracy.png` |
| What does the improvement cost? | Pair the baseline and candidate on the same MPI rank for each timing point. Measure CosmoLike and CAMB separately. | `table1_paired.md` in the run's `tests/data_vector/survey_accuracy/` folder |
| Which postprocessing setting fixes the broad points? | Refine the native controls with the CAMB options fixed, recording the wavenumber range CosmoLike requests from CAMB; then refine both sets of controls against the same more finely sampled prediction. | `native_postprocessing.json` and `combined_postprocessing.json` |

The [N-random-models check](run_nmodels.sh) uses 25 focused and 50 broad
points. The [quadratic-bias comparison](run_bias_study.sh) checks the
clustering approximation separately. The additional quadratic-bias coordinates come from their own uniform priors. The focused region applies to the original survey coordinates.
The comparison runs for each case with galaxy clustering: 2×2pt and
3×2pt with NLA and with TATT, and w0waCDM 3×2pt. Cosmic shear has no
clustering block, so it has no quadratic-bias comparison. The comparison
reads the committed yamls of `tests/baseline_yamls/`, so the settings
that the run selects later do not change it.

### How the run works <a name="how-the-run-works"></a>

The shared test units README of Cosmolike Core, FAQ "What does the
end-to-end run do?", describes the stages of the run, and its FAQ "How
do I resume a run or repeat a step?" the resume. The numerical records
of a run sit under its `tests/data_vector/survey_accuracy/<probe>/`; the
paired timing files belong to the run and are never read from another
run. The run changes no yaml of the repository: its
`recommended_settings.tsv` lists the selected settings, and users copy
them into their own yamls, or ask an AI assistant to do the transfer.

**The Fisher folders of a run.** Stage 1 keeps two separate Fisher
folders for a case label `<label>` (for example `3x2pt` or
`shear_tatt`) under the run's `survey_fisher/<label>/`:

- `point_reference/`: the joint Fisher forecast that the step
  `survey_draws` writes for every case. The case's point bank,
  `tests/data_vector/survey_accuracy/<label>/points.json`, is drawn
  from it.
- `fom_summary/`: the FoM check of
  [run_fisher_summaries.sh](run_fisher_summaries.sh), only with
  `--with-fisher` and only for `shear`, `shear_tatt`, `3x2pt` and
  `3x2pt_tatt`.

The FoM check fails when the estimated change of a figure of merit (FoM)
on the last step of its accuracy ladder is 1% or more. A failed check
whose folder holds every file (`fisher/fisher.npz`,
`fisher/fom_accuracy.tsv`, `wall_time.txt` and the three files of
`reference/`, none empty) is a test failure:

- `summary.txt` lists it, the later steps still run, and the run ends
  with status 1;
- a resume keeps that folder where it is: it does not move it to
  `incomplete/` and does not compute it again.

On a resume, any other `fom_summary/` folder of an unfinished step, for
example one that misses a file, still moves to
`incomplete/<step>_<YYYYMMDDTHHMMSS>/`, and the step runs again.
Neither case moves or changes `point_reference/`.

**Broad-point warnings.** Three kinds of step compare the reference with
a finer prediction at all 50 points: the grid checks
(`projections_<probe>`), the scores (`accuracy_<probe>`) and the w0wa
native postprocessing (`w0wa_native_post`). The reference is stable at
a point when the two differ by $`\Delta\chi^2 < 0.2`$, strictly below
0.2. When it is unstable at broad points only, rows 25 to 49 counted
from zero:

- the step saves each such row and its $`\Delta\chi^2`$ in
  `broad_warnings/<step>.json` of the run folder and in the probe's
  record (`grid_selection.json`, `results.json` or
  `native_postprocessing.json`);
- it leaves these rows out of the broad selection, goes on and finishes
  with status 0, so `--resume` skips it;
- at the end of the run, the warnings are printed again and the run
  ends with status 1;
- a rerun of the step that finds every broad reference stable removes
  its warning file.

[publish_run.sh](publish_run.sh) refuses such a run until
`--accept-failed STEP` names each step with warnings. Even with the
option, it refuses the run when the warning file of a finished step is
missing or disagrees with the probe record, or when a warning file
belongs to an interrupted step.

A failure at a focused point still stops the step and the run, and so
does a distance that is not a number, is infinite or is negative. A
candidate that fails at a broad point with a stable reference stays a
separate diagnostic of the record.

For cosmic shear, the grid check judges each point on two refinements
that ran on different node counts. When all requested reference
refinements ran on one count, it runs finer ones first. A point fails as
`same_shear_grid` when no such pair exists, and as `unresolved_cutoff`
when a node count is zero: the shear rule then left the cutoffs of the
source distributions unresolved. The shared test units README of
Cosmolike Core, FAQ "Why can a run end with status 1 when its steps
passed?", gives each rule in full.

## The tests <a name="the_tests"></a>

The Roman Fourier forecast uses eight source bins and eight lens bins. Its
joint prediction contains 36 cosmic-shear pairs, 55 galaxy–shear pairs and
eight galaxy auto-correlations, each in 15 multipole bands. The survey mask
keeps 1,359 of the 1,485 entries.

Each standard configuration has four tests: the frozen-reference drift
check and the race-condition check, each with NLA and with TATT
(mechanism: the CosmoLike core README, section "Frozen references and the race check").
The TATT variants set the parameters of Table 2, a weak TATT point: its
tidal amplitudes $`A_2`$ and $`b_{\rm TA}`$ are 0.05, so they check the
tidal second-order terms only weakly. The TATT cases of the accuracy
checks start from that point too, so it stays unchanged.

**Table 2.** The settings of the TATT variants.

| Setting | Value |
| --- | ---: |
| `IA_model` | 1 |
| `roman_A2_1` | 0.05 |
| `roman_BTA_1` | 0.05 |
| `roman_A2_2` | -1.51541 |

The 3×2pt configuration also checks two additional points of the
snapshot, each in a process of its own:

- the strong TATT point ([record](../frozen/strong_tatt_example2.json)),
  the maximum a posteriori point of a DES Y6 cosmic-shear TATT chain,
  converted to the CosmoLike pivot redshift $`z = 0.62`$;
- the higher-order point ([record](../frozen/higher_order_example2.json)),
  with NLA, a nonzero quadratic bias $`b_2`$ and magnification bias in
  the non-Limber galaxy–galaxy lensing; the Fourier-space band powers
  carry no point-mass term.

Each of the two checks passes when its $`\chi^2`$ stays within 0.2 of
the saved value and the prediction distance $`\Delta\chi^2`$ of the
full data vector from its saved copy is below 0.2. The comments of
`tests/cocoa_test_utils.py` give the values of both points and the
pivot conversion.

Each test file groups related calculations. Table 3 lists the configurations and test numbers.

**Table 3.** The pytest numbers of the regression, FAST-PT and EE2 tests, per configuration.

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman Fourier | cosmic shear | 1-4 |
| `test_examples.py` | Roman Fourier | 3×2pt | 5-8 |
| `test_examples.py` | Roman Fourier | 3×2pt, strong TATT point | - |
| `test_examples.py` | Roman Fourier | 3×2pt, higher-order point | - |
| `test_examples.py` | Roman Fourier | 2×2pt | 11-14 |
| `test_matter_power.py` | Roman Fourier | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | Roman Fourier | EE2 race condition | 18 |

The shared test units README of Cosmolike Core, FAQ "What does each
file of a data-vector folder do?", lists the standard files of a
data-vector folder. Of that list, this folder keeps the run scripts,
`test_examples.py`, `test_accuracy.py`, `plot_nmodels_accuracy.py`, `test_matter_power.py`,
`test_fastpt.py`, `test_nonlimber.py`, `nonlimber_settings_scan.py`,
`nonlimber_joint_refinement.py`, `test_nonlimber_endpoint.py`, the two
photo-z files, `test_nz_cache_roundtrip.py`, `test_cache_consistency.py`
and `test_emul2.py`. Table 4 lists the files that run differently or
that this folder adds.

**Table 4.** The files of `tests/data_vector/` that differ from the
shared list or that it does not hold.

| File | What it does |
| --- | --- |
| [test_matter_power.py](test_matter_power.py) | Also compare the C and Python FAST-PT data-vector predictions over the alignment sweep. |
| [test_fastpt.py](test_fastpt.py) | Compare the unprojected C and Python FAST-PT kernels using identical linear-power inputs. |
| [test_nonlimber.py](test_nonlimber.py) | Split the shear and galaxy–shear spectra at a wavenumber cut and check the retained multipole bands, in place of the clustering cut. |
| [nonlimber_settings_scan.py](nonlimber_settings_scan.py) | Compare the production FKEM cap (225 in the class yaml) with cap 400 and run the Fourier cap scan against cap 5000. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E5 emulator comparison. |
| [redshift_grid_scan.py](redshift_grid_scan.py) | Score each `pk_z_refinement` against the 16-fold redshift grid at one point (Table 6). |
| [test_shear_source_endpoint.py](test_shear_source_endpoint.py) | Check the shear integral at the last source sample of bin 8, at broad point 40. |
| [accuracy_run.py](accuracy_run.py) | Bind the survey inputs of the shared MPI accuracy tests to this project. |
| [run_nmodels.sh](run_nmodels.sh) | Compute the reference vectors of the 50 broad and 25 focused draws and run the N-random-models check; stage 4 sources it. |
| [run_bias_study.sh](run_bias_study.sh) | Run the quadratic-bias comparison; stage 2 sources it. |
| [run_fisher_summaries.sh](run_fisher_summaries.sh) | Compute the run's ΛCDM Fisher references and FoM checks for shear and 3×2pt into `survey_fisher/<label>/fom_summary/` ([the Fisher folders of a run](#how-the-run-works)). |
| [test_logp_buffers.py](test_logp_buffers.py) | Check that strided and read-only input arrays give the same masked likelihood, on a small synthetic measurement. |
| [print_fastpt_kernels.py](print_fastpt_kernels.py) | Print matched C and Python FAST-PT spectra at this survey's fiducial point. |
| [apply_selected_settings.py](apply_selected_settings.py) | Write the settings in which a run's working yamls differ from `tests/baseline_yamls/` into a report, or write a reviewed report into the project's yamls. |
| [publish_run.sh](publish_run.sh) | Copy the records, figures and working yamls of a finished end-to-end run into `tests/`; source it by hand after the run. It refuses a run that stopped early, and a run with a failed step or a step with broad-point warnings ([How the run works](#how-the-run-works)) unless `--accept-failed STEP` names that step. |

Run Steps :one: and :two: of the shared test units README of Cosmolike
Core, section "Frozen regression and likelihood checks", with
`COCOA_PROJECT=roman_fourier`: the twelve frozen regression tests for
cosmic shear, 2×2pt and 3×2pt. This project has no independent
likelihood check (`test_native_likelihood.py`), so its Step :three:
does not apply.

### CAMB settings of the checks <a name="camb_baseline"></a>

These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3×2pt), listed in Table 5 as the MCMC settings:

- the frozen configurations;
- the fiducial accuracy checks;
- the N-random-models check, which repeats the accuracy comparison at
  many saved random points of cosmology and nuisance parameters;
- the hybrid-emulator benchmark;
- the default row of the FoM convergence check.

The refined side of the accuracy and N-random-models checks raises
them to `AccuracyBoost: 2`, `k_per_logint: 50` and `kmax: 50` (Mpc⁻¹).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 5.** The CAMB settings of the examples (the MCMC settings).

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

With native boost 2, the effective CAMB cutoff of the MCMC settings is 20 Mpc⁻¹.

Roman Fourier space evaluates the power at single multipole bands. A
fixed-point [redshift-grid scan](figures/redshift_grid_scan.json) holds
CAMB settings, the physical parameters and the covariance fixed, sets
`accuracyboost: 1`, and varies `pk_z_refinement`. Table 6 gives
the prediction distances against the 16-fold grid.

**Table 6.** Distance of each `pk_z_refinement` from the 16-fold redshift grid at the fixed point, with `accuracyboost: 1`.

| Redshift-node multiplier | Joint prediction distance $`\Delta\chi^2`$ |
| ---: | ---: |
| 1 | 0.3766 |
| 2 | 0.03338 |
| 4 | 0.002178 |
| 8 | 0.0000893 |

This fixed-point check
shows why the base grid is insufficient. The MCMC setting of
`accuracyboost: 2` with `pk_z_refinement: 2` gives four times the base
redshift-node density. The grid-only residual at that density is small
at this point. Boost 2 also
refines the convolution tables needed for the
[TATT comparison](#cfastpt_fastpt). The [saved residuals and precision
products](figures/redshift_grid_scan.npz) reproduce every distance in
Table 6.

**Step :one:**: Repeat the scan from the activated Cocoa directory.

```bash
python projects/roman_fourier/tests/data_vector/redshift_grid_scan.py \
  --output projects/roman_fourier/chains/redshift_grid_scan.json
```

The redshift-grid refinement stays at 2, the non-Limber radial boost
stays at 4, and the radial grid ends at redshift 5. The refined joint
prediction changes all numerical settings together. The separate Fisher
check refines selected derivatives with its own
[measured settings](#fom_ladder_results).

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

The shared test units README of Cosmolike Core, section "The CFASTPT vs
FASTPT comparison", describes the sweep on cosmic shear, 3×2pt and
2×2pt and the saved comparison of the FAST-PT grids. Here tests 15, 16
and 17 of `test_matter_power.py` run the sweep on cosmic shear, 3×2pt
and 2×2pt, and the 3×2pt sweep fixes the one-loop bias amplitudes
`roman_B2_*` at zero. The notebook
[COMPARE_CFASTPT_FASTPT.ipynb](../COMPARE_CFASTPT_FASTPT.ipynb) plots the
unprojected spectra of both codes from the same linear power.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

Each entry of Table 7 is the largest prediction distance from CFASTPT
over the 30 TATT points of the saved comparison, with the frozen mask,
at the MCMC CAMB and CosmoLike settings. The refined grids raise
`accuracyboost` of the Python FAST-PT calculation from 2 to 4 and
`internal_accuracyboost` from 1 to 2.

**Table 7.** Largest distance from CFASTPT over the 30 TATT points, at the MCMC CAMB and CosmoLike settings, with the default and the refined FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.11 | 0.081 |
| 3×2pt | 0.14 | 0.12 |
| 2×2pt | 0.0021 | 0.0020 |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

**Figure 1.** CFASTPT against the default and the refined Python
FAST-PT grids: the prediction distance at each of the 30 TATT points,
at the MCMC and at the raised settings.

Table 7 lists the largest distance at the MCMC settings; Figure 1 shows
both the MCMC and the raised numerical settings. Values printed as zero
are shown at $`5\times10^{-7}`$ in Figure 1.

Run the commands of the shared test units README of Cosmolike Core,
section "The CFASTPT vs FASTPT comparison", with
`COCOA_PROJECT=roman_fourier`. This project runs the sweep from
`test_matter_power.py`: take that alternative in Steps :two: and
:three:. Its Step :four: redraws Figure 1.


### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

The shared test units README of Cosmolike Core, section "HMCode2020 and
EuclidEmulator2", describes tests NL1 (cosmic shear) and NL2 (3×2pt),
which compare the three nonlinear prescriptions of Table 8 at the same
ten cosmologies.

**Table 8.** The three nonlinear prescriptions of the comparison.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

Table 9 gives the median and range of each distance over the ten
cosmologies, with the frozen survey mask.

**Table 9.** Distance of each HMCode2020 prediction from the EE2 prediction over the ten cosmologies, with the frozen survey mask: median and range.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 2.6×10² (7.6–500) | 1.2×10³ (2.3×10²–1.7×10³) |
| 3×2pt | 1.2×10³ (1.4×10²–2.5×10³) | 5.3×10³ (1.9×10³–7×10³) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 2.** Distance of gravity-only HMCode2020 and of HMCode2020 with
feedback from EE2, for cosmic shear and 3×2pt, at the ten cosmologies.

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

Run the commands of the shared test units README of Cosmolike Core,
section "HMCode2020 and EuclidEmulator2", with
`COCOA_PROJECT=roman_fourier`; its Step :three: redraws Figure 2.

### The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The shared test units
README of Cosmolike Core, section "The EE2 modification tests", says
what the build changes and when the tests pass; run its commands with
`COCOA_PROJECT=roman_fourier`. Its Step :two: runs the repeatability
check `TestEE2Race`, and its Step :four: redraws Figure 3.

Cocoa returned identical boost arrays at 1, 4 and 8 OpenMP threads. On
the likelihood's grid of 441 redshifts by 1,750 wavenumbers, the boost
differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference. In Figure 3, the color gives the shear prediction
distance Δχ², computed after the projection with the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 3.** The shear prediction distance of the Cocoa EE2 build from
the original EE2 at ten cosmologies.

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Emulator provider checks (`test_emul2.py`) <a name="advisory_checks"></a>

The three EMUL2 Evaluate examples and the three MCMC examples have
runtime checks of their providers, the Cobaya theory blocks that supply
each quantity.

Step :two: of the shared test units README of Cosmolike Core, section
"Running the hybrid-emulator comparison", runs the six checks with
`COCOA_PROJECT=roman_fourier`; this project's `test_emul2.py` holds
only the provider check of its selector.

**Read a provider result.** The shear evaluation printed `emulmps` for
the matter power, `emulbaosn` for the distances and `emulrdrag` for the
sound horizon at the drag epoch. The request for $`\sigma_8(z=0)`$
returned 0.8175. The compiled interface reported two OpenMP threads
after construction and after both evaluations, as configured for the
test.

These checks test which theory supplies each quantity.
[E5](#hybrid-emulator-accuracy-test) measures the prediction distance
from a separate CAMB model.

### Scale-cut diagnostics (`test_nonlimber.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear and galaxy–shear?**
The shared test units README of Cosmolike Core, section "Scale-cut
diagnostics", defines the UV-fraction cut of clustering. Roman Fourier
applies it to the shear and galaxy–shear band powers instead: it splits
each spectrum at $`k_{\rm max}/D(z)`$ and, for each redshift pair, keeps
consecutive low-multipole bands until the fraction
$`|C_{\rm UV}|/(|C_{\rm IR}|+|C_{\rm UV}|)`$ reaches 5%.

Run Step :one: of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", and the steps of its part "Run the
Fourier cut", with `COCOA_PROJECT=roman_fourier`: the four Fourier checks,
then Figure 4 and its redraw from the saved arrays. The other steps
of that section do not apply.

![Highest retained Fourier band across shear and galaxy–shear redshift pairs at each scale cut](figures/fourier_scale_cuts/fourier_scale_cuts.png)

**Figure 4.** The highest retained Fourier band of shear and
galaxy–shear at each scale cut: the median over redshift pairs and
their full range.

Each step of Figure 4 gives the highest retained center among 20 Fourier bands. Zero
means that no band survives. The line marks the median across redshift
pairs and shading spans their full range. The final $`50\,h\,\mathrm{Mpc}^{-1}`$
endpoint is tested separately and saved in the arrays. Both plotting
commands also write a PDF. [Shear grid](figures/fourier_scale_cuts/fourier_ss.npz) ·
[Galaxy–shear Limber grid](figures/fourier_scale_cuts/fourier_gs_limber.npz) ·
[Galaxy–shear FKEM grid](figures/fourier_scale_cuts/fourier_gs_fkem.npz).


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

The shared test units README of Cosmolike Core, section "Native
integration accuracy", explains the check.

**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused draws of cosmology and nuisance parameters.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks),
   which change the CAMB and native grids one control at a time and then
   all together.
3. [Test the accepted settings at 75 saved points](#nmodels_check), which
   measures the combined error away from the fiducial.

The check runs on six likelihoods: cosmic shear ($`C_\ell^{ss}`$), 2×2pt
($`C_\ell^{gs}`$ and $`C_\ell^{gg}`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. The configurations keep the frozen survey and
intrinsic-alignment inputs. They use the MCMC CAMB settings
(`AccuracyBoost`/`k_per_logint`/`kmax` = 1.05/10/10, HMCode2020 and
$`N_{\rm eff}=3.046`$). They read the FKEM cap and the early-exit
tolerances from each likelihood class.

Table 10 gives the node counts at the global integration level 0.

**Table 10.** The number of integration nodes of each observable at
`integration_accuracy: 0`.

| Observable | Nodes at level 0 |
| --- | ---: |
| Cosmic shear | 96 |
| Galaxy–galaxy lensing | 64 |
| Galaxy clustering | 128 |

Table 11 gives the per-observable keys.

**Table 11.** The integration keys of the native check, with their
MCMC, postprocessing and reference values. The postprocessing setting is
written L7(3, 3, 3): level 7 with the three local multipliers at 3.

| Observable | Key | MCMC setting | Postprocessing | Reference |
| --- | --- | ---: | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** | **7** |
| Cosmic shear $`C_\ell^{ss}`$ | `integration_accuracy_ss` | 1 | 3 | 2 |
| Galaxy–galaxy lensing $`C_\ell^{gs}`$ | `integration_accuracy_gs` | 1 | 3 | 2 |
| Galaxy clustering $`C_\ell^{gg}`$ | `integration_accuracy_gg` | 1 | 3 | 2 |

The reference uses level 7 with local multipliers of 2, with 16384
nodes per integral. A finer setting, level 7 with multipliers of 4,
checks separately that this reference is stable.

Level 1 gives 128 nodes for shear and galaxy–shear and 256 for
clustering. Level 3 gives 512, 512 and 1024. The FKEM radial boost
controls a separate grid.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The MCMC settings must give $`\Delta\chi^2<0.2`$ at every focused
point. For each probe, the points are full rows (every sampled
parameter) of the bounded NLA Fisher draws. Full rows keep the
correlations among the sampled cosmology and nuisance parameters.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

Each NLA Fisher forecast supplies 25 focused CPL draws. They vary all
25 sampled cosmological and nuisance parameters for shear, or all 33
for 3×2pt, and keep the correlations of the forecast. The TATT test
evaluates the same points with its three extra alignment parameters
fixed at the values the TATT variants set (the section
[The tests](#the_tests)). It therefore tests the response
for that choice. The contours come from the NLA forecast.

All 25 points pass the $`\Delta\chi^2<0.2`$ requirement in each of the four
checks. The largest distances are $`7.7\times10^{-4}`$ for both shear models
and $`1.5\times10^{-3}`$ for both joint models. The per-draw tables retain
the original Fisher row identifiers.
[Shear NLA](figures/focused_shear_nla.txt) · [Shear TATT](figures/focused_shear_tatt.txt) · [Joint NLA](figures/focused_3x2pt_nla.txt) · [Joint TATT](figures/focused_3x2pt_tatt.txt).

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check takes ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check). Here $`A_s`$ is the
primordial amplitude, $`b_i`$ the linear bias of lens bin $`i`$, and
"fid" marks the fiducial value.

- Five points maximize $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$
  over the eight lens bins.
- Five points maximize the redshift slope of the alignment amplitude,
  `roman_A1_2`.

The check evaluates each point for cosmic shear, 2×2pt and 3×2pt, with
NLA and with TATT. A warm-up evaluation at the fiducial fills the caches before
the ten measurements.

One of the ten points, whose level-7 reference changed under
refinement, stays in every raw table and timing measurement, but the
accuracy maxima and the candidate selection leave it out. The accepted
sample therefore contains nine points. The check makes no extra
refinement for that point alone.

#### Refinement for postprocessing <a name="native_integration_results"></a>

The measured distances at the demanding points identify candidates for
postprocessing. A failure in the broad prior alone does not show that the
MCMC settings must change.

For 2×2pt, level 0 with both galaxy multipliers doubled gives a
largest distance of 0.0069 over the eligible points and the two
alignment models. Level 1 with unit multipliers also passes for 2×2pt.
Neither choice passes the shear or 3×2pt broad points.

In the upper panel of Figure 5, each marker is the **largest error among the nine
eligible broad-prior stress points**. The error is relative to level 7
with local multipliers of 2. A marker above the dashed $`\Delta\chi^2=0.2`$ line
means that at least one point fails, not that every point fails. These
stress points are separate from the focused MCMC checks.

**Conclusion.** Among the 17 measured candidates, the postprocessing
setting of Table 11 is the only setting that passes all six likelihoods
at all nine eligible points. Its largest distance is
Δχ² = 0.0115. Its native evaluation time, summed over the six
likelihoods, is 20.1% above that of the level-7 (2, 2, 2) reference.

The gray band of Figure 5 marks the **native integration settings
selected for postprocessing**, L7(3, 3, 3). These settings pass the nine
eligible points in all six likelihoods, with CAMB and the other
likelihood settings fixed. They pass against both the level-7 (2, 2, 2)
and the finer (4, 4, 4) references. The point with the unstable
reference stays in the raw tables but outside the selection. The tested
points do not cover the full prior.

Level 3 still has a largest eligible distance of 51.3 for joint TATT.
The separate 25 focused points pass all four shear and joint checks
(the section [Cosmologies and nuisance parameters](#native_integration_points)). This result
supports the MCMC settings inside that tested region. At the broad
point with the largest MCMC distance, L7(3, 3, 3) alone fails the [all-settings cost diagnostic](#accuracy_cost).
Raising the other controls makes it pass.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman Fourier: 17 native settings, worst errors over nine eligible broad-prior points, and runtime relative to level 7 with local multipliers of 2; the point with the unstable reference is measured but excluded from accuracy selection">

**Figure 5.** Native integration accuracy and CosmoLike time of the 17
candidate settings in the six likelihoods at the nine eligible broad
stress points; the gray band marks the postprocessing setting.

The lower panel of Figure 5 shows the change, in percent, of the mean CosmoLike
evaluation time relative to the level-7 (2, 2, 2) reference of the same
likelihood. Zero means equal time; negative values mean a shorter
evaluation time.

[Six-family maxima and timings](figures/native_integration_selection.txt) ·
[Joint TATT values at each cosmology](figures/native_integration_3x2pt_tatt.txt).

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings. The shared test units README of
> Cosmolike Core, FAQ "How much RAM should I allow for a data-vector
> run?", explains the estimate, and the appendix section
> [FAQ: How do I run the tests on a cluster?](#memory_estimate) says how
> to run it for this project's eight lens bins.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The broad-prior timing comparison uses eight
OpenMP threads and one BLAS thread.

**Step :one:**: Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the MCMC settings at the focused points of the four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:**: Measure the targeted tail errors and native costs.

```bash
COCOA_TEST_NATIVE_SCAN=1 python -m pytest -s -v \
  projects/roman_fourier/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

Without `COCOA_TEST_NATIVE_SCAN=1`, pytest skips this hours-long scan.

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `chains/native_integration`.

**Step :four:**: Redraw the broad-prior figure from the selection table
of Step :three:.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py --redraw-native projects/roman_fourier/chains/native_integration
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
[native check](#native_integration_accuracy). They read the frozen
configuration, report the distance of each change of numerical
settings from the MCMC prediction at the frozen fiducial, and do not
change the project settings. There are two kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT.

The combined checks use the values of Table 12. The CosmoLike
core README, section "Accuracy checks", explains each setting.

<a name="accuracy_raised_settings"></a>

**Table 12.** The raised values of the combined accuracy checks.

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

Table 13 gives the prediction distances at the fiducial when all
settings are refined together, with the survey precision of the rows
kept by the mask.

**Table 13.** Distance of the prediction with every setting raised from the MCMC prediction, at the fiducial.

| Data vector | NLA $`\Delta\chi^2`$ | TATT $`\Delta\chi^2`$ |
|---|---:|---:|
| Cosmic shear | $`2.4\times10^{-4}`$ | $`2.4\times10^{-4}`$ |
| Galaxy clustering and galaxy–shear | $`4.3\times10^{-3}`$ | $`4.3\times10^{-3}`$ |
| Joint shear, galaxy–shear and clustering | $`4.5\times10^{-3}`$ | $`4.5\times10^{-3}`$ |

Every one-setting change at this fiducial gives a smaller distance than 0.2.
The largest displacement, $`5.1\times10^{-3}`$, occurs at native boost 5.
The separate [failure diagnostic](#accuracy_diagnosis) uses a broad-prior
point and measures the residual against a common refined prediction.

The quick fiducial checks of the shared test units README of
Cosmolike Core, section "Running the N-random-models check", run these
checks and the accepted range of `integration_accuracy`, with
`COCOA_PROJECT=roman_fourier`.

#### All-settings cost diagnostic <a name="accuracy_cost"></a>

<a name="accuracy_diagnosis"></a>The diagnostic examines one broad point:
the broad draw with the largest MCMC distance in the
[combined numerical-accuracy check](#nmodels_results),
$`\Delta\chi^2=2.6\times10^3`$. Inspect the selected settings before
timing.

Run Steps :one: to :three: of the shared test units README of
Cosmolike Core, section "Running the N-random-models check", part
"Run the postprocessing search", with `COCOA_PROJECT=roman_fourier` and
`--seed 186` in place of `--cost-point largest`: this project's
`diagnose` names its point with `--seed`. Its Step :four: does not
apply. Use Bash in the main `cocoa/Cocoa/` directory with Cocoa
activated (`source start_cocoa.sh`).

**Step :one:**: Redraw Figure 6 from the saved scores and timings of
the search.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_fourier/chains/accuracy_cost_refined
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman Fourier broad point with the largest MCMC distance: prediction distances against high-controls level 10 local ×4, checked against local ×8, with relative full and CosmoLike costs for 30 measured configurations">

**Figure 6.** The all-settings cost diagnostic at the broad point with
the largest MCMC distance: the prediction distance of each setting from
the local ×4 and ×8 references, and its full and CosmoLike time
relative to the local ×4 reference.

The level-10 local ×4 reference has 32,768 nodes per native integral.
It differs from the local ×8 result by $`\Delta\chi^2=0.0620`$. This
reference for the broad tail is separate from the
[75-point accuracy baseline](#nmodels_check), which keeps its own
settings.

Only the **native L7(3, 3, 3) setting with the other controls raised**
passes the 0.2 target against both references, with
$`\Delta\chi^2=0.00300`$ and 0.03786. Its measured full and CosmoLike
times are 0.9% and 20.6% lower than those of the local ×4 reference.
With the other settings at MCMC values, native L7(3, 3, 3) gives
$`\Delta\chi^2=2067`$. The MCMC baseline gives 2541. The high-controls
local ×1 case lies on opposite sides of the limit against ×4 (0.2030)
and ×8 (0.0407), so Figure 6 counts it as failing.

In Figure 6, red crosses fail the 0.2 limit against at least one of
the two references, and blue circles pass. The gray reference has zero
distance by definition.

The two time panels have different
denominators: the full time relative to the full time of the reference,
and the CosmoLike time relative to the CosmoLike time of the reference.
The two percentages therefore cannot be subtracted from each other. Each timing in the linked record is a mean over ten different
cosmology and nuisance points after a warm-up, with four OpenMP threads
and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz).

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

The diagnostic needs a configured Roman Fourier Gaussian likelihood
with a CAMB model. It needs a YAML file that gives the value of every
sampled parameter at the target point. It also needs one more row with
different cosmologies and nuisance values inside the priors of that
model. For a runnable CPL example (dark energy with an equation of
state linear in the scale factor), take the first saved broad draw.
These steps use five OpenMP threads and one BLAS thread, as the search does.

**Step :one:**: Write the first saved broad draw as the target point.

```bash
python - <<'PYPOINT'
from pathlib import Path
import numpy as np
import yaml

bank = Path("projects/roman_fourier/tests/fisher_reference/3x2pt")
row = np.genfromtxt(bank / "prior_25_joint.txt", names=True)[0]
point = {key: float(row[key]) for key in row.dtype.names}
target = Path("projects/roman_fourier/chains/accuracy_diagnostic/cpl_point.yaml")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(point))
PYPOINT
```

**Step :two:**: Copy the header line and the first focused row,
which sets the timing point.

```bash
head -n 2 projects/roman_fourier/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > projects/roman_fourier/chains/accuracy_diagnostic/cpl_timing.txt
```

**Step :three:**: Print the resolved configuration, priors, coordinates
and candidate settings without evaluating models.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_fourier/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point projects/roman_fourier/chains/accuracy_diagnostic/cpl_point.yaml \
  --timing-points projects/roman_fourier/chains/accuracy_diagnostic/cpl_timing.txt \
  --native-selection projects/roman_fourier/tests/data_vector/figures/native_integration_selection.txt --dry-run
```

**Step :four:**: Run the measurements.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_fourier/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point projects/roman_fourier/chains/accuracy_diagnostic/cpl_point.yaml \
  --timing-points projects/roman_fourier/chains/accuracy_diagnostic/cpl_timing.txt \
  --native-selection projects/roman_fourier/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/roman_fourier/chains/accuracy_diagnostic/cpl_base
```

**Step :five:**: Check the finer broad-tail reference, with the same
input files and the saved base record.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_fourier/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point projects/roman_fourier/chains/accuracy_diagnostic/cpl_point.yaml \
  --timing-points projects/roman_fourier/chains/accuracy_diagnostic/cpl_timing.txt \
  --refine-from projects/roman_fourier/chains/accuracy_diagnostic/cpl_base \
  --native-selection projects/roman_fourier/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/roman_fourier/chains/accuracy_diagnostic/cpl_refined
```

The command checks the saved input hashes and tests the native setting
selected for this survey again at the supplied point. For another
dark-energy model in the code, supply its own YAML and both sets of
coordinates. Check that its refined reference has converged. The
frozen ΛCDM scores and the emulator training range apply only to the
physics and parameters they were made for.

</details>

### The N-random-models check <a name="nmodels_check"></a>

The shared test units README of Cosmolike Core, section "The
N-random-models check", explains the check.

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. The MCMC settings come from the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml) and the overrides and CAMB
   settings of the [Evaluate YAML](../../EXAMPLE_EVALUATE2.yaml): the
   [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline).
2. The 75-point check resolves that Evaluate YAML with the class
   defaults. Run on its own, it reads the project's
   [Evaluate YAML](../../EXAMPLE_EVALUATE2.yaml); in a run of
   `run_end_to_end.sh`, it reads the run's working copy of that YAML,
   which holds the settings that Stage 2 of the run selected.
   Its refined prediction uses the [raised settings table](#accuracy_raised_settings),
   set in [the project test settings](../cocoa_test_utils.py)
   and the shared high-accuracy CAMB settings. Keep these aligned with the table.
3. Run the command below. Check its printed MCMC settings for CosmoLike,
   CAMB boost and requested/effective transfer limits (10/20 Mpc⁻¹). The
   reference generator prints the refined controls (50/120 Mpc⁻¹). The
   focused test checks the resolved baseline and refined configurations,
   input coordinates, archive hashes and masked precision. A mismatch
   requires inspecting the changed input before regenerating references.

The 75 input points are 50 broad draws and 25 joint Fisher draws
inside the 95% region of the 31-parameter ΛCDM model. The native
integration and emulator checks use their own sets of points.
[Original 50 inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Run Steps :one: and :two: of the shared test units README of Cosmolike
Core, section "Running the N-random-models check", with
`COCOA_PROJECT=roman_fourier`. The section
[All-settings cost diagnostic](#accuracy_cost) runs its postprocessing
search with `--seed`.

#### How the points are drawn <a name="nmodels_draw"></a>

The 50 points were first drawn with seeds 137–186. The
[table](../nmodels_points_example2.npz) keeps the 38 rows that satisfy
the priors in their positions and redraws the other 12. For each row,
it records both seeds, the row index in the first draw, and the Git
revision and SHA-256 checksum of the first archive. The loader checks
the table checksum and all scalar and joint priors. Each draw satisfies
the galaxy-amplitude cut in all eight bins.

The [25 focused draws](../nmodels_focused_example2.npz) come from the
33-parameter joint CPL Fisher matrix with $`w_0=-1, w_a=0`$ fixed. They
vary the remaining 31 parameters together, inside the joint 95% Fisher
ellipsoid and the model priors.

**Step :one:**: Check the coordinates with the saved precision matrix
and random seed.

```bash
python projects/roman_fourier/tests/check_frozen_inputs.py --replay-focused-draws example2
```

These 75 draws test the joint ΛCDM example. The hybrid-emulator CPL
comparison varies both dark-energy parameters.

#### The N-random-models figure <a name="nmodels_figure"></a>

Circles denote broad draws and triangles denote joint Fisher draws. The amplitude axis shows
the largest $`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the eight lens bins.
The dashed line marks $`\Delta\chi^2=0.2`$. Colors saturate at 1. The upper-middle panel overlays the 68% and 95% marginalized contours
in $`\Omega_m`$ and $`10^9 A_s`$. Selection in 31 dimensions allows a point
outside a two-dimensional 95% contour. The upper-right panel shows the
same contours on tighter axes.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

**Step :one:**: From the activated `Cocoa/` directory, redraw the
published figure from its saved measurements into a new output path.

```bash
python projects/roman_fourier/tests/data_vector/plot_nmodels_accuracy.py --example example2 \
  --output projects/roman_fourier/chains/plot_nmodels/nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

All 25 focused models have $`\Delta\chi^2<0.2`$. Their median is
$`5.3\times10^{-3}`$ and their largest distance is $`7.4\times10^{-3}`$.
Among the 50 broad models, 36 meet the same target. The broad median is
$`6.6\times10^{-2}`$ and the largest distance is $`2.6\times10^3`$.

![Combined numerical accuracy at 50 broad and 25 joint Fisher-focused cosmologies](figures/accuracy_nmodels75_example2_seed137.png)

**Figure 7.** The combined numerical accuracy of the MCMC setting at the
50 broad (circles) and the 25 joint Fisher-focused (triangles)
cosmologies, with the conditional ΛCDM Fisher contours.

Read the [75 distances](figures/accuracy_nmodels75_example2_seed137.txt),
and use the [single-setting diagnostic](#accuracy_diagnosis) to inspect a
broad draw.
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Baryonic feedback checks <a name="baryon_checks"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Baryonic feedback checks", with `COCOA_PROJECT=roman_fourier`. This
project has no external suppression-table check, so its Step :three:
runs the drift tests only.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

The shared test units README of Cosmolike Core, section "The photo-z
convention checks", explains the conventions and the check; Table 14
lists those of this project.

**Table 14.** The photo-z conventions of the check: the default and each alternative tested.

| Setting | Roman Fourier space default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

Table 15 gives the distance of each alternative from the default.

**Table 15.** Distance of each photo-z convention from the default at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 3.41\times10^{-5}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 9.07\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 2.77\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 3.3`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with `COCOA_PROJECT=roman_fourier`. Its
Step :three: draws Figures 8 and 9, and its Step :four: runs the
redshift-table state check.

The fractional change divides by the default band power. Near a zero
crossing of the band power, a large ratio can come from a small absolute
difference.

![Roman Fourier shear band-power change when redshifts are read as sample points, half a cell lower than the default](photoz_zmid_dcl.png)

**Figure 8.** Fractional change of the shear band powers when the n(z)
redshifts are read as sample points (`Z_MID`), half a cell lower than
the default.

![Roman Fourier shear band-power changes for alternative redshift interpolation schemes](photoz_interp_dcl.png)

**Figure 9.** Fractional change of the shear band powers with linear and
Steffen n(z) interpolation instead of cubic splines.

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

The shared section "The photo-z convention checks" describes this
check; its Step :four: runs it.

### The non-Limber checks <a name="nonlimber_checks"></a>

The shared test units README of Cosmolike Core, section "The non-Limber
checks", explains the projections, FKEM and the low-rank engine. For
each switch of Table 16, `1` uses Limber at every multipole and `0`
uses FKEM below the multipole cap `lmax_nonlimber`.

**Table 16.** The projection settings of the non-Limber checks and their values in this project.

| Observable | Setting | Roman Fourier space default |
| --- | --- | --- |
| Cosmic shear | `adopt_limber_ss` | `0` |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `4` |
| Radial grid end (redshift) | `nonlimber_zmax` | `5.0` |

The cosmic-shear and 3×2pt likelihood yamls set `adopt_limber_ss: 0`,
so cosmic shear also uses FKEM below the cap. The galaxy–galaxy lensing
and clustering switches are `0` in this project, because the Limber errors
measured below are above the $`\Delta\chi^2 < 0.2`$ target. At the
frozen 3×2pt fiducial, replacing FKEM with Limber at every multipole,
for one probe at a time, gives these prediction distances:

- Galaxy–shear: $`\Delta\chi^2=1.24`$, which the test requires within
  5%.
- Galaxy clustering: $`\Delta\chi^2=3.48`$, which the test requires
  within 5%.

The low-rank check switches the frozen 3×2pt NLA point from FKEM (cap 225) to rank-5
SVD (clustering cap 150), then back to FKEM.

**Running the fiducial non-Limber checks.** Run Steps :one: to :four:
of the shared test units README of Cosmolike Core, section "Running the
non-Limber checks", with `COCOA_PROJECT=roman_fourier`: the projection
comparisons, the low-rank switch and the endpoint check of the section
[The non-Limber radial grid](#nonlimber_grid).

This project runs the quadratic-bias study of that section with its own cap and MPI ranks
(the section [Galaxy clustering with free quadratic bias](#nonlimber_bias)).
Its radial grid density and transition scans are not part of this
project's tests; the cap scans below take their place. The end-to-end
run adds the joint refinement of the shared section "The non-Limber to
Limber transition".

The distance, Δχ² = 0.026, reproduces the saved value within the
test margin. [Saved fiducial comparison](figures/nonlimber_lowrank_fiducial.json)
It tests that pair of configurations. Figure 10, cap 225
against cap 400, uses FKEM in both calculations.

The caps of the joint refinement follow the `lmax_nonlimber` that the
end-to-end run selected:

- below 400, its reference uses `lmax_nonlimber: 400`, and it compares
  the selected cap with caps 400, 500 and 600;
- from 400 to 799, its reference uses `lmax_nonlimber: 800`, and it
  compares the selected cap with caps 800, 900 and 1000;
- at 800 or above, the joint refinement fails, because it has no
  verified reference above cap 800.

#### Cap comparison <a name="nonlimber_caps"></a>

Cosmic shear, galaxy clustering and galaxy–shear use FKEM below the
shared multipole cap and Limber above it, so moving the cap can change
all three observables. With `adopt_limber_ss: 1`, cosmic shear uses
Limber at every multipole, and the comparison then requires the shear
block to stay the same bit for bit. The cap comparison evaluates CAMB once per model, compares
the production cap with cap 400 at the same point, and then restores the
starting prediction bit for bit.

The production cap, its radial boost and the other numerical controls
come from the 3×2pt Evaluate YAML, as in the
[Fourier cap scan](#fourier_cap_scan). The class yaml sets cap 225 and
radial boost 4, the settings of the saved results below. The saved
results compute cosmic shear with Limber, so their shear block is the
same at both caps.

**Step :one:**: Compare both caps on the 50 broad and the 25 focused Fisher-region models.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --combined --output projects/roman_fourier/chains/nonlimber_caps
```

The output records the paired survey predictions, the masked inverse covariance,
the sampled coordinates and both sets of controls. For a full difference $`d`$,
write $`d=g+s`$, where $`g`$ contains only clustering and $`s`$ the other
entries: galaxy–shear, and cosmic shear when it uses FKEM.
The total is $`g^T C^{-1}g+s^T C^{-1}s+2g^T C^{-1}s`$.
The signed cross term matters even when one galaxy observable dominates.
The target is $`\Delta\chi^2<0.2`$ at each focused point. Cap 400 is a finite
comparison setting, so a small difference alone does not establish convergence
at higher multipoles.

**Step :two:**: Redraw the cap comparison from its saved predictions and contours.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --redraw projects/roman_fourier/chains/nonlimber_caps/fkem_caps_combined.npz
```

![FKEM cap 225 versus cap 400 on 50 prior draws and 25 conditional Fisher draws](figures/fkem_caps_combined.png)

**Figure 10.** FKEM cap 225 against cap 400 at the 50 prior draws and
the 25 conditional Fisher draws, with the Fisher contours.

All 25 focused draws satisfy the $`\Delta\chi^2<0.2`$ criterion. The largest
distance is 0.023. Among the 50 broad draws, 21 satisfy it and the median
is 0.45. The largest distance, $`4.4\times10^2`$, comes almost
entirely from galaxy–shear. The clustering contribution is 0.17 and the
signed cross term is 0.081. The horizontal lines mark 0.2 and the colors
saturate at 1. The contours show the marginalized 68% and 95% regions
of the same fixed-dark-energy forecast used to draw the focused points.
[Paired predictions, parameters and inverse covariance](figures/fkem_caps_combined.npz).

**Step :three:**: Check a higher reference on the same 25 focused points.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --refine-focused projects/roman_fourier/tests/data_vector/figures/fkem_caps_combined.npz \
  --reference-cap 1000 --reference-radial 8 --stability-cap 600 \
  --output projects/roman_fourier/chains/nonlimber_caps_followup
```

![All 25 Fisher-focused rows compared with cap 1000 and radial boost 8](figures/fkem_focused_cap1000_radial8_stability600.png)

**Figure 11.** The 25 Fisher-focused rows: cap 225 at radial boost 4,
and cap 600 at radial boost 8, against cap 1000 at radial boost 8.

Cap 225 at radial boost 4 gives a maximum $`\Delta\chi^2=0.025`$ against
cap 1000 at radial boost 8. At fixed boost 8, changing cap 600 to 1000
gives at most $`0.00087`$. All 25 focused rows pass both comparisons. The
target 0.2 lies above the plotted range.
[Focused predictions and scores](figures/fkem_focused_cap1000_radial8_stability600.npz).

**Step :four:**: Revisit the largest 225–400 differences within each group.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --extrema projects/roman_fourier/tests/data_vector/figures/fkem_caps_combined.npz \
  --output projects/roman_fourier/chains/nonlimber_caps_followup
```

![One broad and one focused extremum at seven settings, relative to cap 1000 and radial boost 8](figures/fkem_cap_extrema.png)

**Figure 12.** The broad and the focused point with the largest cap
225–400 difference at seven settings, relative to cap 1000 at radial
boost 8.

In Figure 12, circles show the broad point and diamonds the focused
point with the largest cap 225–400 difference. The dotted line marks Δχ² = 0.2. At this broad point, even
the change from cap 600 to cap 1000 is 20 at boost 4 and 31 at boost
8. Almost all of it is in galaxy–shear. At cap 1000, the change from boost 4
to boost 8 is 5.2. Cap 1000 at boost 8 is the highest tested
reference. The accuracy of postprocessing at this broad point is
therefore not known.
[Predictions](figures/fkem_cap_extrema.npz) · [All cap and radial-grid contrasts](figures/fkem_cap_extrema.json).

**Step :five:**: Redraw either follow-up by passing its saved array to the same command.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py \
  --redraw projects/roman_fourier/chains/nonlimber_caps_followup/fkem_focused_cap1000_radial8_stability600.npz
```

For the two extreme points, use
`chains/nonlimber_caps_followup/fkem_cap_extrema.npz`.

#### Fourier cap scan <a name="fourier_cap_scan"></a>

The [separate Fourier cap scan](nonlimber_settings_scan.py) compares the
ordinary 3×2pt FKEM prediction with caps 800, 1200, …, 4800 against an
independent cap-5000 reference. It also scores the production setting. The
50 broad and 25 focused ΛCDM rows come from the checksum-pinned
[`nmodels_points_example2.npz`](../nmodels_points_example2.npz) and
[`nmodels_focused_example2.npz`](../nmodels_focused_example2.npz) banks.
Cosmology, nuisance parameters, CAMB spectra and ordinary native accuracy
stay fixed at each point; every non-Limber early exit is zero for the cap
comparisons. CAMB runs once per point. All 15 Fourier band centers are
measured through multipole 4000.

The scan reads the production setting from the 3×2pt Evaluate YAML, as
the [N-random-models check](#nmodels_check) does: run on its own, from
the project's `EXAMPLE_EVALUATE2.yaml`; in a run of `run_end_to_end.sh`,
from the run's working copy. Every numerical control comes from that
YAML: the caps, boosts, integration levels, low-rank settings and
early-exit tolerances of the likelihood, and the CAMB `AccuracyBoost`,
`k_per_logint` and `kmax`. The scan stops when the YAML lacks one of
these controls or changes a fixed choice of the model:

- in CAMB, HMCode2020 (`halofit_version: mead2020`) and the effective
  number of neutrino species $`N_{\rm eff}=3.046`$ (`nnu` and
  `standard_neutrino_neff`);
- non-Limber FKEM clustering and galaxy–shear (`adopt_limber_gg`,
  `adopt_limber_gs` and `nonlimber_lowrank_gg` at 0);
- NLA intrinsic alignment (`IA_model: 0`).

The end-to-end run runs the scan first in Stage 2, before the
selections of that stage change the working copy.

The scan uses the full retained 3×2pt precision to report joint
$`\Delta\chi^2`$, separate galaxy-clustering (gg) and galaxy–shear (gs)
terms, a cosmic-shear (ss) term when cosmic shear uses FKEM, and their
**signed covariance cross term**. These terms sum to the joint
distance. With `adopt_limber_ss: 1`, cosmic shear must stay unchanged.

The run checks the native
cap and tolerance readbacks, restores the production prediction exactly,
and reports the 4800-to-5000 change separately. That last comparison checks
coverage at the measured band centers; it does not test radial-grid or
projection-engine convergence. The [cap-225/400 comparison](#nonlimber_caps)
and its saved results are a separate study with a finite reference.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Use a fresh output directory.

**Step :one:**: Set four OpenMP threads per MPI rank and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the archived inputs and resolved settings without evaluating the models.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --fourier-cap-scan --dry-run \
  --output projects/roman_fourier/chains/fourier_cap_scan
```

**Step :three:**: Run the scan. The end-to-end run also runs this step,
among its selections. When the end-to-end Slurm run uses at least 90
cores for its parallel steps, the scan uses six MPI ranks with 15
threads each, with three ranks per socket. The preflight checks this
layout before the scan.

```bash
mpirun -n 6 --bind-to none python -m mpi4py projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --fourier-cap-scan --mpi \
  --output projects/roman_fourier/chains/fourier_cap_scan
```

Read `fourier_cap_scan.npz` for the vectors, precision, point coordinates,
settings and score terms; its `score_names` array names the terms, with
the cosmic-shear term `ss` when cosmic shear uses FKEM. `fourier_cap_scan.json` gives group maxima
and medians against cap 5000, plus the 4800-to-5000 comparison. An
end-to-end run writes both under `tests/data_vector/figures/fourier_cap_scan/` in its run folder.

The report lists the first scanned cap with full $`\Delta\chi^2<0.2`$ at
every focused point, excluding the reference itself. Broad scores are
advisory. The study leaves the example YAMLs unchanged.

#### Galaxy clustering with free quadratic bias <a name="nonlimber_bias"></a>

The production examples fix quadratic galaxy bias. This ΛCDM study instead
varies a separate $`b_2`$ between −3 and 3 in each of the eight lens bins.
An independent 39-parameter Fisher forecast at nonzero quadratic bias
supplies 25 focused rows. Another 25 come from the priors. Both projections
use cap 225, radial boost 4 and the same galaxy–shear prediction.

The shared section "Low-rank clustering" explains the two engines.
The production choice $`b_2=0`$ in every bin
disables the nonlinear galaxy-bias correction, including the derived tidal
and third-order terms. The derivatives here use nonzero fiducials in all bins.

![FKEM and rank-16 SVD clustering at matched cap 225 with eight independent quadratic biases](figures/nonlimber_bias/bias_comparison.png)

**Figure 13.** FKEM against rank-16 SVD clustering at matched cap 225
with eight free quadratic biases, at the 25 focused and the 25 broad
draws.

All 25 focused and all 25 broad draws give $`\Delta\chi^2<0.2`$ for FKEM
versus rank 16. The largest distances are $`1.2\times10^{-4}`$ and 0.020,
respectively. For rank 5 versus rank 16 the maxima are $`2.7\times10^{-9}`$
and $`1.3\times10^{-4}`$. The contours marginalize the remaining coordinates
of this bounded 39-parameter forecast. The SVD placed a positive floor on
up to 6.9% of the grid entries before taking the square root. Interleaved
MPI logs leave the affected rows unidentified. Agreement between the
projections alone cannot establish the physical validity of the bias model.
[Three comparisons](figures/nonlimber_bias/bias_comparison.json).

**Step :one:**: Check the model settings, with output to a new directory.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study preflight --cap 225 --output projects/roman_fourier/chains/nonlimber_bias_study
```

**Step :two:**: Compare the five-point bias derivatives at two step sizes.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study steps --cap 225 --output projects/roman_fourier/chains/nonlimber_bias_study
```

**Step :three:**: Compute the 39-parameter Fisher matrix.

```bash
mpirun -n 2 --bind-to none python -m mpi4py projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study fisher --mpi --cap 225 --output projects/roman_fourier/chains/nonlimber_bias_study
```

**Step :four:**: Draw both samples.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study points --cap 225 --output projects/roman_fourier/chains/nonlimber_bias_study
```

**Step :five:**: Obtain their marginalized contours.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study contours --cap 225 --output projects/roman_fourier/chains/nonlimber_bias_study
```

**Step :six:**: Compare the three projections on all 50 models.

```bash
mpirun -n 2 --bind-to none python -m mpi4py projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study compare --mpi --cap 225 --output projects/roman_fourier/chains/nonlimber_bias_study
```

**Step :seven:**: Redraw using the saved points, distances and contours.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study redraw-comparison --output projects/roman_fourier/chains/nonlimber_bias_study
```

<a name="nonlimber_grid"></a>**The non-Limber radial grid.**

The highest source and lens bin ends at redshift 3.99, at about 10%
of its peak density. In the direct Bessel integration test of the
project at multipole 180, boost 1 with an endpoint of 4 overestimated
the size of the galaxy–shear correction of the highest bin by about
50%. Boost 4 reduces the radial spacing near this edge from 0.067 to
0.017 in redshift. Extending the grid to 5 also includes the
low-wavenumber part of the transform at the lowest bands. The two
settings reduce different numerical errors.

The [fiducial endpoint comparison](../refreeze_record_20261119.json)
records the survey configuration at the time of that comparison. The
endpoint checks test FKEM and the low-rank engine with both NLA and
TATT.

Step :four: of the shared section "Running the non-Limber checks" runs
the endpoint checks.

### The sector-ladder cache check <a name="cache_ladder"></a>

The shared test units README of Cosmolike Core, section "The
sector-ladder cache check", explains the check; Table 17 lists the two
models of this project.

**Table 17.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Run the commands of the shared test units README of Cosmolike Core,
section "The sector-ladder cache check", with `COCOA_PROJECT=roman_fourier`.

### Setting sequences <a name="setting_sequences"></a>

The shared test units README of Cosmolike Core, section "Setting
sequences", explains the check.

The sequences start from the cosmic-shear example (eight source bins)
and the 3×2pt example (eight lens bins), in NLA and TATT. They change
the redshift bin counts, intrinsic alignment, galaxy bias, the linear
or nonlinear power selection and the `antilles-2` baryonic-feedback
scenario. They also rebuild the 2×2pt model and check that a second
model begins from its own settings in the same process.

Run Steps :one: to :three: of the shared test units README of
Cosmolike Core, section "Setting sequences", with
`COCOA_PROJECT=roman_fourier`. This project has no ownership check
(`test_cache_transitions.py`), so its Step :four: does not apply.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Fourier band powers are evaluated at fixed band centers and do not use
the early exit of the real-space projects (the shared FAQ "What do the
terms of the data-vector guides mean?" defines it). The test changes
only the configured clustering and galaxy–shear tolerances (0.002 and
0.01), and the predictions must stay the same bit for bit. This checks
the state of the code.

The full-covariance $`\Delta\chi^2`$ at the focused points measures the
accuracy of the chosen non-Limber cap. Runtime choices use the saved paired timings of the [cap comparison](#nonlimber_checks).
The broad-prior tails guide postprocessing. The derivative tests turn
both exits off. The separate Limber-switch checks in that section score
a different change of the projection.

The section [Cap comparison](#nonlimber_caps) measures the accuracy of
cap 225 at the focused points; no lower cap has been tested for this
MCMC setting.

**Step :one:**: Run the independent tolerance, stencil and return-to-baseline checks.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

The FKEM test at forced caps and the SVD test pass for the three
columns $`w_0`$, $`w_a`$ and `roman_B1_8`. The statistic is the
five-point fourth difference: the fourth difference of the five
predictions of a finite-difference derivative, with step $`h = 0.025`$,
in units of $`\sqrt{\chi^2}`$. The measured values are:

- FKEM, cap 150: $`w_0`$ 0.003287, $`w_a`$ 0.0006302, `roman_B1_8` 3.288e-13.
- FKEM, cap 200: $`w_0`$ 0.003545, $`w_a`$ 0.000635, `roman_B1_8` 3.301e-13.
- rank-5 SVD, cap 150: $`w_0`$ 0.003283, $`w_a`$ 0.0006305, `roman_B1_8` 3.284e-13.
- rank-5 SVD, cap 200: $`w_0`$ 0.003538, $`w_a`$ 0.0006337, `roman_B1_8` 3.316e-13.

The bound stays `noise_bound = 0.005`, and every value lies below it.
The 10% comparison between caps passes, and so does rank-5 SVD against
FKEM at matched caps. This statistic contains smooth fourth-order
curvature as well as numerical noise. The
[FoM screen](#fom_ladder_results) uses cap 225 and measures a different
quantity.
[Stencil coordinates, settings and measurements](figures/derivative_handoff.json).

The CPL example sets the CAMB tolerances `halofit_tol: 1.0e-7` and
`HMCode_sigma_tol: 1.0e-6`, so the test needs CAMB built with the
[halofit tolerance patch](../README.md#camb_patch).

Separately, the hand-off test prints the distance between the fiducial
vectors at FKEM caps 150 and 200: $`\Delta\chi^2 = 0.057401`$.

The test reads the CPL example `EXAMPLE_EVALUATE3.yaml` from
`tests/baseline_yamls/`; in a run of `run_end_to_end.sh` it reads the
run's working copy instead.

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The shared test units README of Cosmolike Core, section "Testing a
hybrid emulator", explains the comparison. [The driver](../compare_emulator_camb.py)
compares EMUL2 with CAMB at 25 broad and 25 focused points per probe;
the selected likelihoods use the total matter power.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

The shared section "Testing a hybrid emulator" gives the bounds that
every comparison applies; Table 18 lists the analysis limits of this
project.

**Table 18.** The analysis limits of the EMUL2 against CAMB comparison.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

[EMUL2 configuration](../../EXAMPLE_EMUL2_EVALUATE3.yaml)

### Saved comparison figures <a name="emulator_figures"></a>

In Figures 14 and 15, open symbols show broad draws and filled symbols show
focused draws. Solid and dashed curves show the 68% and 95% Fisher
regions, with the nuisance parameters marginalized.

Both benchmarks use one massive neutrino with total mass 0.06 eV and the
MCMC CAMB settings (1.05/10/10). The native settings are level 0, unit
local multipliers, cap 225 and a radial boost of 4. All 100 pairs of predictions at
matched coordinates were finite and inside the support cuts. Each row
of Table 19 contains 25 draws.

**Table 19.** EMUL2 against CAMB: the distance at the 25 broad and the 25 focused draws of each probe.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.92 | 2.6×10⁴ | 4 | 13 |
| Shear, focused | 0.15 | 0.72 | 17 | 25 |
| 3×2pt, broad | 39 | 8.0×10⁴ | 0 | 0 |
| 3×2pt, focused | 0.97 | 3.0 | 0 | 13 |

These are differences between
EMUL2 and CAMB at the same MCMC settings. The native check, by
contrast, changes only the integration settings.
[Prediction distances, table hashes and figure inputs](figures/emulator_precision.json)

**Cosmic shear**

![Roman Fourier cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Figure 14.** EMUL2 against CAMB: the cosmic-shear prediction distance
at the 25 broad and the 25 focused draws.

**Full 3×2pt**

![Roman Fourier 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

**Figure 15.** EMUL2 against CAMB: the 3×2pt prediction distance at the
25 broad and the 25 focused draws.

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The shared section "Testing a hybrid emulator" describes the saved
benchmarks, `benchmark.yaml` for [cosmic shear](../fisher_reference/)
and [full 3×2pt](../fisher_reference/3x2pt/), and the physics guard
that checks their CAMB blocks. The pytest version of the comparison,
E5, lives in `test_emul2.py`.

The shear calibration uses 540 data rows that pass the mask and 25
parameters with derivatives. The full 3×2pt calibration uses 1,359
rows and 33 parameters.

Each CPL probe has 25 broad-prior and 25 focused draws. All 25 shear
or 33 joint cosmology and nuisance parameters vary together. The
focused tables of the emulator comparison keep only rows inside the
training range of the emulators. For this, three shear draws and two
joint draws are replaced by other draws inside the range, from the same
weighted forecast samples. The full point sets of the native accuracy
checks keep the first draws.
[Shear selection](../fisher_reference/focused_25_emulator_provenance.json) ·
[Joint selection](../fisher_reference/3x2pt/focused_25_emulator_provenance.json).

### Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=roman_fourier`. The same section redraws a saved
comparison. Without `--advisory`, this project's driver enforces
$`\Delta\chi^2 < 0.2`$.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark in a folder below `chains/`; it leaves
`tests/fisher_reference/` unchanged. The shared test units README of
Cosmolike Core, section "Running the hybrid-emulator comparison", part
"Regenerate a saved Fisher calibration", gives the commands, with
`COCOA_PROJECT=roman_fourier`.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the row in bold of the ladder of
Table 21 (the section [FoM changes along the ladder](#fom_ladder_results)).
The ladder is a sequence of increasingly accurate settings, one per
table row, starting from the MCMC settings. Table 20 gives the
settings of the bold row.

**Table 20.** The MCMC settings of the examples and the settings of the Fisher forecasts (the bold row of Table 21).

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 2 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` | 4 | 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike and CAMB settings together and turns the non-Limber early
exits off for every derivative (Table 20; the section
[non-Limber early-exit checks](#nonlimber_tolerance)); the shared test
units README of Cosmolike Core, section "Checking a Fisher figure of
merit", explains the targets, the noise model and the selection rule.

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative keeps the non-Limber
cap at 225. All local
multipliers stay at 1. The radial boost stays at 4 and the redshift
refinement of the power stays at 2. CAMB requests a maximum transfer
wavenumber of 10 Mpc⁻¹ in every row; the effective limits are 20, 20,
30 and 40 Mpc⁻¹, in table order.
[FoM driver](../check_fom_convergence.py) · [Non-Limber checks](#nonlimber_tolerance)

### FoM changes along the ladder <a name="fom_ladder_results"></a>

In Table 21, the CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three parameter pairs.

**Table 21.** The ladder of the Fisher settings: the largest absolute estimated FoM change from the previous row, over the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 1.05/10 | – | – |
| **2** | **1** | **2/50** | **0.089%** | **0.15%** |
| 3 | 2 | 3/75 | 0.078% | 0.14% |
| 4 | 3 | 4/100 | 0.0037% | 0.0040% |

[Shear estimates and settings](../fisher_reference/fom_accuracy.tsv) ·
[3×2pt estimates and settings](../fisher_reference/3x2pt/fom_accuracy.tsv).

### Running the FoM checks <a name="fom_running"></a>

Run Steps :one:, :three: and :four: of the shared test units README of
Cosmolike Core, section "Running the FoM checks", with
`COCOA_PROJECT=roman_fourier`. This project has no
`test_fisher_noise.py`, so its Step :two: does not apply.

The [forecast notebook](../../EXAMPLE_EVALUATE1.ipynb) evaluates the
25-parameter cosmic-shear case, with dark-energy columns in the
physical $`w_0,w_a`$. The 3×2pt command runs the 33-parameter joint
forecast, whose sampled dark-energy coordinates are $`w_0,w_0+w_a`$.

## Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

### :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins, eight
  source bins (whose shapes are measured) and eight lens bins (whose
  positions are counted).
- **Probes**: the angular power spectra of the data vector, each in 15
  multipole bands (band powers). $`C_\ell^{ss}`$ (cosmic shear)
  correlates the shapes of source galaxies in two source bins;
  $`C_\ell^{gs}`$ (galaxy–shear, or galaxy–galaxy lensing) correlates
  lens galaxy positions with source galaxy shapes; $`C_\ell^{gg}`$
  (galaxy clustering) correlates the positions of lens galaxies.
- **Cosmic shear, 2×2pt, 3×2pt**: the likelihoods. Cosmic shear uses
  $`C_\ell^{ss}`$; 2×2pt uses $`C_\ell^{gs}`$ and $`C_\ell^{gg}`$; 3×2pt uses
  all three.
- **IA parameters**: the NLA amplitude and redshift index are
  `roman_A1_1` and `roman_A1_2`; TATT adds the tidal-torquing amplitude
  `roman_A2_1`, its index `roman_A2_2` and the density weighting
  `roman_BTA_1`.

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2, HMCode2020, FAST-PT, CFASTPT and EMUL2;
$`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
w0waCDM and CPL; and the FoM.

### :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster: one exclusive node with all available memory
for 18 hours. Each socket runs 5 MPI ranks with 9 OpenMP threads each
for the steps that scale (90 cores total). The Fourier cap scan uses its own
6-rank, 15-thread layout.
Its `#SBATCH` lines pin the example UofA partition, qos and account; pass
other values as `sbatch` options when the cluster needs them.

The run needs the CAMB of the cluster's Cocoa built with the halofit
tolerance patch. Stage 0 checks it and stops the run without it; the
section [Installing CAMB with the halofit tolerance patch](../README.md#camb_patch)
of the tests guide shows how to check it on the login node before
submitting, and how to reinstall CAMB.

To use a 6-rank, 15-thread fallback on one node, override all four Slurm
flags together. From `Cocoa/`:

```bash
sbatch --ntasks=6 --ntasks-per-node=6 --ntasks-per-socket=3 --cpus-per-task=15 \
  projects/roman_fourier/tests/data_vector/run_uofa.sbatch --with-fisher
```

On resume, the saved survey cache and thread checks must match the active
survey thread count. Before applying the selected settings, a changed
count repeats the checks, paired timings and scores. Once applying the
settings has started, resume with the original layout or start a new run.

For a batch job, follow the shared test units README of Cosmolike Core,
FAQ "How do I run the data-vector tests on a cluster?", with
`COCOA_PROJECT=roman_fourier`: it covers the memory estimate, the results
and resuming a run. For this project's interactive layout, use the steps
below.

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=10 --ntasks-per-node=10 --ntasks-per-socket=5 \
  --cpus-per-task=9 --exclusive --mem=0 --time=18:00:00 \
  --exclude=r5u07n1,r5u08n1,r5u19n1,r5u20n1,r5u24n1
```

**Step :two:**: Set ten MPI ranks, 9 OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=10 OMP_NUM_THREADS=9 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/roman_fourier/tests/data_vector/run_end_to_end.sh --with-fisher
```

## Appendices about the stored inputs <a name="appendix_inputs"></a>

### :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared test units README of Cosmolike Core, FAQ "What does a
frozen reference contain?", lists the files of a snapshot. The Roman
Fourier snapshot holds those files except the two hybrid-emulator
regressions (`frozen_config_emul2_*.py`) and their yaml copies: of the
example yamls it keeps `EXAMPLE_EVALUATE1.yaml` and
`EXAMPLE_EVALUATE2.yaml`. Its `nmodels_*.npz` files hold the
[50 prior and 25 focused points](#nmodels_check), and its TATT variants
evaluate against `frozen/data/tatt_roman_fourier.dataset`. It also holds
the records of the two additional 3×2pt points,
`strong_tatt_example2.json` and `higher_order_example2.json`, with their
saved vectors `data/strong_tatt_example2.modelvector` and
`data/higher_order_example2.modelvector`.

The Cosmolike Core README, section "Frozen references and the race check",
describes how the snapshot is protected.
