# Data-vector and likelihood tests

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory.

These tests check that the Roman Fourier-space likelihood (cosmic shear, galaxy–shear and
galaxy clustering as angular power spectra in multipole bands) reads its inputs
correctly, that parameter and setting changes update the predictions,
and that the numerical settings are accurate enough for the data
vector. Separate comparisons test the hybrid emulated pipelines (EMUL2)
against CAMB; no Roman Fourier-space example combines EMUL2 with Planck,
so this project has no CMB-spectrum comparison.

Numerical accuracy is measured by the prediction difference:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction on the retained data rows, and $`C`$ is the measurement
covariance. A numerical setting passes when $`\Delta\chi^2 < 0.2`$ at
every tested point.

The frozen-reference checks also catch a race condition: a bug where
evaluating several points in a row corrupts a later result through
leftover internal state or colliding OpenMP threads. The accuracy checks
of `test_accuracy.py` and the E5 hybrid-emulator comparison are
advisory: they report their distances without a pass limit. Every other
check asserts its stated condition.

The mechanism of every shared check family is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what Roman Fourier space runs and what it
measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [HPC core suite and MPI accuracy campaign](#hpc_mpi_accuracy)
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
        1. [Complete-model cost diagnostic](#accuracy_cost)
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
        2. [Galaxy clustering with free quadratic bias](#nonlimber_bias)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [Reading the FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step 1:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 3:** Run the data-vector tests.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector
```

With four threads, pytest skips the [eight-thread integration timing
comparison](#native_integration_running). The standalone commands below use
this same setup unless they specify another thread count. Pytest's `-s` displays
the diagnostics printed by a check and `-v` identifies each test and its
status. For a subprocess check, the parent verifies the expected exit
status and assertions; a native error message by itself proves nothing.

To run only the unittest classes, use discovery below. Use pytest above to
include standalone and parameterized tests.

```bash
python -m unittest discover -s projects/roman_fourier/tests/data_vector -v
```

### HPC core suite and MPI accuracy campaign <a name="hpc_mpi_accuracy"></a>

From the `Cocoa/` directory after `source start_cocoa.sh`, submit one job:

```bash
sbatch projects/roman_fourier/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example adjusted to UofA and requests an exclusive 96-core node.
It runs the ordinary data-vector pytest suite at four OpenMP threads,
excluding the duplicate native integration class. It then runs the native
scan at 12 MPI ranks × 8 threads, the timed cost grid at 12 ranks × 4
threads, and refinement at 2 ranks × 4 threads. Every rank uses one BLAS
thread. The 12-rank cost grid uses 48 of the allocated cores; this is a
conservative placement pending a UofA binding check. The same job's saved
native selection is used in the refined comparison. Results go to fresh
`projects/roman_fourier/chains/mpi_accuracy/$SLURM_JOB_ID/` leaves. The
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
files mark completed stages; the SLURM log name also contains the job ID.
An advisory project lock prevents concurrent submissions of this script;
ordinary pytest may write project-default files. Do not overlap a manual
pytest run with this job.

The script redraws the native figure from `$run_dir/native` and gives
refinement `$run_dir/native/native_integration_selection.txt`. To
redraw after the job, replace `JOB_ID` with the ID printed by `sbatch`.

**Step 1:** Redraw the native integration figure:

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py --redraw-native projects/roman_fourier/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure:

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_fourier/chains/mpi_accuracy/JOB_ID/cost_refined
```

Pass your site's account or partition with `sbatch` options if required;
no personal allocation is hardcoded. Under one hour on a 96-core node is
an unmeasured target, and the job requests four hours of scheduler time.

The job also runs standard FoM screens and bounded Fisher contour
calibrations for shear and 3×2pt. These use separate fresh outputs because
the standard FoM and contour benchmark can have different fiducials.
Shear uses seven MPI ranks, 3×2pt uses five, and each rank uses four
OpenMP threads; these placements are UofA examples, not measured scaling
results. The job redraws the refined cost figure from its saved record.

The E5 emulator comparison and standalone N-model regeneration remain
separate; use the commands under [E5](#emulator_running) and
[N-model plots](#nmodels_figure). This script does not execute every
standalone diagnostic in this guide.

## The tests <a name="the_tests"></a>

The Roman Fourier forecast uses eight source bins and eight lens bins. Its
joint prediction contains 36 cosmic-shear pairs, 55 galaxy–shear pairs and
eight galaxy auto-correlations, each in 15 multipole bands. The survey mask
keeps 1,359 of the 1,485 entries. For two predictions at the same physical
parameters, the accuracy tests measure
$\Delta\chi^2=(m_1-m_2)^T C^{-1}(m_1-m_2)$ with the masked inverse covariance.

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    roman_A2_1: 0.05
    roman_BTA_1: 0.05
    roman_A2_2: -1.51541

The frozen data and reference values feed the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

The test modules group related calculations. This project's configurations and test numbers:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman Fourier | cosmic shear | 1-4 |
| `test_examples.py` | Roman Fourier | 3x2pt | 5-8 |
| `test_examples.py` | Roman Fourier | 2x2pt | 11-14 |
| `test_matter_power.py` | Roman Fourier | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | Roman Fourier | EE2 race | 18 |

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3x2pt and 2x2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings and score each difference with $`\Delta\chi^2`$; check the accepted range of `integration_accuracy`. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and repeat the EE2 fiducial after other points (race check). |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_nonlimber.py](test_nonlimber.py) | Split the shear and galaxy–shear spectra at a wavenumber cut and check the retained multipole bands. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E5 emulator comparison. |

Input and state-update checks catch implementation errors. Numerical
convergence checks establish whether a calculation meets the
$`\Delta\chi^2 < 0.2`$ target. Comparisons between different physical
models (HMCode2020 against EuclidEmulator2, for example) report their
differences; they do not require those models to agree within the
numerical tolerance.


Run the twelve frozen regressions for cosmic shear, 2×2pt and 3×2pt:

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_examples.py
```

Read the frozen and current fit χ² at the same parameters (allowed drift
0.2), then the fresh and tenth evaluation of that point (allowed drift
$10^{-4}$). A failure in the latter suggests dependence on evaluation
order.

### CAMB settings of the checks <a name="camb_baseline"></a>

The frozen configurations, the fiducial accuracy checks, the N-random-models
check, the hybrid-emulator benchmark and the default tier of the FoM
convergence check all use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3x2pt). The high-accuracy side of the accuracy and N-random-models
checks raises them to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax`
50 Mpc⁻¹. The pushed likelihood requests power to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹, which sets the
effective CAMB transfer cutoff.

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

Native boost 2 gives an effective MCMC CAMB cutoff of 20 Mpc⁻¹.

Roman Fourier samples power at individual multipole bands. In the original
redshift-grid test, successive refinements to two, four and eight times the
redshift-node density moved the joint synthetic-data score by 0.25, 0.030
and 0.002. Boost 2 and redshift refinement 2 together give four times the
base node density. Boost 2 also refines the convolution tables needed for
the [TATT comparison](#cfastpt_fastpt).

The redshift-grid refinement stays at 2, the non-Limber radial boost stays at
4, and the radial grid ends at redshift 5. The joint refined prediction changes
the numerical controls together. The separate Fisher check refines selected
derivatives using its own [measured settings](#fom_ladder_results).

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt).
Here, test 15 runs it on cosmic shear, test 16 on the 3x2pt likelihood
and test 17 on the 2x2pt likelihood. In test 16 the frozen
configuration fixes the one-loop bias amplitudes (`roman_B2_*`) at
zero, so the sweep scores the intrinsic-alignment tables alone on the
wider data vector; in test 17 the TATT tables are scored through
galaxy-galaxy lensing alone.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The recorded FFT comparison holds the projection settings fixed and
varies the TATT parameters at 30 common points. Each entry is the largest prediction
distance from CFASTPT over those points, with the frozen mask. The refined
calculation doubles both FAST-PT grid boosts, from 2 to 4.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.11 | 0.081 |
| 3×2pt | 0.14 | 0.12 |
| 2×2pt | 0.0021 | 0.0020 |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

Every recorded distance is below the 0.2 accuracy threshold. Raising
the CAMB and CosmoLike settings and refining the FAST-PT grid both
reduce the largest cosmic-shear and 3×2pt distances. Values printed
as zero are shown at $`5\times10^{-7}`$ in the figure.

**Step 1:** Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep"
```

**Step 2:** Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep" --high=1
```

**Step 3:** Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/roman_fourier/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/roman_fourier/tests/data_vector/figures/fastpt_grid_comparison.png
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** NL1 predicts cosmic shear and NL2 predicts the full 3×2pt
data vector at ten common cosmologies. At each point, the same linear
CAMB power, intrinsic alignments, redshift distributions and scale cuts
enter three calculations of the nonlinear matter power.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The squared distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the
survey precision for the selected mask. The feedback comparison includes
both the change of gravity-only prescription and the response to feedback.
These are physical model differences. The checks require finite,
nonnegative distances and verify that activating feedback changes the
predicted data vector. The median and range below cover the ten
cosmologies with the frozen survey mask.

| Probe | Gravity-only HMCode2020, median (range) | HMCode2020 with feedback, median (range) |
| --- | ---: | ---: |
| Cosmic shear | 2.6×10² (7.6–5×10²) | 1.2×10³ (2.3×10²–1.7×10³) |
| 3×2pt | 1.2×10³ (1.4×10²–2.5×10³) | 5.3×10³ (1.9×10³–7×10³) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

**Step 1:** From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `projects/roman_fourier/chains/nonlinear_comparison/frozen/`
retain $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The `--mask=ones` option repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/roman_fourier/tests/data_vector/test_matter_power.py \
  --redraw projects/roman_fourier/tests/data_vector/figures
```

### The EE2 modification tests <a name="ee2_tests"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa reuses
the emulator and its trained coefficients across cosmologies. Its C++
implementation interpolates independent redshift, wavenumber and principal
component entries in parallel, with no shared mutable interpolation
accelerator. Bilinear interpolation replaces bicubic interpolation, so
agreement in the final shear prediction must be measured.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_matter_power.py::TestEE2Race
```

The repeatability check returns to the fiducial after nine other
evaluations. Fresh and repeated fit χ² must agree to eight printed decimals.
The matched benchmark below compares ten shear predictions to the
original EE2 build at commit `ff59f66`. The largest measured prediction
distance was $`3.5\times10^{-4}`$ (limit 0.2).

Time just the boost returned to the likelihood on the same 441-redshift
by 1,750-wavenumber grid. Each implementation gets one warm-up followed
by ten changing cosmologies with one BLAS thread. The table gives the
change in mean boost time relative to the original serial implementation.
Negative values mean faster execution. CAMB and the survey projection
are outside this timer.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −83% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −95% |

Cocoa returned identical boost arrays across these thread counts.
The largest difference from the original boost was 0.74% on this grid.
The color below gives the separate shear prediction distance after
projection and application of the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Repeat the matched comparison and timing** in a new directory:

```bash
python projects/roman_fourier/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/roman_fourier_ee2
```

**Redraw without evaluating cosmologies** from that run's saved vectors
and timing record:

```bash
python projects/roman_fourier/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/roman_fourier_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Emulator provider checks (`test_emul2.py`) <a name="advisory_checks"></a>

The three EMUL2 evaluation and three MCMC examples have runtime provider
checks. Run all six checks from the [activated environment](#run_tests):

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_emul2.py -k runtime_providers
```

**Read a provider result.** The shear evaluation printed `emulmps` for
matter power, `emulbaosn` for distances and `emulrdrag` for the drag sound
horizon. The explicit request for $`\sigma_8(z=0)`$ returned 0.8175.
The compiled interface reported two OpenMP threads after construction
and after both evaluations, matching the test configuration.

A provider failure identifies the theory connection to inspect. These checks
verify which theory supplies each quantity. [E5](#hybrid-emulator-accuracy-test)
measures the prediction distance from a separate CAMB model.

### Scale-cut diagnostics (`test_nonlimber.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear and galaxy–shear?**
Roman Fourier measures Fourier band powers. The UV-fraction cut splits each shear
or galaxy–shear spectrum at $`k_{\rm max}/D(z)`$, with $D(z)$ the linear growth
normalized at zero redshift, and projects both parts into multipole bands.
For each redshift pair it keeps consecutive low-multipole bands until the
high-wavenumber fraction reaches 5%. The fraction is
$`|C_{\rm UV}|/(|C_{\rm IR}|+|C_{\rm UV}|)`$. These diagnostics describe a
measurement's sensitivity; running them does not remove any survey bins.

**Run the four Fourier checks.**

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestSsGsScaleCut
```

- `test_shear`, `test_ggl_limber` and `test_ggl_fkem` check that the
  low- and high-wavenumber spectra add back to the unfiltered spectrum,
  that tighter cuts give nested selections and that the original data
  vector returns bit for bit.
- `test_shear_limber_reference` compares the low-wavenumber shear signal
  with an independent Limber integral.

**Plot the Fourier scale cuts.** Evaluate the three projected cut grids and
save the figure and its adjacent array files:

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py \
  --plot-scale-cuts /tmp/roman_fourier_fourier_cuts
```

To redraw from the published arrays without evaluating a model:

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py \
  --redraw-scale-cuts projects/roman_fourier/tests/data_vector/figures/fourier_scale_cuts
```

![Highest retained Fourier band across shear and galaxy–shear redshift pairs at each scale cut](figures/fourier_scale_cuts/fourier_scale_cuts.png)

Each step gives the highest retained center among 20 Fourier bands. Zero
means that no band survives. The line marks the median across redshift
pairs and shading spans their full range. The final $50\,h\,\mathrm{Mpc}^{-1}$
endpoint is tested separately and saved in the arrays. Both plotting
commands also write a PDF. [Shear grid](figures/fourier_scale_cuts/fourier_ss.npz) ·
[Galaxy–shear Limber grid](figures/fourier_scale_cuts/fourier_gs_limber.npz) ·
[Galaxy–shear FKEM grid](figures/fourier_scale_cuts/fourier_gs_fkem.npz).


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC line-of-sight integration settings on the focused
   cosmology and nuisance draws.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks).
   Measure how changes to CAMB and native grids affect the prediction,
   first one control at a time and then with all refinements combined.
3. [Validate the accepted complete baseline on 75 saved points](#nmodels_check)
   to measure the combined error away from the fiducial.

At each point increase only the number of integration nodes, holding
CAMB, input power, physical parameters and survey precision fixed.
The focused points set the accuracy needed for MCMC; the tails guide postprocessing.

The check runs on six likelihoods: cosmic shear ($`C_\ell^{ss}`$), 2x2pt
($`C_\ell^{gs}`$ and $`C_\ell^{gg}`$) and 3x2pt, each with NLA and with TATT
intrinsic alignments. The configurations retain the stored survey and IA
inputs, use the MCMC CAMB settings (1.05/10/10, HMCode2020 and
$N_{\rm eff}=3.046$), and read the current FKEM cap and exits from each class.

`integration_accuracy` is the global integration-accuracy level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance; raising the level increases the number of
nodes of every radial integral. Level 0 still uses a nonzero number of
nodes:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of one
observable only:

| Observable | Key | Shipped | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`C_\ell^{ss}`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`C_\ell^{gs}`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`C_\ell^{gg}`$ | `integration_accuracy_gg` | 1 | 2 |

The measured reference uses level 7 with local multipliers of 2 (16384
nodes per rule). A finer level-7 reference with multipliers of 4 checks
its stability separately.

Level 1 gives 128 nodes for shear and galaxy–shear and 256 for clustering.
At level 3 the orders are 512, 512 and 1024, respectively. FKEM's radial
boost controls a separate grid.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The MCMC settings must give $`\Delta\chi^2<0.2`$ at every focused point.
For each probe, use complete rows from the bounded NLA Fisher draws.
This preserves correlations among the sampled cosmology and nuisance parameters.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

Each NLA Fisher forecast supplies 25 focused CPL draws. They vary all 25
sampled cosmological and nuisance coordinates for shear, or all 33 for
3×2pt, retaining their forecast correlations. The TATT test evaluates the
same points with its three additional alignment parameters fixed to the
values in `TATT_POINT`. It tests sensitivity to that choice of alignments.
The contours come from the NLA forecast.

All 25 points pass the $\Delta\chi^2<0.2$ requirement in each of the four
checks. The largest distances are $7.7\times10^{-4}$ for both shear models
and $1.5\times10^{-3}$ for both joint models. The per-draw tables retain
the original Fisher row identifiers.
[Shear NLA](figures/focused_shear_nla.txt) · [Shear TATT](figures/focused_shear_tatt.txt) · [Joint NLA](figures/focused_3x2pt_nla.txt) · [Joint TATT](figures/focused_3x2pt_tatt.txt).

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check selects ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check). Five maximize
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ across the eight lens bins.
The five remaining draws maximize the alignment redshift slope `roman_A1_2`.
Each row is evaluated for shear, 2×2pt and 3×2pt with NLA and TATT.
A warm-up at the fiducial fills the caches before the ten measurements.
Seed 147 is retained in every raw family table and timing measurement but
excluded from accuracy maxima and candidate selection because its earlier
level-7 reference showed sensitivity to refinement. The acceptance sample
therefore contains nine points. No additional refinement is made solely for
that seed.

#### Refinement for postprocessing <a name="native_integration_results"></a>

A local multiplier can increase the node count for shear, galaxy–shear or
clustering while leaving the other integrals at their MCMC settings. Use the
measured distances at the demanding points to identify postprocessing candidates. A
miss in the broad prior alone does not establish that the MCMC settings need to
change.

For 2×2pt, keeping level 0 and doubling both galaxy multipliers gives
a largest eligible distance of 0.0069 across the two alignment models.
Level 1 with unit multipliers also passes for 2×2pt. Neither choice
qualifies the shear or 3×2pt broad points.

Each upper-panel marker is the **largest error among nine eligible broad-prior
stress points**, relative to level 7 with local multipliers of 2. A marker above the dashed
$`\Delta\chi^2=0.2`$ line means at least one point fails, not that every point
fails. These are separate from the Fisher-focused MCMC checks.

**Conclusion.** Among 17 measured candidates, level 7 with all three local
multipliers at 3 is the sole setting that passes all six likelihoods at all
nine eligible points. Its largest distance is 0.0115, and its summed native
evaluation time is 20.1% above the measured level-7 (2, 2, 2) reference across
the six likelihoods. The gray band marks the **native integration controls
selected for postprocessing**, L7(3, 3, 3). With CAMB and other likelihood
controls fixed, they pass the nine eligible tested points in all six families
against both level-7 (2, 2, 2) and finer (4, 4, 4) grids.
Seed 147 remains in the raw tables but outside selection. This tested sample
does not cover every point in the full prior. Level 3 still has a largest
eligible distance of 51.3 in the joint TATT case. The separate 25 focused points pass all four
shear/joint checks (maxima $`7.7\times10^{-4}`$ and $`1.5\times10^{-3}`$),
supporting the MCMC baseline within that tested region. At seed 186,
L7(3, 3, 3) alone fails the [complete-model cost check](#accuracy_checks);
raising the other controls makes it pass.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman Fourier: 17 native settings, worst errors over nine eligible broad-prior points, and runtime relative to level 7 with local multipliers of 2; seed 147 is measured but excluded from accuracy selection">

The lower panel shows the percentage change in mean CosmoLike evaluation time from
each probe and alignment model’s level-7 (2, 2, 2) reference. Zero means equal time and
negative values are faster.

[Six-family maxima and timings](figures/native_integration_selection.txt) ·
[Joint TATT values at each cosmology](figures/native_integration_3x2pt_tatt.txt).

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa loaded
(`source start_cocoa.sh`). The broad-prior timing comparison requires
eight OpenMP threads and one BLAS thread.

**Step 1:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Check the MCMC settings on the four focused probe and IA combinations.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step 3:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

The check writes the six per-likelihood tables, `native_integration_selection.txt`
and `native_integration_candidates.png` in `projects/roman_fourier/chains/native_integration`.

**Step 4:** Redraw the broad-prior figure from a saved selection table.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py --redraw-native projects/roman_fourier/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
Use the MCMC integration settings selected in the [native
check](#native_integration_accuracy). The fiducial tests read the frozen
configuration. They report differences and leave the project settings
unchanged.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC settings and
$`m_1`$ the prediction after changing numerical settings. The single-setting scan uses 3×2pt with NLA. The combined checks
raise all settings together for cosmic shear, 2×2pt and 3×2pt, each
with NLA and TATT. Each check reports the dimensionless prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$ using the same masked survey precision
and the same nuisance parameters in both evaluations. The single-setting scan
reuses that baseline prediction. The all-settings comparison uses the
following values. [Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

<a name="accuracy_raised_settings"></a>

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

At the fiducial, refining all controls together gives the following
prediction distances under the retained survey precision.

| Data vector | NLA $`\Delta\chi^2`$ | TATT $`\Delta\chi^2`$ |
|---|---:|---:|
| Cosmic shear | $2.4\times10^{-4}$ | $2.4\times10^{-4}$ |
| Galaxy clustering and galaxy–shear | $4.3\times10^{-3}$ | $4.3\times10^{-3}$ |
| Joint shear, galaxy–shear and clustering | $4.5\times10^{-3}$ | $4.5\times10^{-3}$ |

Every one-setting change at this fiducial gives a smaller distance than 0.2.
The largest displacement, $5.1\times10^{-3}$, occurs at native boost 5.
The separate [failure diagnostic](#accuracy_diagnosis) uses a broad-prior
point and measures the residual against a common refined prediction.

**Step 1:** Run the fiducial checks.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory -k 'not nmodels'
```

**Step 2:** Confirm that the native setup accepts valid integration levels and
rejects values outside its range.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries
```

A rejected case passes only when its process exits with the expected diagnostic.

#### Complete-model cost diagnostic <a name="accuracy_cost"></a>

<a name="accuracy_diagnosis"></a>To diagnose one broad point, use four OpenMP threads and one BLAS thread as in
[Running the tests](#run_tests). Seed 186 selects a broad draw with $`\Delta\chi^2=2.6\times10^3`$ in
the [combined numerical-accuracy check](#nmodels_results). Inspect
the selected controls before timing.

**Step 1:** Check the parameter point and controls without building models.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose --seed 186 --dry-run
```

**Step 2:** Measure the control grid against the high-controls, local ×1 vector
and time ten changing points after warm-up. Use a fresh directory.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --seed 186 --output /tmp/roman_fourier_accuracy_base
```

**Step 3:** Rescore those saved vectors against a high-controls local ×4
reference, check local ×8 independently, and measure the native-selected
setting with ordinary and raised other controls. This command reproduces the
published numerical record without rerunning the original control grid.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --seed 186 --refine-from /tmp/roman_fourier_accuracy_base \
  --native-selection projects/roman_fourier/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/roman_fourier_accuracy_refined
```

**Step 4:** Redraw the published figure from its saved scores and timings.

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_fourier/tests/data_vector/figures/accuracy_diagnostic
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman Fourier seed 186: prediction distances against high-controls level 10 local ×4, checked against local ×8, with relative full and CosmoLike costs for 30 measured configurations">

The level-10 local ×4 reference has 32,768 nodes per native rule and changes
by $`\Delta\chi^2=0.0620`$ against local ×8. It is a separate broad-tail
reference; the [75-point accuracy baseline](#nmodels_check) keeps its stated
settings. Only **native L7(3, 3, 3) with raised other controls** passes the
0.2 target against both references: $`\Delta\chi^2=0.00300`$ and 0.03786.
Its measured full and CosmoLike times are 0.9% and 20.6% lower than their
respective local ×4 reference times. Native L7(3, 3, 3) with ordinary other
controls has $`\Delta\chi^2=2067`$; the MCMC baseline has 2541. The high-controls
local ×1 case lies on opposite sides of the threshold against ×4 (0.2030)
and ×8 (0.0407), so the plot counts it as failing. Red crosses fail the
dual-reference 0.2 rule, blue circles pass, and the gray reference has zero
distance by definition. Each timing mean uses ten changing cosmology and
nuisance points after warm-up at four OpenMP threads and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz).

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

Use a configured Roman Fourier Gaussian likelihood and CAMB model with a YAML
mapping of every sampled parameter at the target. Supply ten additional
rows with distinct cosmologies and nuisance values under that model's
priors. For a runnable CPL example, take the first saved broad draw:

```bash
python - <<'PYPOINT'
from pathlib import Path
import numpy as np
import yaml

bank = Path("projects/roman_fourier/tests/fisher_reference/3x2pt")
row = np.genfromtxt(bank / "prior_25_joint.txt", names=True)[0]
point = {key: float(row[key]) for key in row.dtype.names}
Path("/tmp/roman_fourier_cpl_point.yaml").write_text(yaml.safe_dump(point))
PYPOINT
```

Keep the column names and the first ten focused timing rows:

```bash
head -n 11 projects/roman_fourier/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > /tmp/roman_fourier_cpl_timing.txt
```

Check the resolved configuration, priors, complete coordinates and candidates:

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_fourier/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_fourier_cpl_point.yaml --timing-points /tmp/roman_fourier_cpl_timing.txt --dry-run
```

Replace `--dry-run` with `--output /tmp/roman_fourier_cpl_accuracy` to make the
measurements. To check its finer broad-tail reference, reuse the exact input
files with the saved base record:

```bash
python projects/roman_fourier/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_fourier/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_fourier_cpl_point.yaml --timing-points /tmp/roman_fourier_cpl_timing.txt \
  --refine-from /tmp/roman_fourier_cpl_accuracy \
  --native-selection projects/roman_fourier/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/roman_fourier_cpl_accuracy_refined
```

The command verifies the saved input hashes and rechecks the survey's native
choice at this supplied point. For another implemented dark-energy model, supply its own
YAML and both sets of coordinates, and verify convergence of its refined
reference. Frozen ΛCDM scores and emulator training support apply only
to the physics and parameters for which they were established.

</details>

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
**Carry the fiducial settings into the 75-point check.** The fiducial checks read the
[frozen 3×2pt configuration](../frozen/frozen_config_example2.py) for
example 2. Their output reports distances; it never writes the next
test's settings.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides and set its
   CAMB controls to the accepted values. Use the [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline). A deliberate baseline change also requires the affected
   [fiducial snapshot to be refreshed](#refreeze).
2. The 75-point check resolves that **live** Evaluate YAML with the class
   defaults. Its refined prediction uses the [raised settings table](#accuracy_raised_settings),
   implemented by `HIGH_ACCURACY_LIKELIHOOD` in [the project test settings](../cocoa_test_utils.py)
   and the shared high-accuracy CAMB settings. Keep these aligned with the table.
3. Run the command below. Check its printed MCMC settings for CosmoLike,
   CAMB boost and requested/effective transfer limits (10/20 Mpc⁻¹). The
   reference generator prints the refined controls (50/120 Mpc⁻¹). The
   focused test checks the resolved baseline and refined configurations,
   input coordinates, archive hashes and masked precision. A mismatch
   requires inspecting the changed input before regenerating references.

The combined comparison measures total numerical error at many points;
it cannot identify which control caused a discrepancy.

The 75 inputs comprise 50 broad and 25 joint 95% Fisher draws in the
31-parameter ΛCDM model. Native integration and emulator checks use
separate point banks.
[Original 50 inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare predictions at the MCMC settings with the saved vectors.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py -k nmodels
```

For a deliberate reference update, use the same environment and
record the accepted settings. The commands below evaluate the separately
saved input rows; they do not redraw or update the input banks. If the
broad reference or saved scores are replaced, the focused input bank
must also identify those new source hashes.

**Refresh the saved vectors**

**Step 1:** Recompute and save the pushed predictions.

```bash
python projects/roman_fourier/tests/generate_frozen_reference.py --nmodels example2
```

If the broad archive changed, regenerate its MCMC scores before binding the
focused inputs to the new hashes.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory::test_ax99_nmodels
```

**Step 2:** Refresh the refined predictions for the 25 focused inputs.

```bash
python projects/roman_fourier/tests/generate_frozen_reference.py --nmodels-focused example2
```

#### How the points are drawn <a name="nmodels_draw"></a>

The original 50 points used seeds 137–186. The current [table](../nmodels_points_example2.npz) retains
38 eligible rows in their original slots and replaces the other 12. It records both seeds, the original
row index and the original archive’s Git revision and SHA-256. The loader checks the
table checksum and all current scalar and joint priors. Each draw satisfies the eight-bin
galaxy-amplitude cut. The [25 focused draws](../nmodels_focused_example2.npz)
come from the 33-parameter joint CPL Fisher precision conditioned on
$`w_0=-1, w_a=0`$. They vary all remaining 31 coordinates together within the
joint 95% Fisher ellipsoid and the model priors. Verify the coordinates with
the saved precision matrix and random seed:

```bash
python projects/roman_fourier/tests/generate_frozen_reference.py --replay-focused-draws example2
```

These 75 draws test the joint ΛCDM example. The hybrid CPL comparison varies
both dark-energy coordinates.

#### The N-random-models figure <a name="nmodels_figure"></a>

Circles denote broad draws and triangles denote joint Fisher draws. The amplitude axis shows
the largest $A_s b_i^2/(A_s b_i^2)_{\rm fid}$ among the eight lens bins.
The dashed line marks $\Delta\chi^2=0.2$; colors saturate at 1. The upper-middle panel overlays the 68% and 95% marginalized contours
in $\Omega_m$ and $10^9 A_s$. Selection in 31 dimensions allows a point
outside a two-dimensional 95% contour. The upper-right panel shows the
same contours on tighter axes.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

**Redraw the published figure from its saved measurements.** From the
activated `Cocoa/` directory, choose a new output path:

```bash
python projects/roman_fourier/tests/generate_frozen_reference.py --plot-nmodels example2 --output /tmp/roman_fourier_nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

All 25 focused models have $\Delta\chi^2<0.2$. Their median is
$5.3\times10^{-3}$ and their largest distance is $7.4\times10^{-3}$.
Among the 50 broad models, 36 meet the same target. The broad median is
$6.6\times10^{-2}$ and seed 186 gives the largest distance,
$2.6\times10^3$.

![Combined numerical accuracy at 50 broad and 25 joint Fisher-focused cosmologies](figures/accuracy_nmodels75_example2_seed137.png)

Read the [75 distances](figures/accuracy_nmodels75_example2_seed137.txt) and
use the [one-setting diagnostic](#accuracy_diagnosis) to investigate a broad draw.
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the default-versus-pushed
$\Delta\chi^2$ with each feedback method on; the drift tests (BD) pin
each method's frozen prediction.

**Step 1:** Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step 2:** Check the frozen feedback predictions.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift"
```

An accuracy report measures the change under refinement. A drift failure
compares the same feedback method with its own stored prediction.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
change one convention for reading the source and lens redshift
distributions and compare the prediction with the default using
$`\Delta\chi^2`$. The cosmology and nuisance parameters stay fixed.
Restoring the default must recover the original vector bit for bit in
the same process.

| Setting | Roman Fourier space default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

The default reads the z column of the n(z) files as left bin edges, so
each tabulated value sits at the center of its bin. The sample-point
alternative places the value at the recorded redshift, half a bin
width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 3.41\times10^{-5}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 9.07\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 2.77\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 3.3`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Either interpolant change is far below the survey's statistical
precision; the half-bin z-column reading is the one convention that
matters at this precision.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/roman_fourier/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Step 2 (optional):** Regenerate both figures in a new output
directory, which keeps the published images intact.

```bash
python projects/roman_fourier/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/roman_fourier_photoz
```

This builds four NLA cosmic-shear models at the same frozen fiducial:
the default cubic spline with lower bin edges, the midpoint reading,
linear interpolation and Steffen interpolation. Each panel compares
one source-bin pair with the default prediction. The command writes
`/tmp/roman_fourier_photoz/photoz_zmid_dcl.png` and
`/tmp/roman_fourier_photoz/photoz_interp_dcl.png`. Without `--output-dir`, it
regenerates the two PNGs beside the script in `tests/data_vector/`.
The prediction vectors are temporary; generating the figures evaluates
the models again.

The fractional change divides by the default band power. Near a zero crossing a large ratio can represent a small absolute difference.

![Roman Fourier shear band-power change when redshifts are assigned at the cell midpoint](photoz_zmid_dcl.png)

![Roman Fourier shear band-power changes for alternative redshift interpolation schemes](photoz_interp_dcl.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

Run the synthetic histogram checks without CAMB:

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name identifies the reader convention, reconstruction or
interpolant under study. Changing a choice must update both the sampled
curves and their bin means; restoring it must recover their original
values bit for bit. The pass lines identify the restored convention or
interpolant.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
keep the cosmology, nuisance parameters and CAMB spectra fixed. Change
one projection and measure $`\Delta\chi^2`$ on the retained data rows
using the full covariance. Only the selected probe may change, and
restoring the default must recover the original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance; it is accurate at high multipoles $`\ell`$ and for broad
redshift kernels. For either switch, `1` uses Limber at every
multipole, and `0` uses the non-Limber calculation below the cap
`lmax_nonlimber`: there CosmoLike projects the linear power with
spherical Bessel functions and adds the remaining nonlinear correction
in Limber (the FKEM method).

| Observable | Setting | Roman Fourier space default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `4` |
| Radial grid end (redshift) | `nonlimber_zmax` | `5.0` |

Both switches are `0` in this project: the measured Limber errors below
exceed the $`\Delta\chi^2 < 0.2`$ target. At the frozen 3×2pt fiducial,
replacing FKEM with Limber at every multipole gives the following
prediction distances, with one probe changed at a time.

- Galaxy–shear gives $`\Delta\chi^2=1.24`$; the test requires this
  value within 5%.
- Galaxy clustering gives $`\Delta\chi^2=3.48`$; the test requires this
  value within 5%.

The tests print the distance of each redshift bin or bin pair; these
omit the cross terms between bins.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

**Low-rank clustering.** At the frozen 3×2pt NLA point, switch from
FKEM (cap 225) to rank-5 SVD (clustering cap 150), then back to FKEM:

```bash
python -m pytest -s -v \
  projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The distance, 0.026, reproduces the saved value within the existing
margin. [Saved fiducial comparison](figures/nonlimber_lowrank_fiducial.json)
It tests that pair of configurations; the cap-225 versus cap-400
figure below uses FKEM in both calculations.

#### Cap comparison <a name="nonlimber_caps"></a>

Galaxy clustering and galaxy–shear use FKEM below the shared multipole
cap and Limber above it, and cosmic shear uses Limber. Moving the cap can
therefore change both galaxy observables, while shear must stay bitwise
fixed. The cap comparison evaluates CAMB once per model, compares caps
225 and 400 at the same physical state, then restores the starting
prediction bit for bit.

**Step 1:** Compare both caps on the 50 broad and 25 complete Fisher-region models.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --combined --output projects/roman_fourier/chains/nonlimber_caps
```

The output records the paired survey predictions, the masked inverse covariance,
the sampled coordinates and both sets of controls. For a full difference $d$,
write $d=g+s$, where $g$ contains only clustering and $s$ only galaxy–shear.
The total is $g^T C^{-1}g+s^T C^{-1}s+2g^T C^{-1}s$.
The signed cross term matters even when one galaxy observable dominates.
The target is $\Delta\chi^2<0.2$ at each focused point. Cap 400 is a finite
comparison setting, so a small difference alone does not establish convergence
at higher multipoles.

**Step 2:** Redraw the cap comparison from its saved predictions and contours.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --redraw projects/roman_fourier/chains/nonlimber_caps/fkem_caps_combined.npz
```

![FKEM cap 225 versus cap 400 on 50 prior draws and 25 conditional Fisher draws](figures/fkem_caps_combined.png)

All 25 focused draws satisfy the $\Delta\chi^2<0.2$ criterion; the largest
distance is 0.023. Among the 50 broad draws, 21 satisfy it and the median
is 0.45. The largest distance, $4.4\times10^2$ at seed 186, comes almost
entirely from galaxy–shear. The clustering contribution is 0.17 and the
signed cross term is 0.081. The horizontal lines mark 0.2 and the colors
saturate at 1. The contours show the marginalized 68% and 95% regions
of the same fixed-dark-energy forecast used to draw the focused points.
[Paired predictions, parameters and inverse covariance](figures/fkem_caps_combined.npz).

**Step 3:** Check a higher reference on the same 25 focused points.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --refine-focused projects/roman_fourier/tests/data_vector/figures/fkem_caps_combined.npz --reference-cap 1000 --reference-radial 8 --stability-cap 600 --output /tmp/roman_fourier_caps
```

![All 25 Fisher-focused rows compared with cap 1000 and radial boost 8](figures/fkem_focused_cap1000_radial8_stability600.png)

Cap 225 at radial boost 4 gives a maximum $\Delta\chi^2=0.025$ against
cap 1000 at radial boost 8. At fixed boost 8, changing cap 600 to 1000
gives at most $0.00087$. All 25 focused rows pass both comparisons. The
target 0.2 lies above the plotted range.
[Focused predictions and scores](figures/fkem_focused_cap1000_radial8_stability600.npz).

**Step 4:** Revisit the largest 225–400 differences within each group.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --extrema projects/roman_fourier/tests/data_vector/figures/fkem_caps_combined.npz --output /tmp/roman_fourier_caps
```

![One broad and one focused extremum at seven settings, relative to cap 1000 and radial boost 8](figures/fkem_cap_extrema.png)

Circles show broad seed 186 and diamonds show focused proposal 8. The
dotted line marks 0.2. Even the cap-600 to cap-1000 change at this broad
point is 20 at boost 4 and 31 at boost 8, almost entirely in galaxy–shear.
At cap 1000 the boost-4 to boost-8 change is 5.2. Cap 1000 at boost 8 is
the highest tested comparator. These measurements leave the postprocessing
accuracy of this broad point unresolved.
[Predictions](figures/fkem_cap_extrema.npz) · [All cap and radial-grid contrasts](figures/fkem_cap_extrema.json).

**Step 5:** Redraw either follow-up by passing its saved array to the same command.

```bash
python projects/roman_fourier/tests/data_vector/nonlimber_settings_scan.py --redraw /tmp/roman_fourier_caps/fkem_focused_cap1000_radial8_stability600.npz
```

For the two extrema use `/tmp/roman_fourier_caps/fkem_cap_extrema.npz`.

#### Galaxy clustering with free quadratic bias <a name="nonlimber_bias"></a>

The production examples fix quadratic galaxy bias. This ΛCDM study instead
varies a separate $b_2$ between −3 and 3 in each of the eight lens bins.
An independent 39-parameter Fisher forecast at nonzero quadratic bias
supplies 25 focused rows. Another 25 come from the priors. Both projections
use cap 225, radial boost 4 and the same galaxy–shear prediction.

FKEM adds a non-Limber correction for linear density to the nonlinear Limber result.
The SVD method instead expands the square root of the equal-redshift galaxy
power as a sum of functions of wavenumber times functions of redshift.
The rank is the number of terms retained. Its unequal-redshift power uses
a geometric-mean approximation. The production choice $b_2=0$ in every bin
disables the nonlinear galaxy-bias correction, including the derived tidal
and third-order terms. The derivatives here use nonzero fiducials in all bins.

![FKEM and rank-16 SVD clustering at matched cap 225 with eight independent quadratic biases](figures/nonlimber_bias/bias_comparison.png)

All 25 focused and all 25 broad draws give $\Delta\chi^2<0.2$ for FKEM
versus rank 16. The largest distances are $1.2\times10^{-4}$ and 0.020,
respectively. For rank 5 versus rank 16 the maxima are $2.7\times10^{-9}$
and $1.3\times10^{-4}$. The contours marginalize the remaining coordinates
of this bounded 39-parameter forecast. The SVD placed a positive floor on
up to 6.9% of the grid entries before taking the square root. Interleaved
MPI logs leave the affected rows unidentified. Agreement between the
projections alone cannot establish the physical validity of the bias model.
[Three comparisons](figures/nonlimber_bias/bias_comparison.json).

**Step 1:** Use a fresh output directory. Check the model settings and compare the five-point bias derivatives at two step sizes.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study preflight --cap 225 --output /tmp/roman_fourier_bias
```

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study steps --cap 225 --output /tmp/roman_fourier_bias
```

**Step 2:** Compute the 39-parameter Fisher matrix, draw both samples and obtain their marginalized contours.

```bash
mpirun -n 2 --bind-to none python -m mpi4py projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study fisher --mpi --cap 225 --output /tmp/roman_fourier_bias
```

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study points --cap 225 --output /tmp/roman_fourier_bias
```

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study contours --cap 225 --output /tmp/roman_fourier_bias
```

**Step 3:** Compare the three projections on all 50 models.

```bash
mpirun -n 2 --bind-to none python -m mpi4py projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study compare --mpi --cap 225 --output /tmp/roman_fourier_bias
```

**Step 4:** Redraw using the saved points, distances and contours.

```bash
python projects/roman_fourier/tests/data_vector/test_nonlimber.py --bias-study redraw-comparison --output projects/roman_fourier/tests/data_vector/figures/nonlimber_bias
```

<a name="nonlimber_grid"></a>**The non-Limber radial grid.**

The highest source and lens bin ends at redshift 3.99 with about 10% of its
peak density. In the project's direct Bessel integration test at multipole
180, boost 1 and an endpoint of 4 overestimated the magnitude of the
highest-bin galaxy–shear correction by about 50%. Boost 4 reduces the
radial spacing near this edge from 0.067 to 0.017 in redshift. Extending
the grid to 5 also captures the low-wavenumber part of the transform
at the lowest bands. These controls change distinct numerical errors.
The [fiducial endpoint comparison](../refreeze_record_20261119.json)
records the earlier survey configuration. The endpoint checks
exercise FKEM and the low-rank engine under both NLA and TATT.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_nonlimber_endpoint.py
```

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector") and rebuilds a table only when its group changes. The test
walks a ladder of sectors in one process: three steps each of
cosmology, intrinsic alignment, the shared source and lens photo-z
shifts and shear calibration. Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. Returning to the final point after a
step that moves every sector at once must reproduce the stored vector
and $`\chi^2`$. Each shear-calibration step must rescale the
prediction by the analytic factor $`(1+m_i)(1+m_j)`$ to a relative
error of $`10^{-12}`$, where $`m_i`$ and $`m_j`$ are the multiplicative
shear calibrations of source bins $`i`$ and $`j`$. An identical update
must preserve the vector bit for bit.

| 3x2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes, so its steps
exercise the FAST-PT tables that NLA never uses.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the cache checks.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

To run only the NLA case, use this alternative:

```bash
python -m pytest -s -v \
  projects/roman_fourier/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### Setting sequences <a name="setting_sequences"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences):
change settings in an initialized likelihood, as a notebook does
between evaluations, and compare the prediction bit for bit with a
fresh process that saw only the final settings. When a change would
invalidate the loaded data layout, the test instead checks the native
refusal that names the required reinitialization.

The sequences start from the cosmic-shear example (eight source bins)
and the 3x2pt example (eight lens bins), in NLA and TATT. They change
the redshift bin counts, intrinsic alignment, galaxy bias, the linear
or nonlinear power selection and the `antilles-2` baryonic-feedback
scenario. They also rebuild the 2x2pt model and check that a second
model begins from its own settings in the same process.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Read each `change` line for the operation and its arguments. For a
supported update, the number of entries and `in-process == fresh` compare
the current vector with an independent process at that setting. A
rejected change passes only when the child exits with an error and the
test finds the required diagnostic. The summary prints that message.


To list the exact selectable node IDs without evaluating a model:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/roman_fourier/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` clears this project's verbose default for discovery.
Copy a printed `file::class::method` after `pytest -s -v`, using the
project path shown above.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Fourier band powers evaluate fixed band centers and do not use the real-space
adaptive multipole-block early exit. Changing only the configured clustering
and galaxy–shear tolerances (0.002 and 0.01) must leave their predictions
bitwise unchanged; this checks the implementation state. Accuracy of the
chosen finite non-Limber cap is assessed by full-covariance $\Delta\chi^2$
on Fisher-focused points; runtime choices use saved paired timings in the
[cap comparison](#nonlimber_checks).
Broad-prior tails guide postprocessing. The derivative tests disable both
exits. The separate Limber-switch checks in that section score a different
change to the projection.

At the 25 focused points, cap 225 with radial boost 4 differs from cap 1000
with boost 8 by at most $\Delta\chi^2=0.025$. A lower cap has not been
tested for this MCMC choice.
[Focused cap comparison](figures/fkem_focused_cap1000_radial8_stability600.npz)

**Step 1:** Run the independent tolerance, stencil and return-to-baseline checks.

```bash
python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

The forced-cap FKEM regression fails for the physical $w_0$ column: its
five-point fourth-difference statistic is 0.0079 at cap 150, above the
0.005 bound. It is 0.0081 at cap 200. For $w_a$ it is 0.0033 at each cap.
The 10% comparison between caps passes, as does rank-5 SVD versus FKEM at
matched caps. This statistic includes smooth fourth-order curvature as well
as numerical variation. The [production FoM screen](#fom_ladder_results)
uses cap 225 and measures a separate quantity.
[Stencil coordinates, settings and measurements](figures/derivative_handoff.json).

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a separate CAMB prediction at 25 broad and 25
focused joint cosmology–nuisance points per probe. Both use the same
$H_0$, HMCode2020 prescription, mask and survey precision. EMUL2 supplies
its own distances, matter power, sound horizon and $\sigma_8$. The selected
likelihoods use total matter. Differences can arise from the emulated
physics, wavenumber coverage and extrapolation.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The EMUL2 comparisons also apply the background emulator's support limits
$`w_0\geq-1.35,\; w_0+w_a\leq-0.7`$ and the matter-power comparison's
CAMB $`\sigma_8`$ window $`[0.6,1.0]`$. The native forecast uses the
analysis priors. The emulator-specific focused table preserves the rows
that meet the extra support cuts and records the weighted replacements.
[EMUL2 configuration](../../EXAMPLE_EMUL2_EVALUATE3.yaml)

### Saved comparison figures <a name="emulator_figures"></a>

Open symbols show broad draws and filled symbols show focused draws.
Solid and dashed curves show the 68% and 95% nuisance-marginalized Fisher
regions. Both benchmarks use one massive neutrino with total mass 0.06 eV,
the MCMC CAMB settings (1.05/10/10), native level 0, unit local factors, cap 225
and a radial boost of 4. All 100 coordinate-matched pairs were finite
and inside the support cuts. Each row contains 25 draws.

| Probe and draws | Median Δχ² | Maximum Δχ² | Δχ² < 0.2 | Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.92 | 2.6×10⁴ | 4 | 13 |
| Shear, focused | 0.15 | 0.72 | 17 | 25 |
| 3×2pt, broad | 39 | 8.0×10⁴ | 0 | 0 |
| 3×2pt, focused | 0.97 | 3.0 | 0 | 13 |

Every focused joint discrepancy exceeds 0.2; the median is 0.97. Shear
passes at 17 of its 25 focused points. These are
EMUL2–CAMB differences at matched MCMC settings. The dedicated native
check instead changes only integration settings.
[Prediction distances, table hashes and figure inputs](figures/emulator_precision.json)

**Cosmic shear**

![Roman Fourier cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Full 3×2pt**

![Roman Fourier 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5, the pytest wrapper of this comparison in `test_emul2.py`, reads the
saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls.

**Physics guard.** Each benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

The shear calibration uses 540 unmasked data rows and 25 differentiated
parameters. The full 3×2pt calibration uses 1,359 rows and 33 parameters.
Each uses its own precision matrix and nuisance priors.

Each CPL probe has 25 broad-prior and
25 focused draws. All 25 shear or 33 joint cosmology and nuisance coordinates vary
together. The hybrid-specific focused tables keep rows inside the emulator’s training
domain. This replaced three shear draws and two joint draws by other supported
draws from the same weighted forecast samples. The full native-accuracy banks
keep the original draws.
[Shear selection](../fisher_reference/focused_25_emulator_provenance.json) ·
[Joint selection](../fisher_reference/3x2pt/focused_25_emulator_provenance.json). A physics mismatch against the
specified source or saved reference stops startup.

### Running the comparison <a name="emulator_running"></a>

Run from activated Cocoa. The installed emulator weights are the default.
To select another candidate, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`.
The model checkout must contain
`emulmps/w0wa_mead2020/emulator_mead2020.keras` and its `metadata.joblib`.

Use the four OpenMP threads and single BLAS thread from
[Running the tests](#run_tests). Choose one route:

- Pytest

      python -m pytest -s -v projects/roman_fourier/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/roman_fourier/tests/compare_emulator_camb.py --advisory \
        --output projects/roman_fourier/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/roman_fourier/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_fourier/tests/compare_emulator_camb.py --mpi --advisory

For full 3×2pt, add `--probe 3x2pt`. In the serial command also change
the output directory from `emulator_check/shear` to `emulator_check/3x2pt`.
Omit `--advisory` to enforce the standalone threshold of $`\Delta\chi^2 < 0.2`$.
Use `--limit` to set another threshold. A custom draw uses `--models`
and `--seed`.

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

Redraw the serial run above from its saved points, distances and contours:

```bash
python projects/roman_fourier/tests/compare_emulator_camb.py --plot-only projects/roman_fourier/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares a contour
calibration for one benchmark. It runs the [quick FoM screen](#fom-convergence)
and draws bounded samples. The native comparison points and the
emulator-specific supported rows are recorded separately.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher; on Linux, use the `mpirun` options of that section.

**Step 1:** Compute a candidate reference for one probe.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_fourier/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/roman_fourier/chains/fisher_reference_candidate/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_fourier/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --save-fisher-contours \
        --output projects/roman_fourier/chains/fisher_reference_candidate/3x2pt

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step 2:** Review the candidate calibration against the probe's physics,
selection and priors before installing its contour files. Preserve the saved
joint comparison points and their provenance separately.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the setting in bold in the
[ladder below](#fom_ladder_results):

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 2 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` | 4 | 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50), and it turns the non-Limber early exit off for
every derivative, because a switch multipole that moves with the
parameters puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The full Fisher baseline starts from the MCMC settings for CosmoLike and CAMB.
Every derivative disables both early exits and keeps the non-Limber cap
of 225. All local multipliers stay at 1. The radial boost stays at 4 and the power-redshift refinement stays at 2.
CAMB requests a maximum transfer wavenumber of 10 Mpc⁻¹ at every stage.
Its effective limits are 20, 20, 30 and 40 Mpc⁻¹ in table order.
[FoM driver](../check_fom_convergence.py) · [Non-Limber checks](#nonlimber_tolerance)

### Reading the FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs individually at a 1% tolerance.
The pairs are $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy free, and
$`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The fixed case
removes the dark-energy rows and columns before Fisher inversion.

The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change from the
preceding row across the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear | 3×2pt |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 1.05/10 | — | — |
| **2** | **1** | **2/50** | **0.089%** | **0.15%** |
| 3 | 2 | 3/75 | 0.078% | 0.14% |
| 4 | 3 | 4/100 | 0.0037% | 0.0040% |

Both probes select **native boost 2, integration level 1** for forecasts.
The next two refinements change every estimated FoM by less than 1%.

[Shear estimates and settings](../fisher_reference/fom_accuracy.tsv) ·
[3×2pt estimates and settings](../fisher_reference/3x2pt/fom_accuracy.tsv).

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters after the nuisance parameters are allowed
to vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$, where $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports three targets from the same Fisher matrix:

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial at $`w_0=-1`$, $`w_a=0`$: the standard
forecast runs at the Evaluate fiducial and removes the dark-energy rows
and columns before inverting the Fisher matrix. Gaussian prior curvature
enters the Fisher matrix, and prior bounds limit the stencil positions.

**Mechanism.** The test computes every derivative at the default
settings. To estimate numerical noise it takes fourth differences of the
five predictions used for each derivative. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. All steps fit inside the priors.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathrm{T}}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair; taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats derivative errors as centered and uncorrelated. At
each setting $`q`$, add the inverse-covariance-weighted noise estimates
from the same selected columns to the diagonal of the full baseline:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. Here the numerator uses the noise estimates at the refined
settings and the denominator uses the same columns at baseline derivative settings.
Only the baseline needs all derivatives. A small ratio change
estimates convergence within this noise model; it does not constrain
smooth shifts or errors in columns left unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

Run the default short global ladder for both probes. The radial boost
stays fixed and all three targets use the same full baseline Fisher
matrix. The shear-only calculation can use exact multiplicative-calibration columns.
The joint calculation also varies the galaxy biases and uses its own Fisher matrix.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment activated.

**Step 1:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_fourier/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_fourier/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_fourier/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_fourier/chains/fom_ladder/shear

**Step 3:** Reproduce the 3×2pt forecast with the same short global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_fourier/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_fourier/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_fourier/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_fourier/chains/fom_ladder/3x2pt

Each run writes its derivative controls, selected columns and estimates
to `fisher/fom_accuracy.tsv` and the accompanying settings files.

The [forecast notebook](../../EXAMPLE_EVALUATE1.ipynb) evaluates the 25-parameter
cosmic-shear case. Its dark-energy columns use physical $`w_0,w_a`$. The 3×2pt command runs the 33-parameter joint forecast, whose sampled dark-energy coordinates
are $`w_0,w_0+w_a`$.

## Appendix <a name="appendix"></a>



## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
Each `frozen_config_*.py` stores a complete resolved Cobaya configuration
and evaluation point. The YAML copies are for inspecting differences
from the live examples.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for [50 prior and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml` | Copies of the two CAMB example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_roman_fourier.dataset`,
the synthetic vector generated at freeze time
([why](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze. The `_meta` block of
`frozen/reference_chi2.json` records when the current references were
generated.

From the [activated Cocoa directory](#run_tests):

**Step 1:** Rebuild the snapshot.

    python ./projects/roman_fourier/tests/generate_frozen_reference.py --overwrite

It deletes and rebuilds `frozen/` from the current project, prints one
reference $\chi^2$ per configuration and variant (six values), and
rewrites the manifest. This step does not write the baryonic-feedback
vectors of `test_matter_power.py`, and it keeps the stored vectors of the
[N-random-models check](#nmodels_check). Regenerate the [two reference
archives](#nmodels_running) when their refined settings or input coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step 2:** Write the baryonic-feedback vectors.

    python ./projects/roman_fourier/tests/generate_frozen_reference.py --baryons

It evaluates each feedback method once, writes its vector and dataset
file under `frozen/data/`, and re-pins the manifest. Review the
printed $\chi^2$ values of both steps before committing: they become
the new references the tests compare against.
