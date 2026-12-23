# Tests

The Roman Fourier tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

```mermaid
flowchart TB
  A["tests/README.md: run both sectors"] --> B["data_vector/README.md"]
  A --> C["covariance/README.md"]
  B --> D["frozen/ + manifest_sha256.json: pinned inputs"]
  D --> E["Asserted checks: Δχ² drift, race conditions, caches"]
  D --> F["Advisory reports: accuracy, HMCode2020 vs EE2, emulators"]
  C --> G["Covariance build enabled"]
  G --> H["Covariance checks: algebra, quadrature, production"]
```

Frozen regressions read `frozen/`; numerical scans also use saved
parameter tables and hybrid checks read the production YAMLs. The
[data-vector guide](data_vector/README.md#cache_ladder) shows how to
compare cached and fresh predictions. The covariance sector builds
independent inputs and requires the covariance-enabled project.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)
4. [Installing CAMB with the halofit tolerance patch](#camb_patch)

## Running the tests <a name="running_tests"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

The w0waCDM 3×2pt examples and their test copies need Cocoa's CAMB
installation built with the halofit tolerance patch. The section
[Installing CAMB with the halofit tolerance patch](#camb_patch) shows how
to check the installation and how to reinstall CAMB with the patch.
A change of CAMB build can change the predicted spectra even when an example's
YAML is identical.

**Step 1:** activate Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** run the data-vector sector.

```bash
python -m pytest ./projects/roman_fourier/tests/data_vector
```

**Step 3:** enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_ROMAN_FOURIER_COVARIANCE
```

**Step 4:** compile the project.

```bash
source ./projects/roman_fourier/scripts/compile_roman_fourier.sh
```

**Step 5:** run the covariance sector.

```bash
python -m pytest ./projects/roman_fourier/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The sector
guides document the deliberate reference-update procedure and its limits.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

Hybrid examples can be checked without sampling:

**Step 1:** check configuration 1.

```bash
python ./projects/roman_fourier/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step 2:** check configuration 2.

```bash
python ./projects/roman_fourier/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

**Step 3:** check configuration 3.

```bash
python ./projects/roman_fourier/min/EXAMPLE_EMUL2_MINIMIZE3.py --check
```

## Slower numerical checks <a name="slower_checks"></a>

Two slower numerical checks have their own sections in the data-vector guide:

- [Hybrid-emulator accuracy test](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares EMUL2 and CAMB at 25 broad and 25 focused joint cosmology–nuisance draws per
  probe. The guide gives the measurements, figures and procedure for
  [regenerating the Fisher references](data_vector/README.md#fisher_reference_regeneration).
- [FoM convergence](data_vector/README.md#fom-convergence)
  explains how the quick screen and short global ladder test finite differences
  with both early exits disabled. The standard forecast varies CPL at
  $w_0=-1,w_a=0$. Its full baseline supports three targets, including
  the amplitude–matter constraint with dark energy fixed.

## Installing CAMB with the halofit tolerance patch <a name="camb_patch"></a>

The patch adds two settings to the nonlinear models of CAMB.
`halofit_tol` sets the tolerance of the search for the radius $`R`$ at
which $`\sigma(R)`$, the root-mean-square linear density fluctuation in
spheres of radius $`R`$, equals one. `HMCode_sigma_tol` sets the
relative error of the HMCode integral for $`\sigma(R)`$.

The test copies of the w0waCDM 3×2pt yamls,
[baseline_yamls/EXAMPLE_EVALUATE3.yaml](baseline_yamls/EXAMPLE_EVALUATE3.yaml)
and
[baseline_yamls/mcmc/EXAMPLE_MCMC3.yaml](baseline_yamls/mcmc/EXAMPLE_MCMC3.yaml),
set both. The check of the baseline yamls loads the CAMB that these
yamls name and fails when it lacks either setting. Stage 0 of the
end-to-end run and `check_end_to_end.sh` run this check; Stage 0 stops
the run when it fails.

The examples themselves,
[EXAMPLE_EVALUATE3.yaml](../EXAMPLE_EVALUATE3.yaml),
[mcmc/EXAMPLE_MCMC3.yaml](../mcmc/EXAMPLE_MCMC3.yaml) and
[post/EXAMPLE_POST3.yaml](../post/EXAMPLE_POST3.yaml), set the same two
values as the test copies: `halofit_tol: 1.0e-7` and
`HMCode_sigma_tol: 1.0e-6`. They therefore need the patched CAMB too.

The patch changes two files of CAMB: `fortran/halofit.f90` and
`camb/nonlinear.py`. A legacy CAMB build without this two-file patch
lacks the two fields and refuses the two keys in all five files above.
Such a build can report the same CAMB version number as a patched one, so
the version number does not show the patch. Check the two fields on
`camb.nonlinear.Halofit` instead, as the steps below do.

**Checking the installation.** We assume the Cocoa Conda environment is
active, the shell is Bash, and the current folder is `cocoa/Cocoa/`. On
a cluster, such as the University of Arizona cluster (Puma), run these
steps on the login node before submitting a job.

**Step :one:**: Activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Run the cheap checks of the end-to-end run; the check of
the baseline yamls is one of them. It looks for both fields,
`halofit_tol` and `HMCode_sigma_tol`, on a `camb.nonlinear.Halofit`
object.

```bash
source projects/roman_fourier/tests/data_vector/check_end_to_end.sh
```

Without the patch, the script reports the check `accuracy_run.py baseline`
as failed and prints the path of its log. The log names the missing
settings and asks for a CAMB rebuild with `PATCH_CAMB_HALOFIT_TOLERANCE=1`.

**Reinstalling CAMB.** `setup_camb.sh` applies the patch only when it
clones CAMB, so a reinstall starts from a new clone. Run these steps from
the same folder.

**Step :one:**: Check that `set_installation_options.sh` sets the key
below, without a `#` in front of it.

    [Adapted from Cocoa/set_installation_options.sh shell script]
    export PATCH_CAMB_HALOFIT_TOLERANCE=1

**Step :two:**: Reload Cocoa, so the shell reads the key.

```bash
source start_cocoa.sh
```

**Step :three:**: Ask for a new clone. With this key, `setup_camb.sh`
first deletes the folder `external_modules/code/CAMB`.

```bash
export OVERWRITE_EXISTING_CAMB_CODE=1
```

> [!Warning]
> Step :four: deletes every local change inside `external_modules/code/CAMB`.

**Step :four:**: Download and patch CAMB.

```bash
source ./installation_scripts/setup_camb.sh
```

**Step :five:**: Compile CAMB.

```bash
source ./installation_scripts/compile_camb.sh
```

**Step :six:**: Remove the key from the shell, so a later
`setup_camb.sh` in this shell does not delete the new clone.

```bash
unset OVERWRITE_EXISTING_CAMB_CODE
```

Then repeat the check of the installation above.
