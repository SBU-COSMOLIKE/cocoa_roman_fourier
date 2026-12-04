# Covariance tests

These tests require the optional covariance build. Follow the
[project build instructions](../../README.md#computing_covariances): unset
`IGNORE_COSMOLIKE_ROMAN_FOURIER_COVARIANCE` after activating Cocoa and rebuild.
With the default data-vector-only build this sector reports skips; the
separate `tests/data_vector` suite remains available.

The sector runs the shared
[project forecast check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#cov_forecast_check)
against this project's galaxy/shear forecast adapter and compiled
covariance bindings, with this project's redshift files and catalog
inputs. The independent component references live in
[LSST Y1's covariance suite](https://github.com/CosmoLike/cocoa_lsst_y1/blob/main/tests/covariance/README.md);
use the [covariance notebook](../../EXAMPLE_EVALUATE_COVARIANCE.ipynb)
for full matrices and numerical refinement. The
[data-vector tests](../data_vector/README.md) check likelihood signals
and stored reference values separately.

We assume Cocoa is installed, users have run `conda activate cocoa`, the
shell is Bash and the current folder is `cocoa/Cocoa`.

**Step :one:** Activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Enable Roman Fourier and its covariance bindings.

```bash
unset IGNORE_COSMOLIKE_ROMAN_FOURIER_CODE IGNORE_COSMOLIKE_ROMAN_FOURIER_COVARIANCE
```

**Step :three:** Build the Roman Fourier interface.

```bash
source projects/roman_fourier/scripts/compile_roman_fourier.sh
```

**Step :four:** Run the covariance checks in a fresh process with eight OpenMP threads available and one BLAS thread.

```bash
OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 COCOA_TEST_OMP_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pytest -sv projects/roman_fourier/tests/covariance
```
