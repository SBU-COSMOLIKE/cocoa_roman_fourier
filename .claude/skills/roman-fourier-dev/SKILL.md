---
name: roman-fourier-dev
description: >-
  Use for any work in Cocoa/projects/roman_fourier: likelihoods, yamls,
  notebooks, tests, scripts, READMEs, emulators and FoM checks. Roman Space
  Telescope 3x2pt forecast in Fourier space.
---

# Roman Fourier (roman_fourier)

Synthetic Roman 3x2pt forecast in Fourier space: tomographic $C_\ell$ for
cosmic shear, galaxy-galaxy lensing and galaxy clustering. The examples
explicitly load `roman_example.dataset`. The [README](../../../README.md) covers
running the project, baryonic feedback, hybrid emulators, tests, covariances
and notebooks.

## Files an agent needs

- likelihood/: `_cosmolike_prototype_base.py` plus three combos
  (`cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`), each a .py + .yaml pair,
  with `params_lens.yaml` and `params_source.yaml`. The yaml headers document
  every accuracy key with its measured convergence.
- EXAMPLE families: at the project root, `EXAMPLE_EVALUATE1-3` (1 with a
  notebook), `EXAMPLE_EVALUATE_COVARIANCE.*` and the hybrid
  `EXAMPLE_EMUL2_EVALUATE1-3`; in mcmc/, `EXAMPLE_MCMC2-3` (there is no
  MCMC1), `EXAMPLE_EMUL2_MCMC1-3` and the `EXAMPLE_EMUL2_NAUTILUS1-3`
  drivers; in min/, `EXAMPLE_EMUL2_MINIMIZE1-3`; in prof/,
  `EXAMPLE_EMUL2_PROFILE1-3`; in post/, `EXAMPLE_POST1-3` (CAMB reweighting
  of the EMUL2 chains). Configuration 3 samples w0waCDM dark energy;
  configurations 1-2 fix w = -1.
- interface/: `interface.cpp`, the compiled stub
  `cosmolike_roman_fourier_interface.py` and one wrappers module
  `cosmolike_roman_fourier_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) covers data-vector checks,
  covariance checks and optional studies. Fiducial regressions read the
  manifest-verified `frozen/` snapshot. Parameter-space checks also resolve
  the live examples and use named point tables or Fisher references. Run
  the two test sectors in separate Python invocations.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the forecast covariance.
- Data-vector notebooks live in `notebooks/`, not at the project root
  (README); the covariance notebook stays at the root.

## Differences from lsst_y1, with their reasons

- Fourier data vector: no real-space Legendre sums, and no `combo_xi_gg` or
  `combo_xi_ggl` splits.
- `accuracyboost: 2.0` with `pk_z_refinement: 2`: the z nodes of the P(k)
  tables need 4x the boost-1 nodes (3x2pt chi2 moves by 0.25, 0.030, 0.002
  from 1x to 2x, 4x, 8x nodes), and the C-FAST-PT tables need boost 2 to keep
  the cfastpt-vs-FAST-PT check inside the 0.2 band (combo yaml headers; do
  not lower them — README "Minimum accuracy parameters").
- `nonlimber_accuracyboost: 4.0` and `nonlimber_zmax: 5.0`: the highest bin's
  n(z) ends at z = 3.99, between boost-1 radial nodes, where its non-Limber
  C_gs correction is off by up to 50% (combo yaml headers,
  tests/data_vector/README.md).

## Shared guidance

- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Prefer these samples to a sample of a check's own:
  points far from the fiducial usually belong to the N-models check.
  Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  both early exits disabled. Use a short global High/Higher/Highest ladder
  and the approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
