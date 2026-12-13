# Proposal

## Why

Issue #125: no analysis name contains forecast, predict, cross, or ccm, so the two standard nonlinear time-series
methods that read a delay embedding are missing:

- local nearest-neighbour (analogue) prediction in a delay embedding, with prediction skill against horizon
- convergent cross mapping (Sugihara et al. 2012, Datseris and Parlitz, Code 7.2), with skill against library size

The Time series chapter writes both by hand with `scipy.spatial.cKDTree`. The issue records a note on direction. In
drive-response runs the embedding of the response estimates the drive (skill 0.58), while the embedding of the drive
fails (skill 0.02). That is the reading of Sugihara et al., and the text of Datseris and Parlitz states the opposite,
so the library must fix one reading and document it.

The problem still holds on the current code, after the archived refactor `simplify-user-specs`. The public names of
`skcomplex.core.analysis` that contain forecast, predict, cross, ccm, or surrog are only `SurrogateTestResult` and
`surrogate_test`. `embedding` has the kinds `'delay'` and `'false-nearest-neighbors'` alone, and rejects a source of
more than one series. The prediction of `identify(method='reservoir')` fits a model and is no analogue prediction.

## What Changes

- `embedding` gains the kind `'prediction'`. It embeds one series, splits it into a library and a test share, and
  predicts every test point `horizon` steps ahead by the distance-weighted mean of the futures of its
  `dimension + 1` nearest library neighbours, the simplex projection of Sugihara and May (1990), computed by
  `kedm.simplex`. The result holds the horizons and the skill at each, the Pearson correlation of the predicted and
  the observed values, and their root mean squared error.
- `embedding` gains the kind `'cross-mapping'`. It embeds every series of a source of two or more, and for every
  ordered pair estimates one series from the neighbours in the embedding of the other, over random libraries of
  growing size, computed by `kedm.ccm`. The result holds the library sizes and a skill array whose entry `[i, j, k]` is the mean skill of
  estimating series `i` from the embedding of series `j` with the `k`-th library size. A skill that grows with the
  library size and saturates high reads as series `i` driving series `j`, the reading of Sugihara et al.
- Both kinds take the delay and the dimension as `'delay'` does, chosen by the auto mutual information and the false
  nearest neighbours when not given. A point is never its own neighbour. There is no Theiler window: the setting
  `exclusion` is not accepted and raises `AnalysisError` that lists the settings of the kind, since kEDM excludes only
  neighbours at distance zero, the library and the test share of prediction are disjoint in time, and the docstring
  tells users of cross mapping to choose a delay past the autocorrelation time, the usual guard against close
  neighbours in time.
- On Linux aarch64, where kEDM publishes no wheel, the dependency is skipped by an environment marker and both kinds
  raise `AnalysisError` that names kEDM and the platform. Every other part of the library, and the other kinds of
  `embedding`, keep working there, so the supported platforms do not narrow.
- `embedding` gains `random_state`, the seed of the random libraries of cross mapping.
- `EmbeddingResult` gains the fields `horizons`, `library_sizes`, `skill`, and `error`, `None` for the other kinds.
- Not breaking. The kinds `'delay'` and `'false-nearest-neighbors'` keep their results.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `dynamical-invariants`: analogue prediction skill against horizon and convergent cross mapping against library
  size, both on delay embeddings. The existing requirement on delay embeddings stays as it is, so the delta adds
  requirements.

## Impact

- Code: `src/skcomplex/core/analysis/_embedding.py`, and `tests/core/analysis/test_embedding.py`.
- Configuration: `pyproject.toml`, `pdm.lock`, the runtime dependencies of the Project Profile of
  `openspec/constitution.md`, and the platform paragraph of `README.md`, which names the two kinds that need kEDM.
- Docs: the Time series and information section of `docs/overview/user_guide/analyse.md`, with a runnable cross
  mapping of two coupled logistic maps and the direction of cross mapping stated once.
- Dependencies: adds the runtime dependency `kedm>=0.10.1` (kEDM, MIT, last release 0.10.1 of 2026-01-14, wheels
  for CPython 3.10 to 3.14 on manylinux x86_64 and macOS 11 arm64, requiring only `numpy>=1.24`), imported on first
  use through `load_module`, and relocks with PDM. kEDM is the Kokkos implementation of the Sugihara lab's cppEDM
  reference (simplex, S-map, CCM). `pyEDM` is rejected for its non-commercial UCSD licence, and the other libraries
  surveyed are recorded with their verdicts in design.md. kEDM publishes no wheel for Linux on aarch64 and no source
  distribution, so it is required with the marker `platform_machine != 'aarch64' or sys_platform != 'linux'`, and the
  Platforms line of the Project Profile stays as it is.
