# Design

## Context

`embedding` in `src/skcomplex/core/analysis/_embedding.py` has the kinds `'delay'` and `'false-nearest-neighbors'`,
checked by `_get_kind_params` against `KINDS`. It reads one series, chooses the delay at the first minimum of the auto
mutual information when `delay` is `None`, and the dimension by false nearest neighbours when the setting `dimension`
is `None`. `_delay_embedding(values, dimension, delay)` gives the points with the earliest value first, and
`_false_nearest_neighbors` already queries `scipy.spatial.cKDTree`. `EmbeddingResult` holds `labels`, `delay`,
`dimension`, `points`, `mutual_information`, and `false_neighbors`. Heavy analysis libraries are imported on first use by
`load_module` of `_utils.py` and listed under `DEP002` of the deptry settings in `pyproject.toml`. See proposal.md for
the motivation.

## Goals / Non-Goals

**Goals:**
- Simplex prediction skill against horizon of one series, computed by kEDM.
- Convergent cross mapping skill against library size of every ordered pair of two or more series.
- One documented reading of the direction of cross mapping.

**Non-Goals:**
- S-maps, the locally weighted linear maps of Sugihara (1994), and the nonlinearity test that compares their skill
  across localisation. kEDM's `smap` gives them, so they can follow as a setting `theta` of `'prediction'`.
- Cross mapping with a lag between the series, multiview embedding, and partial cross mapping.
- Significance of a cross-map skill. A user tests it with `surrogate_test` of `add-fourier-surrogates`, whose
  Fourier surrogates keep the autocorrelation that a shuffle destroys.

## Decisions

- **kEDM computes both methods, and `_embedding.py` holds only the adapter.** The constitution takes a capability from
  a mature library when one fits. `kedm` 0.10.1 (2026-01-14, MIT) is the Kokkos port of the Sugihara lab's cppEDM
  reference, validated against its test data, and gives `simplex`, `eval_simplex`, `smap`, `ccm`, and `xmap` on plain
  NumPy arrays. It is added as a runtime dependency, since `skcomplex.core.analysis` uses it, and is imported on first
  use with `load_module('kedm')`, as `antropy` and `dit` are, because its import loads an OpenMP runtime and sets
  `OMP_PROC_BIND` when unset. The adapter casts each series to a contiguous `float32` array, the precision kEDM
  computes in, and calls kEDM once per horizon or per ordered pair.
- **Kinds of `embedding`, not new analyses.** Both methods read a delay embedding with the delay and the dimension
  that `embedding` already chooses, and the project takes a variant as a kind. A new `cross_mapping` or `forecast`
  function would repeat the choice of delay and dimension and split one concept. Cross mapping lifts the
  one-series check for its own kind only. kEDM's own `edim`, which picks the dimension by simplex skill, is not used,
  so the dimension has one source, the false nearest neighbours of `embedding`.
- **Settings.** `KINDS` gains `'prediction': {'dimension': None, 'threshold': 0.01, 'horizons': 10, 'test': 0.5}` and
  `'cross-mapping': {'dimension': None, 'threshold': 0.01, 'library_sizes': None, 'n_libraries': 20}`. `horizons` is
  the largest horizon, so the horizons run from 1 to it. `library_sizes` is `None` for ten sizes spaced geometrically
  from `(dimension - 1) * delay + dimension + 2` to the length of the series, or a list of sizes. A size counts time
  steps of the series, as kEDM, cppEDM, and pyEDM count it. `n_libraries` is the `sample` of `kedm.ccm`.
- **Prediction.** The first `1 - test` share of the series is the library and the rest the test share, so the two
  are disjoint in time. For every horizon `h` the adapter calls `kedm.simplex(library, test, E=dimension, tau=delay,
  Tp=h)` and compares the predictions with the observed test values `h` steps after the last coordinate of each delay
  point, giving the Pearson correlation and the root mean squared error with NumPy. kEDM weights the `dimension + 1`
  nearest library points by `exp(-d / d_1)` with `d_1` the nearest distance, as Sugihara and May (1990) do.
- **No Theiler window.** Decided on 2026-12-07. kEDM drops every neighbour at distance zero, which keeps a point
  from being its own neighbour in cross mapping, and has no wider exclusion. The setting `exclusion` of the first plan
  is dropped rather than reimplemented around kEDM: prediction already holds the library and the test apart in time,
  and in cross mapping close neighbours in time are guarded by a delay past the autocorrelation time, which the
  docstring states. Passing `exclusion` raises `AnalysisError` that lists the settings of the kind, so no setting is
  silently ignored. A Theiler window can follow as a setting once kEDM offers one.
- **Platforms without a wheel.** Decided on 2026-12-07. kEDM publishes wheels for Linux on x86_64 and macOS on arm64
  only, and no source distribution. It is a runtime dependency with the marker `platform_machine != 'aarch64' or
  sys_platform != 'linux'`, so installing the package on Linux aarch64 succeeds without it. There `load_module('kedm')`
  fails, and the kinds `'prediction'` and `'cross-mapping'` raise `AnalysisError` that names kEDM, the platform, and
  the two platforms with wheels. The other kinds of `embedding` and the rest of the library keep working, so the
  Platforms line of the Project Profile does not narrow. Rejected: narrowing Linux to x86_64 for two kinds of one
  analysis, and a second NumPy implementation of simplex and CCM, which would be a second way of computing one result.
- **Time alignment.** A delay point is labelled by the time of its last coordinate, so the target of a prediction at
  horizon `h` and the estimated value of cross mapping are read at that time, as kEDM does with `Tp`. This keeps the
  estimate causal and matches Code 7.2 of Datseris and Parlitz.
- **Direction.** Entry `[i, j, k]` is the skill of estimating series `i` from the embedding of series `j`, the value
  of `kedm.ccm(values[:, j], values[:, i], ...)` at the `k`-th size. Under the reading of Sugihara et al., a high and
  converging entry means `i` drives `j`, since the response carries the drive in its attractor. The issue measured
  0.58 for the drive from the response and 0.02 the other way, and the scenario on coupled logistic maps pins the same
  order. The text of Datseris and Parlitz states the opposite, and the user guide says once which reading the result
  follows.
- **Delay and dimension of several series.** Cross mapping uses one delay and one dimension for every series. When
  they are not given, `embedding` chooses them for every series as `'delay'` does and takes the largest of each, and
  the result records them.
- **Seed.** `embedding` gains `random_state`, read with `check_random_state` of `skcomplex.core.types`. kEDM takes an
  integer `seed` and draws from its hardware entropy when the seed is 0, so the adapter draws one seed per ordered
  pair from `rng.integers(1, 2**31 - 1)` in row-major order of the pairs, and the same `random_state` gives the same
  libraries.
- **Libraries surveyed, as the constitution requires.** Release dates and files were read from the PyPI JSON API on
  2026-12-07, and the 24-month limit runs back to 2024-12-07.

  | Library | Latest release | Licence | Wheels | Runtime dependencies | Verdict |
  | --- | --- | --- | --- | --- | --- |
  | `kedm` (kEDM) | 0.10.1, 2026-01-14 | MIT | CPython 3.10 to 3.14 and 3.14t, manylinux_2_27 x86_64 and macOS 11 arm64, no sdist | `numpy>=1.24` | Chosen. Simplex, S-map, and CCM of the cppEDM reference, seeded, no new transitive packages |
  | `pyEDM` | 2.5.8, 2026-11-16 | UCSD licence, education, research, and non-profit use only | pure Python | `numpy`, `scipy`, `scikit-learn`, `pandas>=2.0`, `matplotlib>=3.7` | Rejected by the user. The licence would bind every user of this MIT package |
  | `pyspi` | 3.0.1, 2026-11-30 | GPL-3.0-or-later | pure Python | `pyEDM>=2.5`, `mne`, `statsmodels`, `tslearn`, and ten more | Rejected. Its CCM is pyEDM's, so it carries pyEDM's licence and a large tree |
  | `causal-ccm` | 0.4.0, 2023-07-12 | MIT | sdist only | none declared | Rejected. Beyond the 24-month limit, CCM only |
  | `skccm` | 0.2.dev, 2017-07-23 | MIT | sdist only | none declared | Rejected. Beyond the limit, development release |
  | `skedm` | 0.0.3, 2017-04-14 | MIT | sdist only | none declared | Rejected. Beyond the limit |
  | `pyccm` | 0.4, 2015-03-21 | BSD | sdist only | none declared | Rejected. Beyond the limit |
  | `edmpy` | 0.2, 2020-03-03 | MIT | pure Python | none declared | Rejected. Beyond the limit |
  | `edm` | 0.0.4, 2018-11-01 | GPL-2.0 | sdist only | none declared | Rejected. An unrelated package of the same name, beyond the limit |
  | `tigramite` | 5.2.10.1, 2026-01-14 | GPL-3.0-or-later | pure Python | `numpy`, `scipy`, `six` | Rejected. Causal discovery by PCMCI, no simplex projection or cross mapping |
  | `teaspoon` | 1.6.3, 2026-11-06 | not declared | pure Python | 27 packages, among them `gudhi`, `ripser`, `POT`, `sympy`, `pandas` | Rejected. Topological signal processing, no simplex projection or cross mapping |
  | `nolds` | 0.6.3, 2025-11-30 | MIT | pure Python | `numpy`, `future`, `setuptools` | Already a dependency, but has no prediction or cross mapping |
  | `sktime`, `dysts` | 1.3.0, 2026-11-08, and 1.0, 2026-11-09 | BSD-3-Clause and MIT | pure Python | `pandas`, `scikit-base`, and `tqdm` | Rejected. Forecasting interfaces and chaotic benchmark systems, no EDM methods |

## Risks / Trade-offs

- [kEDM publishes wheels only for Linux on x86_64 and macOS on arm64, and no source distribution] → The two platforms
  CI runs on are covered for every supported Python. On Linux aarch64, such as a container on Apple silicon, the
  marker skips kEDM, the two kinds raise a named error, and the installation docs state it. A request for aarch64
  wheels or a source distribution is opened upstream.
- [kEDM's CCM holds the full distance matrix of a pair, `float32` of `n` squared] → 10,000 time steps take 400 MB per
  pair. The docstring states the memory in the length of the series and the cost in the number of series, `n (n - 1)`
  ordered pairs.
- [libgomp hangs kEDM in a process forked after kEDM ran, as its documentation warns] → The tests run in one process,
  and the docstring tells users of `multiprocessing` to start workers with `spawn`.
- [kEDM computes in `float32`] → Skills are correlations compared to one or two decimals in the scenarios, which
  single precision meets. The result stores them as `float64`.
- [Strong coupling synchronises the series, and then both directions cross map well] → The docstring states this
  limit of the method once.
- [Skill is a correlation and is NaN when a prediction is constant] → The result keeps the NaN, and the root mean
  squared error stays defined.

## Open Questions

- The choice to read `[i, j]` as "`i` drives `j`" instead of storing the transposed array is a convention of the result
  only. It can be flipped before release without changing the methods or the tasks.
- Settled on 2026-12-07: Linux aarch64 stays supported, with the two kinds unavailable there until kEDM publishes an
  aarch64 wheel or a source distribution.
