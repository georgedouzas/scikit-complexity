# Design

## Context

`surrogate_test` in `src/skcomplex/core/analysis/_surrogates.py` reads the source with `_read_series`, checks
`alternative`, `n_surrogates`, and `analysis`, and builds every surrogate inline as
`np.column_stack([rng.permutation(column) for column in values.T])`. `_measure` reads the attribute of the result of
the analysis. Other analyses take a variant as `kind` with its settings in `kind_params`, checked by
`_get_kind_params` of `_base.py` against a module constant `KINDS`. See proposal.md for the motivation.

## Goals / Non-Goals

**Goals:**
- Four kinds of surrogate behind one `kind` option, with the shuffle unchanged.
- Univariate tests of nonlinearity and multivariate tests of coupling that keep the autocorrelation of each variable.

**Non-Goals:**
- Twin surrogates, cycle-shuffled surrogates, and the truncated Fourier or wavelet surrogates of fields.
- End-point matching that trims a series so its first and last values agree. The docstring states that a large jump
  between them leaks power into high frequencies.
- Surrogates of a whole ensemble of runs.

## Decisions

- **`kind` and `kind_params` on `surrogate_test`.** The project takes a variant as a string option with a dict of its
  settings. `KINDS = {'shuffle': {}, 'fourier': {'joint': False}, 'aaft': {'joint': False}, 'iaaft': {'joint': False,
  'n_iterations': 100}}`. A boolean `phases=True` or a separate `fourier_test` would split one concept, the null
  hypothesis that the surrogates encode.
- **One private function per kind, chosen from a dict.** `_shuffle`, `_randomize_phases`, `_adjust_amplitudes`, and
  `_iterate_amplitudes` each take `(values, rng, params)` and return one surrogate array of the same shape, and a
  `GENERATORS` dict keyed by kind picks one. The loop over surrogates stays one line in `surrogate_test`.
- **Phases.** `_randomize_phases` takes `np.fft.rfft` along the time axis and adds a uniform phase in `[0, 2 pi)` to
  every coefficient but the mean, and the Nyquist one for an even length, then inverts with `irfft(n=len)`. Under
  `joint=True` one row of phases is drawn and added to every column, so the phase differences between variables, and
  so the cross-spectra, stay. Under `joint=False` one row per column is drawn.
- **AAFT and IAAFT.** AAFT orders sorted Gaussian draws by the ranks of the data, randomises their phases, and puts
  the sorted data back in the order of the result. IAAFT starts from a permutation of the data and alternates the
  exact amplitudes of the data with its exact values, stopping after `n_iterations` or when the ranks repeat. Ranks
  come from `np.argsort(np.argsort(...))`.
- **Seeded order of draws.** The shuffle keeps drawing `rng.permutation(column)` for every column in order, so a seed
  gives the same shuffles as today. The test `test_surrogate_test_shuffle_unchanged` pins the p-value of the existing
  doctest.
- **Libraries surveyed, as the constitution requires, and no substitute qualifies.** The user rejected `pyunicorn`
  and `pyEDM` and asked for a substitute library rather than code in house. Release dates and files were read from the
  PyPI JSON API on 2026-12-07, so the 24-month limit runs back to 2024-12-07, and the surrogate functions were read in
  each project's source. No library gives the four kinds with a caller's seed and phases shared across variables, and
  the closest, `neurokit2`, gives two of them for one variable. Taking it for the univariate IAAFT alone would still
  leave the phase randomisation, AAFT, and every joint kind in house, so IAAFT would exist twice, once per value of
  `joint`, which the rule of one place forbids. The kinds are therefore built on `numpy.fft`, about 40 lines in
  `_surrogates.py`, with no new dependency.

  | Library | Latest release | Licence | Wheels | Runtime dependencies | Verdict |
  | --- | --- | --- | --- | --- | --- |
  | `neurokit2` | 0.3.0, 2026-11-01 | MIT | pure Python | `matplotlib`, `pandas`, `pywavelets`, `requests`, `scikit-learn`, `scipy`, `setuptools<82` | Rejected. `signal_surrogate` has only `'random'` and `'IAAFT'`, for one series, with no Fourier phase randomisation, no AAFT, and no joint phases. It adds `pywavelets`, and its `setuptools<82` would hold the locked setuptools 84.2.1 back |
  | `pyunicorn` | 1.0.0, 2026-07-17 | BSD-3-Clause | sdist only, Cython build | `igraph`, `h5netcdf[h5py]`, `tqdm` | Rejected by the user. It has all four kinds in `Surrogates`, but no wheel |
  | `nolitsa` | none on PyPI | BSD-3-Clause | none | none | Rejected. `ft`, `aaft`, and `iaaft` exist only in its GitHub repository, never released |
  | `mf-toolkit` | 1.2.1, 2026-03-25 | MIT | pure Python | `numpy`, `scipy`, `scikit-learn` | Rejected. Shuffle and IAAFT only, seeded through the global `np.random.seed` with fixed seeds 0 to n - 1, so no caller's seed, and parallel by `multiprocessing` by default |
  | `tsdss` | 0.2.0, 2024-11-21 | MIT | one macOS CPython 3.9 wheel and an sdist | `pandas`, `statsmodels`, `matplotlib`, `scipy`, `scikit-learn` | Rejected. Beyond the 24-month limit since 2026-11-21, IAAFT variants without plain phase randomisation |
  | `brainiak` | 0.12, 2025-01-07 | Apache-2.0 | x86_64 and macOS arm64 wheels | `mpi4py`, `nitime`, `nibabel`, `pymanopt`, `statsmodels`, `pydicom`, and more | Rejected. `phase_randomize` only, behind an MPI and neuroimaging tree, and at the limit on 2027-01-07 |
  | `pyleoclim` | 1.3.1, 2026-11-04 | GPL-3.0 | pure Python | `pandas>=3.0.1`, `cartopy`, `seaborn`, `statsmodels`, `nitime`, and more | Rejected. Phase randomisation on its own `Series` objects only, with a mapping stack |
  | `surrogates` | 1.0.2, 2019-12-01 | MIT | pure Python | none declared | Rejected. Beyond the limit |
  | `pytisean` | 0.1.1, 2016-04-25 | MIT | sdist only, needs the TISEAN binaries | none declared | Rejected. Beyond the limit, wraps external executables |
  | `nolds`, `antropy`, `ordpy` | runtime dependencies already | MIT and others | wheels | already locked | Have no surrogate generators |
  | `pyts`, `tsfresh`, `mne`, `nitime` | 0.14.1, 0.21.2, 1.13.2, 0.12.1, all within the limit | BSD-3-Clause and MIT | wheels | various | Have no Fourier surrogate generators for a series |

## Risks / Trade-offs

- [A series with a trend or a large jump between its ends gets surrogates with spurious high frequencies] → The
  docstring states the assumption of stationarity and the end-point effect once.
- [IAAFT costs `n_iterations` FFTs per surrogate] → It stops early once the order repeats, and 99 surrogates of 10,000
  samples take well under a second.
- [`joint=False` on a single variable is the same as `joint=True`] → Both give the same draws for one column, which
  a test checks.
