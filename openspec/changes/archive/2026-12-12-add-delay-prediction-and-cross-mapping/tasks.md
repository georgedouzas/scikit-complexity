# Tasks

## 1. Dependency

- [x] 1.1 Add `kedm>=0.10.1; platform_machine != 'aarch64' or sys_platform != 'linux'` to the runtime dependencies of
  `pyproject.toml` with `pdm add`, add it
  to `DEP002` of the deptry settings, since it is imported by name through `load_module`, and relock with `pdm lock`.
  Verify that the lock resolves with the current numpy and Python pins and names the kEDM wheels for manylinux x86_64
  and macOS arm64
- [x] 1.2 Record `kedm` with its last release 0.10.1 of 2026-01-14 in the runtime dependencies of the Project Profile
  of `openspec/constitution.md` with its marker, keep the Platforms line, and open an upstream request for aarch64
  wheels or a source distribution. Verify that `nox -s checks` passes `deptry` and `pip-audit`. Recorded in 2a34ef296;
  the upstream request is left to the maintainer, since it posts to another project
- [x] 1.3 Make the kinds `'prediction'` and `'cross-mapping'` raise `AnalysisError` naming kEDM and the platform when
  `load_module('kedm')` fails, and verify with `test_embedding_without_kedm`, which hides the module, the scenario
  kEDM not installed

## 2. Analogue prediction

- [x] 2.1 Add a private adapter to `src/skcomplex/core/analysis/_embedding.py` that loads `kedm` with `load_module`,
  casts a series to a contiguous `float32` array, and calls `kedm.simplex` for one horizon, and verify with a test that
  its predictions on a short logistic map are aligned to the time of the last coordinate plus the horizon, by
  comparison with `kedm.eval_simplex`
- [x] 2.2 Add the kind `'prediction'` with `horizons` and `test`, and the fields `horizons`, `skill`, and
  `error` of `EmbeddingResult`, and verify with `test_embedding_prediction_loses_skill_on_chaos`,
  `test_embedding_prediction_has_no_skill_on_noise`, and `test_embedding_prediction_rejects_settings` in
  `tests/core/analysis/test_embedding.py` the three scenarios of analogue prediction, and with
  `test_embedding_rejects_exclusion` the scenario Theiler window not accepted for `'prediction'`
- [x] 2.3 Document the kind and the new fields in the docstrings of `embedding` and `EmbeddingResult`, with a doctest
  of the skill at horizon 1 on the logistic map, and verify the doctest runs

## 3. Convergent cross mapping

- [x] 3.1 Add the parameter `random_state` to `embedding` and the kind `'cross-mapping'` with `library_sizes` and
  `n_libraries`, which lifts the one-series check for this kind, chooses one delay and one dimension for all series,
  draws one nonzero kEDM seed per ordered pair from `random_state`, and fills the skill array `[i, j, k]` from
  `kedm.ccm(values[:, j], values[:, i], ...)`, and verify with `test_embedding_cross_mapping_same_seed` and
  `test_embedding_cross_mapping_rejects_one_series` the scenarios Same seed and One series, and extend
  `test_embedding_rejects_exclusion` to `'cross-mapping'`
- [x] 3.2 Add the field `library_sizes` of `EmbeddingResult`, and verify with
  `test_embedding_cross_mapping_reads_drive_from_response` the scenario on coupled logistic maps
- [x] 3.3 Document the kind, the meaning of entry `[i, j, k]`, the reading of Sugihara et al., the limit under
  synchrony, the memory of the distance matrix, and the `spawn` start method for `multiprocessing` in the docstring of
  `embedding`, citing kEDM, with a doctest of the library sizes of a cross mapping, and verify the doctest runs

## 4. Documentation

- [x] 4.1 Add analogue prediction and cross mapping to the Time series and information section of
  `docs/overview/user_guide/analyse.md`, with a runnable cross mapping of two coupled logistic maps that states the
  direction of the result once, and verify the page runs under `pytest-markdown-docs`
- [x] 4.2 State in the platform paragraph of the Installation section of `README.md` that the kinds `'prediction'`
  and `'cross-mapping'` of `embedding` need kEDM, which has no Linux aarch64 wheel, and verify the README runs under
  `pytest-markdown-docs`
- [x] 4.3 Commit the change as a conventional `feat(analysis)` commit referencing #125, and verify `nox -s changelog`
  lists it

## 5. Verification

- [x] 5.1 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of `tests/core/analysis/`, and fix
  every finding
