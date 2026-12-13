# Tasks

## 1. Conditional transfer entropy

- [x] 1.1 Add the setting `'conditions': None` to `KINDS['transfer']` in
  `src/skcomplex/core/analysis/_information.py`, check `conditions` against the labels, and verify with
  `test_information_transfer_unknown_condition` in `tests/core/analysis/test_information.py` that an unknown label
  raises `AnalysisError` naming `conditions` and listing the labels
- [x] 1.2 Pass the columns and the labels to `_compute_pair`, add the condition histories to the plug-in form of
  `_transfer_entropy` and to the `cond` of `_knn_transfer`, and verify that the existing transfer entropy tests pass
  unchanged and that `kind_params={'conditions': None}` gives the same values as no setting
- [x] 1.3 Verify with `test_information_transfer_conditions_explain_common_driver`,
  `test_information_transfer_conditions_keep_direct_link`, and a plug-in test on a symbolized common driver the
  scenarios Common driver explained away and Direct link kept, and that entries of conditions are NaN
- [x] 1.4 Document the setting `conditions` of `'transfer'` and the growth of the plug-in form in the docstrings of
  `information` and `InformationResult`, with a doctest of a common driver, and verify the doctest runs
- [x] 1.5 Add conditional transfer entropy to the Time series and information section of
  `docs/overview/user_guide/analyse.md` with a runnable example, and verify the page runs under `pytest-markdown-docs`

## 2. Sparse identification of maps

- [x] 2.1 Add `'discrete': False` to `METHOD_PARAMS['sindy']` in `src/skcomplex/core/experiments/_identify.py`, fit
  `pysindy.DiscreteSINDy` when it is true, and verify with `test_identify_sindy_discrete_recovers_logistic_map` in
  `tests/core/experiments/test_identify.py` the scenario Logistic map recovered
- [x] 2.2 Build one `UpdateLaw` per state from the fitted monomials through a helper shared with `_get_sparse_laws`, and
  verify with `test_identify_sindy_discrete_runs_as_map` the scenarios Map run as a map and Sparse map under discrete
  time
- [x] 2.3 Verify with `test_identify_sindy_continuous_unchanged` that the fit without `discrete` on the logistic map
  gives `[[-0.484, 1.908, -1.603]]` within 1e-3, the value the issue reports
- [x] 2.4 Document `discrete` and the effect of the default `threshold` on terms of 0.1 in the docstring of `identify`,
  with a doctest of the logistic map, and verify the doctest runs
- [x] 2.5 Add the discrete fit to the Equations learned from data section of `docs/overview/user_guide/analyse.md`,
  and verify the page runs under `pytest-markdown-docs`

## 3. Release

- [x] 3.1 Commit each part as a conventional `feat` commit referencing #126, and verify `nox -s changelog` lists both

## 4. Verification

- [x] 4.1 Run `nox -s formatting`, `nox -s checks`, `nox -s docs`, and the tests of `tests/core/analysis/` and
  `tests/core/experiments/`, and fix every finding
