# Tasks

## 1. Prerequisite

- [ ] 1.1 Check that `system-data-and-run-query` and `add-learning-foundation` are applied, so xarray, observed runs as
  the data of systems, Equinox, `observe`, `split_runs`, and the shared `_OptaxLoop` exist, and stop if they are not

## 2. Training systems

- [ ] 2.1 Add `DiscreteNormalFormSystem` in `docs/examples/mathematics/dynamical_systems/plot_discrete_normal_forms.py`,
  whose `_prepare` sets a `System` of one element and one interaction stating `DynamicLaw` updates, verified
  by `docs/examples/mathematics/dynamical_systems/plot_discrete_normal_forms.py` (negative lag-1 autocorrelation of the
  period-doubling form, unknown kind) and its doctest
- [ ] 2.2 Add `FoxCardiacAlternansSystem` in `docs/examples/biology/physiology/plot_fox_alternans.py`, verified by
  `docs/examples/biology/physiology/plot_fox_alternans.py` (one value at 300, alternans at 150) and its doctest
- [ ] 2.3 Add `WesterhoffBusinessCycleSystem` in `docs/examples/economics/macroeconomics/plot_westerhoff_cycle.py`,
  whose map reads the previous income as the past value `y(t=t - 1)`, verified by
  `docs/examples/economics/macroeconomics/plot_westerhoff_cycle.py` (fixed point `2 a` at 10, cycles at 22) and its
  doctest

## 3. Transition classifier

- [ ] 3.1 Add the preprocessing (censoring, normalisation, padding, gaps channel) and the reading of runs and labels
  from arrays, lists of trajectories, and observed runs along `sample` with uneven times and labels as variables
  without `time`, verified by unit tests in `tests/analysis/test_transition_classifier.py`
- [ ] 3.2 Add the Equinox CNN-LSTM trained on the shared `_OptaxLoop` with validation runs from `split_runs` and early
  stopping by `patience`, and the scikit-learn path, behind one private wrapper, verified by tests of probabilities that
  sum to 1, of reproducibility with one seed, and of the shared-training-loop scenario
- [ ] 3.3 Add `transition_classifier` and `TransitionClassifierResult` with reuse of a trained classifier and the
  errors for missing or doubled training data, verified by tests and the doctest
- [ ] 3.4 Add the probe tests of the bifurcation type of the Fox and Westerhoff runs, of null runs, of irregular tipping
  of `RampedStochasticFoldSystem`, and of the Brier score on `StommelSystem`, marking the long ones as slow

## 4. Phase indicator

- [ ] 4.1 Add `phase_indicator` and `PhaseIndicatorResult` with the three kinds and their Fisher bounds, reading
  observed runs whose parameter is a variable without `time` and arrays, verified by
  `tests/analysis/test_phase_indicator.py` on a Gaussian family with a known Fisher information and by the doctest
- [ ] 4.2 Add the Ising probe tests of the critical value and of the bound below `Var(E) / T^4`

## 5. Rolling indicators

- [ ] 5.1 Add the kinds `'kurtosis'`, `'return-rate'`, `'standard-deviation'`, and `'coefficient-of-variation'` and
  `bandwidth` to `rolling` in `src/skcomplex/analysis/_rolling.py`, and verify the return-rate-of-an-autoregression,
  kurtosis-of-Gaussian-noise, slow-trend-removed, and defaults-unchanged scenarios in
  `tests/analysis/test_rolling.py`

## 6. Documentation

- [ ] 6.1 Export both functions from `skcomplex.analysis`, check that `applicable_analyses` lists them for series,
  and verify `tests/analysis/test_discovery.py` passes
- [ ] 6.2 Add a section on learned indicators to `docs/overview/user_guide/analyse.md` and verify its code blocks run
- [ ] 6.3 Add gallery examples for the three systems, the Fox example classifying its runs and the normal-form example
  building the training library from the trajectories of clones with `observe`, verified by `gallery_tools coverage
  --strict` and a run of each example

## 7. Checks

- [ ] 7.1 Run `nox -s checks` and `nox -s tests` with the thread limits set to 1, and verify they pass
