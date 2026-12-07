# Tasks

Start only after `system-data-and-run-query` is archived, since this change rebases on its data of `prepare`, its
roles, `as_dataset`, `simulate(horizon, data)`, xarray, and its rewrite of `learning-dynamics`.

## 1. Dependencies and placement

- [ ] 1.0 Rerun `openspec validate add-learning-foundation --strict` after `system-data-and-run-query` is archived, and
  check that no delta of this change modifies a requirement that change owns. Verify the command prints that the change
  is valid.
- [ ] 1.1 Create the package `src/skcomplex/core/data` with its `__init__.py` and the mirrored `tests/core/data`, add
  `skcomplex.core.data` to the layers contract of `pyproject.toml` between `skcomplex.core.analysis` and
  `skcomplex.core.systems`, add a forbidden contract that keeps it from the packages of `skcomplex.core.components`
  and from every engine package but `runtime`, and verify
  the import contracts pass and fail on a test import of `skcomplex.core.experiments`
- [ ] 1.2 Add `skcomplex.core.data` to the package list of the user guide and the API reference, and verify the strict
  docs build
- [ ] 1.3 Add `equinox>=0.13.8` to the runtime dependencies in `pyproject.toml` and the Project Profile of the
  constitution, with its release date, and verify `pdm install` resolves and it imports. xarray is already a runtime
  dependency from `system-data-and-run-query`

## 2. Observed data

- [ ] 2.1 Extend `as_dataset` in `src/skcomplex/core/systems` to read a pandas data frame indexed by `sample` and
  `time` as runs, and verify the long-data-frame scenario in the test module that mirrors it
- [ ] 2.2 Add the private check of observed runs in `src/skcomplex/core/data/_runs.py`, which refuses no run, a `time`
  coordinate that does not increase, and a variable a run never observes, naming the caller, and verify the
  times-that-decrease, no-runs, and variable-never-observed-in-a-run scenarios in `tests/core/data/test_runs.py`
- [ ] 2.3 Add the private check of `noise` and `noise_params` in `src/skcomplex/core/data/_noise.py`, shared by
  `observe`, `identify`, and `GradientDescentSolver`, with the six noises, their scales, and errors that name the owner
  and the parameter, and verify the unknown-noise scenario in `tests/core/data/test_noise.py`
- [ ] 2.4 Verify the paths-with-their-own-times and conditions-of-every-run scenarios with a Lotka-Volterra system
  prepared on observed runs with NaN and start data per sample
- [ ] 2.5 Add `observe(source, variables, *, noise, noise_params, ...)` on trajectories with the six noises and
  readout observables, returning observed runs along `sample`, in `src/skcomplex/core/data/_observe.py`, export it, and
  verify the readout-of-a-compartment, under-reported-counts, and same-seed scenarios in
  `tests/core/data/test_observe.py`
- [ ] 2.6 Extend `observe` to lists of trajectories, one run each, through `TrajectoryResult.to_dataset()`, and to
  observed runs read by `as_dataset`, and verify the trajectories-as-runs scenario and that no module of
  `skcomplex.core.data` imports `skcomplex.core.experiments`
- [ ] 2.7 Add `split_runs` in `src/skcomplex/core/data/_split.py` with `kind='runs'` and `kind='time'`, export it,
  and verify the no-run-in-both-sets, too-few-runs, and held-out-years-of-one-run scenarios in
  `tests/core/data/test_split.py`
- [ ] 2.8 Add `make_arrays` with `kind='transitions'`, `lags`, and `steps_ahead` in
  `src/skcomplex/core/data/_arrays.py`, export it, and verify the states-to-next-states, list-of-trajectories,
  unknown-path, and pipeline-trained-on-runs scenarios in `tests/core/data/test_arrays.py`
- [ ] 2.9 Add `kind='runs'` with the features read at the first time of every run and the summaries, and verify the
  conditions-to-summaries scenario
- [ ] 2.10 Document observed runs, the noise option, and `make_arrays` in the calibrate page of the user guide,
  labelling simulated data as such, with a runnable example that trains a scikit-learn pipeline on the arrays of
  observed runs with `GroupKFold` and one that reads the scores of a sweep as a table with `pandas.DataFrame`, and
  verify its code blocks run

## 3. Learned functions

- [ ] 3.1 Add `learned_function` and `learned_weights` for Equinox modules in
  `src/skcomplex/core/components/laws/utils/_learned.py`, with a private `BuiltinFunction` subclass and the registry of
  static parts, export them from `skcomplex.core.components.laws.utils`, and verify their doctests, a pickle round trip
  of a system with a learned law, and the weights-recorded-with-their-shape scenario in
  `tests/core/components/laws/utils/test_learned.py`
- [ ] 3.2 Lower learned calls in `JaxBackend`, vectorised over members and pairs with `jax.vmap`, and verify the
  network-in-a-rate-law scenario on JAX
- [ ] 3.3 Lower learned calls in the NumPy backend through the jitted JAX function, and verify the network and
  weights-changed scenarios on NumPy
- [ ] 3.4 Report `learned-weights` and `learned-inputs` in the compiler, and verify both scenarios
- [ ] 3.5 Make the Numba path fall back to Python with the existing warning, and verify the 2000-member scenario
- [ ] 3.6 Accept scikit-learn regressors and pipelines with one `predict` per evaluation, refuse unfitted ones at
  `prepare`, report `not-differentiable` on JAX, and verify the fitted-regressor, fitted-pipeline, unfitted-regressor,
  and not-differentiable scenarios
- [ ] 3.7 Give the tag `differentiable` to systems whose learned models are all Equinox modules, and verify the
  gradient-of-the-weights scenario against finite differences
- [ ] 3.8 Verify the hybrid-rate and learned-pair-energy scenarios on the NumPy and JAX backends
- [ ] 3.9 Document learned functions, hybrid laws, and learned interactions in the build page of the user guide with
  runnable examples

## 4. One fit loop

- [ ] 4.1 Lift the epochs, batches, optimizer state, and update of `GradientDescentSolver` into the private
  `_OptaxLoop` of the same module, and verify the existing tests in `tests/core/engine/solvers/test_gradient_descent.py`
  and the same-optimizer-path scenario
- [ ] 4.2 Make the learning compiler and `GradientDescentSolver` read observed runs from the data of `prepare`: compare
  data of inner states or observables over `sample` and `time`, start data per sample, and drive inputs held since
  their last time, unrolling every run on the union of its times, and verify the observed-states-as-targets and
  unknown-path scenarios in `tests/core/engine/solvers/test_gradient_descent.py` and
  `tests/core/engine/compile/test_learning_compiler.py`, and that the scenarios of "Datasets feed inner parameters at
  every step" of `system-data-and-run-query` still pass
- [ ] 4.3 Pad and mask runs of different lengths and missing values, and verify the missing-observations and
  runs-of-different-lengths scenarios
- [ ] 4.4 Add an example of observed runs to the docstring of `GradientDescentSolver` and to the learning page of the
  user guide, and verify their code blocks run
- [ ] 4.5 Add the loss names `'squares'`, `'log'`, and `'likelihood'` and the keywords `noise` and `noise_params` to
  `GradientDescentSolver`, stored unmodified, checked in `_check`, and read into `_Training`, and verify the
  Poisson-likelihood and likelihood-without-noise scenarios and a binomial likelihood against `scipy.stats.binom` at
  whole counts
- [ ] 4.6 Add the keywords `validation`, `split`, and `patience` to `GradientDescentSolver` with the reporter
  `solver/validation_loss` and the best parameters, and verify the early-stop and held-out-times-of-one-run scenarios
- [ ] 4.7 Lift the Diffrax solver, tolerances, and adjoint to public module constants of
  `src/skcomplex/core/engine/solvers/_gradient_descent.py` read by the solver and `calibrate(method='variational')`,
  and verify the tests in `tests/core/experiments/test_calibration.py` still pass

## 5. Identification

- [ ] 5.1 Add `IdentificationResult` in `src/skcomplex/core/experiments/_identify.py`, make `identify` return it for
  `'sindy'`, `'dmd'`, and `'reservoir'` with `scores` and `fitted` in place of the dict, move the docstring examples,
  the tests in `tests/core/experiments/test_identify.py`, the user guide, and the gallery examples that read the dict,
  export it, and verify the lorenz-rediscovered, linear-system-recovered, chaotic-forecast, perfect-fit,
  result-of-a-surrogate-method, and result-is-frozen scenarios
- [ ] 5.2 Add the keyword `system` and `method='gradient'` to `identify` with the keys of its `method_params` checked by
  `get_method_params`, building the training system that nests the clone in a `System` whose solver is
  `GradientDescentSolver`, prepares it with the observed runs as data, and simulates it with `horizon=epochs`, and
  verify the universal-differential-equation, rates-fitted-with-the-network, reproducible-fit,
  fitted-system-is-a-system, and forecast-of-a-fitted-system scenarios in `tests/core/experiments/test_identify.py`
- [ ] 5.3 Add the checks of a missing or refused `system`, of trained names against `get_params`, and of random law
  kinds, and verify the missing-system, system-given-to-a-surrogate-method, unknown-parameter, and jump-laws scenarios
- [ ] 5.4 Add the keys `fit_initial`, `noise`, `noise_params`, and `fit_noise` with the fitted initial states per run and the
  noise scales per compared variable, fill `initial_states` and `noise_scales` of the result, and verify the
  initial-states-of-a-run and noise-scale scenarios
- [ ] 5.5 Add the keys `steps_ahead`, with rollouts from every fully observed time, and `windows`, with trained window
  starts and the `continuity` penalty, and verify the chaotic-run, one-step-prediction, and
  steps-ahead-with-unobserved-states scenarios
- [ ] 5.6 Accept noise laws in `method='gradient'` with `paths` Brownian paths per run from
  `diffrax.VirtualBrownianTree` and the loss of their mean and variance, and verify the Ornstein-Uhlenbeck scenario
- [ ] 5.7 Add `method='derivatives'` with pysindy's smoothed differences and the fit of regressors on residual rates,
  and verify the regressor-of-a-missing-term and unobserved-state scenarios
- [ ] 5.8 Make `calibrate` read observed runs along `sample`, each prepared with its start and drive data, and verify
  the one-run scenario and the existing tests in
  `tests/core/experiments/test_calibration.py`
- [ ] 5.9 Make every method of `identify` pool the samples of its data with drive variables as control inputs, and
  verify the runs-along-samples and drive-variables-as-inputs scenarios in `tests/core/experiments/test_identify.py`
- [ ] 5.10 Document `identify`, its five methods, the result, initial states and noise, prediction error and windows, fits of noise laws, and
  the difference from `calibrate` in the calibrate page of the user guide with runnable examples

## 6. Reinforcement learning

- [ ] 6.1 Add `PolicyInteraction` in `src/skcomplex/core/components/interactions/_policy.py` with the keywords
  `observation`, `actions`, `reward`, `terminal`, and `interval`, stored unmodified and checked in `_check` with errors
  that name the policy and the keyword, export it, and verify its doctest and the unknown-action and
  bounds-outside-the-allowed-values scenarios in `tests/core/components/interactions/test_policy.py`
- [ ] 6.2 Make the `_prepare` of `PolicyInteraction` set one `UpdateLaw` per action with the named draws
  `categorical` or `normal` of `laws.utils` or the deterministic mean, and verify the replay-of-actions scenario
- [ ] 6.3 Make the runtime split runs at decision times, apply the laws of the policy there, and hold actions as drive
  data hold parameters, and verify the actions-held-between-decisions and replay-of-actions scenarios
- [ ] 6.4 Act for every member of a group with shared weights, and verify the shared-weights-over-a-group scenario and
  that agents of the agent solver read the actions of their group
- [ ] 6.5 Lower the deterministic policy on JAX in the traced function, and verify the
  deterministic-policy-is-differentiable scenario
- [ ] 6.6 Add `train_policy` and `PolicyTrainingResult` in `src/skcomplex/core/experiments/_policy_training.py` with
  the keyword `discount` and `'reinforce'` on rollouts of the `ensemble` runner cut at the terminal observable, export them, and verify the
  learning-improves-the-return, same-seed, and no-policy scenarios in `tests/core/experiments/test_policy_training.py`
- [ ] 6.7 Add `'ppo'` with the keys `critic`, `gae`, and `clip` of `method_params` in `METHOD_PARAMS`, generalised
  advantage estimates, and the clipped surrogate objective on the shared loop, and verify the cart-pole-balanced
  scenario, marked slow, and the unknown-key scenario
- [ ] 6.8 Add `'pathwise'` through `GradientDescentSolver` with a reward loss, and verify the
  pathwise-needs-a-differentiable-system scenario and a pendulum held upright by a trained deterministic policy
- [ ] 6.9 Record the training of every method as the `trajectory` of `PolicyTrainingResult`, with the epochs as times
  and the weights, mean return, and loss as series, and verify the training-as-a-trajectory scenario for the three
  methods
- [ ] 6.10 Document systems as environments through the keywords of their policy, policies, and `train_policy` in the experiments page of the user guide, with the
  design of off-policy and multi-agent methods named as follow-ups, and verify its code blocks run

## 7. Forecast skill

- [ ] 7.1 Add `forecast_skill` and `ForecastSkillResult` in `src/skcomplex/core/analysis/_forecast_skill.py` with both
  metrics, the valid time, and the persistence skill, export them with their analysis tags, and verify the
  perfect-forecast, persistence, and lengths-differ scenarios and that `applicable_analyses` lists it in
  `tests/core/analysis/test_forecast_skill.py`
- [ ] 7.2 Add a paragraph and a runnable example scoring the forecast of `reservoir` in the analysis page of the user
  guide

## 8. Probes

- [ ] 8.1 Add `UniversalLotkaVolterraSystem` in `src/skcomplex/systems/biology/ecology/_universal_lotka_volterra.py`
  with both forms, export it, and verify the untrained-network scenario in
  `tests/systems/biology/ecology/test_universal_lotka_volterra.py`
- [ ] 8.2 Read the posterior means of the initial populations and noise scales from Carpenter (2018), and verify the
  mechanistic-fit scenario with `fit_initial`, `noise='log-normal'`, and `fit_noise=True` and the held-out-years scenario with `split_runs(kind='time')` on
  the pelt records, read from the same source as the build tutorial
- [ ] 8.3 Fetch the 1978 boarding school counts from the note of the British Medical Journal, check them against the
  R package `outbreaks`, and store them with their provenance as a data file of the epidemiology package read with
  `importlib.resources.files`
- [ ] 8.4 Read the posterior intervals of `beta` and `gamma` from Grinsztajn et al. (2021), add
  `LearnedContactSIRSystem` in `src/skcomplex/systems/biology/epidemiology/_learned_contact.py` with both forms, export
  it, and verify the constant-form and learned-contact-rate scenarios in
  `tests/systems/biology/epidemiology/test_learned_contact.py`
- [ ] 8.5 Add `CartPoleSystem` in `src/skcomplex/systems/engineering/control/_cart_pole.py` with its policy, whose
  default keywords give its observation, action, reward, terminal observable, and interval, and its tuned Euler solver, export it, and verify the pole-falls and equations-of-Florian scenarios in
  `tests/systems/engineering/control/test_cart_pole.py`
- [ ] 8.6 Add the gallery examples `docs/examples/biology/ecology/plot_universal_lotka_volterra.py`,
  `docs/examples/biology/epidemiology/plot_learned_contact_sir.py`, and
  `docs/examples/engineering/control/plot_cart_pole.py`, and verify the gallery build runs them
- [ ] 8.7 Add the inventory entries `universal_lotka_volterra`, `learned_contact_sir`, and `cart_pole` with their
  sources, and the primitives `observed-data`, `learned-functions`, and `policies` with
  `change = "add-learning-foundation"`, and verify the inventory check passes

## 9. Checks

- [ ] 9.1 Run `nox` (formatting, ruff, mypy, pydoclint, import contracts, tests of the touched modules with the thread
  limits set to 1, doctests, the inventory check, and the strict docs build) and verify every session passes
