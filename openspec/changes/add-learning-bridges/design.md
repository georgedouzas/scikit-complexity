## Context

`add-learning-foundation`, rebased on `system-data-and-run-query`, makes observed runs the data of systems, an
`xarray.Dataset` or any type `as_dataset` reads, with one run per `sample`, and the noise they were seen with the
string option `noise` with `noise_params` of its reader. It folds the fits of a given system into the existing
`identify(data, *, system=None, method=..., method_params=None, variables=None, scoring=None, validation=0.2, ...)` as
the methods `'gradient'` and `'derivatives'`, and every method returns the frozen `IdentificationResult`. `scoring` of
`identify` and of `calibrate` is already a mapping from a name to a metric of the observed and the predicted values,
and `validation` of `identify` already holds out the last share of the times of every run. The foundation adds
`PolicyInteraction` in `skcomplex.core.components.interactions`, whose plain keywords `observation`, `actions`,
`reward`, `terminal`, and `interval` make its system an environment, `train_policy`, and `split_runs` and
`make_arrays` in `skcomplex.core.data`. No environment class exists. It records the decision that systems are not
scikit-learn estimators. Every function that learns a system returns a result with the fields `system`,
`training_error`, and `validation_error`. `BaseConfig` derives from `sklearn.base.BaseEstimator`, so `get_params` and `set_params` of
systems already reach nested parameters with double underscores, such as `gravity__g`. A system is prepared once and
simulated many times, and the private `Simulation` of `skcomplex.core.engine.runtime` runs a compiled problem frame by
frame and goes on from its last frame with `extend`. `CartPoleSystem` uses the constants and Euler steps of
Gymnasium's `CartPole-v1`. The runtime may not import `skcomplex.core.systems`, which sits above the engine.

## Goals / Non-Goals

**Goals:**
- Model selection with scikit-learn splitters, the metrics of `scoring`, and parameter grids inside `identify`, `calibrate`, and
  `train_policy`, with the scores of every fold and the selected settings in their frozen results.
- Any system with an environment as a Gymnasium or PettingZoo environment, and any such environment as a system.
- Selection on one run by splits of its times, information criteria and predictive scores of fits, residual tests,
  and the spread of learned estimates over seeds.

**Non-Goals:**
- Adapter classes with `fit` and `predict` around systems, experiments, or analyses. They are rejected below.
- Selection inside the surrogate analyses. `extend-law-discovery` selects their dictionaries on held-out runs, and a
  pipeline trains on the arrays of `make_arrays`.
- Wrapping agent libraries such as stable-baselines3 or skrl. Their agents read the Gymnasium environment directly.
- Vectorised Gymnasium environments and rendering. A later change can add them.
- JAX environments of gymnax or brax.
- Bayes factors and the evidence of nested sampling. LOO and WAIC compare Bayesian fits without them.
- Laplace approximations and Bayesian neural networks for learned weights. Ensembles over seeds come first.

## Decisions

### scikit-learn inside, not around

Decided on 2026-11-10. A system is the model being simulated, not an estimator, so scikit-learn enters inside the
library in three places, and every family keeps `prepare` and its own verb, `simulate` for systems and `run` for engine
classes:

- scikit-learn regressors and pipelines are learned terms of laws through `learned_function`, in the foundation.
- `make_arrays` of `skcomplex.core.data` turns runs into `X`, `y`, and `groups` for any pipeline, in the foundation.
- `identify`, `calibrate`, and `train_policy` accept splitters and parameter grids, and rank settings by their metrics, in this change.

Alternatives considered:

- Adapter classes `IdentificationEstimator` and `SurrogateEstimator`, with `fit`, `predict`, and `score` around
  `identify` and the surrogate analyses, so `cross_validate`, `GridSearchCV`, and `Pipeline` take them. Rejected: they
  are a second way of doing what `identify` and the analyses do, and a system is the model being simulated, not an
  estimator.
- `fit` and `predict` on systems. Rejected for the same reasons, and because `prepare` and `simulate` already play
  those roles.

The accepted cost: a fitted system cannot sit inside a scikit-learn `Pipeline` or `GridSearchCV`. The search runs
inside the experiment instead, and its result holds the selected system.

The selection is specified here and not in the foundation. It adds arguments and result fields to three experiments,
and `identify` works without it, so the foundation stays smaller.

### Placement

| Component | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| `cv`, `groups`, `refit`, `param_grid`, `split`, and the selection fields of the results | 2, arguments of experiments over any system | `core/experiments/_identify.py`, `_calibration.py`, `_policy_training.py`, and the private `_selection.py` they share | every field with data or a policy |
| `aic`, `bic`, `loo`, `waic`, `residuals`, `replicates` | 2, fields and options of the results of experiments over any system | `core/experiments/_identify.py`, `_calibration.py` | ecology and epidemiology (rival mechanistic and hybrid models), systems biology (model selection of Raman 6.4), engineering (validation of identified plants), climate and finance (forecast models) |
| `whiteness`, `WhitenessResult` | 2, an analysis that reads series by their tags | `skcomplex.core.analysis` | engineering (residual analysis of identified plants), econometrics (residual autocorrelation), epidemiology and ecology (checks of fitted models), climate (forecast errors) |
| `make_environment`, `make_parallel_environment` | 2, functions that prepare a system and step it through the keywords of its `PolicyInteraction` | `skcomplex.core.systems`, in a new module `_environments.py` above `_system` | engineering, epidemiology, ecology, economics, social systems, computer science |
| `GymnasiumSystem`, `PettingZooSystem` | 3, recipes of an element and an interaction whose update law steps the external environment, used by several fields | `skcomplex.systems.general.environments`, approved on 2026-11-10 | as above |

### Dependencies

Checked on PyPI on 2026-11-10. Gymnasium 1.4.0, released 2026-10-05, needs numpy, cloudpickle, typing-extensions, and
farama-notifications. PettingZoo 1.27.0, released 2026-08-13, needs numpy, gymnasium, and typing-extensions, and
supports Python up to 3.14. Both are runtime dependencies, since `skcomplex.core.systems` imports them.

ArviZ 1.3.0, released 2026-08-11 with its parts `arviz-base`, `arviz-stats`, and `arviz-plots` of the same day, needs
numpy, scipy, xarray (a runtime dependency since the foundation), and lazy_loader, and requires Python 3.12, the lower
bound of the project. `arviz_stats.loo` gives the Pareto smoothed importance sampling leave-one-out score with its
Pareto shape diagnostics. ArviZ 1.x dropped WAIC in favour of LOO, so WAIC is computed from the same pointwise
log-likelihoods by its formula, the log pointwise predictive density minus the variance of the log-likelihoods
(Watanabe 2010), a few lines with no library. statsmodels 0.15.0, released 2026-08-27, BSD-3-Clause, needs numpy,
scipy, pandas, patsy, packaging, and formulaic, and gives `acorr_ljungbox`. `extend-network-and-emergence-measures`
uses it for Granger tests, and whichever change lands first adds it. All are runtime dependencies, since experiments
and analyses of the core import them. Their extras for
Atari, Box2D, and MuJoCo are not installed. scikit-learn 1.9.1, released 2026-09-10, is already a runtime dependency
and gives the splitters, `ParameterGrid`, `ParameterSampler`, and the metrics.

### Model selection

- `identify` and `calibrate` gain `cv=None`, `groups=None`, `refit=None`, `param_grid=None`, and `split='runs'`. They
  keep `scoring`, their mapping from a name to a metric of the observed and the predicted values, and do not gain a
  second form of it. Decided on 2026-12-07, so the selection reads the metrics the experiments already report.
  - `cv` is a number of folds, read as `KFold`, or any scikit-learn splitter, such as `KFold`, `ShuffleSplit`,
    `GroupKFold`, or `LeaveOneGroupOut`. It splits the runs along `sample`, so no run is in both parts of a fold.
  - **`cv` and `validation` of `identify`.** `validation` keeps its meaning: the last share of the times of every run
    is held out once, before any selection, as `train_test_split` holds out a test set before `GridSearchCV`. `cv`
    splits only what is left, and `scores` of the result score the refitted system on the held-out times, so the
    selected setting is never scored on the data that chose it. `validation=0` gives every time to the selection.
    `calibrate` has no `validation`, so its `cv` splits all its data. A `cv` that replaces `validation` was rejected,
    since one keyword would then change the meaning of another.
  - `groups` holds one label per run, or names a variable of the data without `time`, such as the patient of a
    clinical series, whose values are the labels. It is passed to the `split` of the splitter.
  - The fitted system is simulated with the start and drive data of every test run, and every metric of `scoring` is
    computed on the observed and the simulated values at the observation times, missing values left out. `refit`
    names the metric of `scoring` that ranks the settings, greater being better, `'r2'` by default, as `refit` of
    `GridSearchCV` names one of several metrics. A `refit` that names no metric of `scoring` raises `ValidationError`
    naming the experiment and both keywords.
  - `param_grid` is a mapping of lists or a list of them, expanded by `ParameterGrid`, or a `ParameterSampler` for a
    random search. Keys are keyword arguments of the experiment, such as `method`, keys of its `method_params`
    written `method_params__<key>`, such as `method_params__epochs`, and parameters of the system written
    `system__<name>`, such as `system__growth__r`, set through `set_params` as starting values, as scikit-learn names
    the parameters of nested estimators.
  - With `param_grid` and no `cv`, five folds are used, as `GridSearchCV` does. With `cv` and no `param_grid`, the one
    setting given is scored, as `cross_validate` does.
  - After the search the experiment fits all the data left by `validation` with the best setting, so the result is
    the one a plain call with those settings returns, plus `cv_results`, `best_params`, and `best_score`.
- `cv_results` is a mapping of arrays with the keys of `GridSearchCV.cv_results_` that apply: `params`,
  `split<k>_test_<name>`, `mean_test_<name>`, `std_test_<name>`, and `rank_test_<name>` for every metric of
  `scoring`, and `mean_fit_time`. Without a selection the three fields are `None`.
- `calibrate` scores the point estimate of every fold, the optimum for SciPy and Optuna and the posterior mean for
  pyabc and numpyro.
- `train_policy` gains `conditions=None`, a list of dicts from a parameter or a dotted state to its value, the start
  data of its episodes in turn, and `cv`, `groups`, `refit`, `param_grid`, and `scoring`, a mapping from a name to a
  function of the returns of evaluation episodes started from the test conditions, `None` for `{'return': mean}`.
  `evaluation=20` sets the number of evaluation episodes per test condition. A selection without `conditions` raises
  `ValidationError`, since there is nothing to hold out.
- Folds run on the executor of the experiment, so the seeds of every fold come from its `random_state` and a search is
  reproducible.

### Splits by time

- `split` of `identify` and `calibrate` is `'runs'`, the default, or `'time'`, the name `GradientDescentSolver` of the
  foundation gives the same choice. With `'time'`, `cv` must keep the order of
  times, as `TimeSeriesSplit` does, or be a number of folds read as `TimeSeriesSplit`, and it splits the observation
  times of every run. Every test part is scored by running the fitted system from the start of its run, as
  `split_runs(kind='time')` of the foundation scores its validation runs. A splitter that shuffles, such as `KFold`
  with `shuffle=True`, raises `ValidationError` with `'time'`, since later times would train a forecast of earlier
  ones.

### Information criteria and predictive scores

- `IdentificationResult` and `CalibrationResult` gain `log_likelihood`, the maximised log-likelihood of the observation
  model at the estimates, `aic = 2 k - 2 log L` and `bic = k log n - 2 log L`, with `k` the number of fitted values,
  learned weights, initial states, and noise scales included, and `n` the number of observed values that are not
  missing. A fit whose observation model has no noise reports them for Gaussian noise of the scale of the residuals,
  as least squares implies, and says so in the docstring. Raman (6.4.1) and Brunton and Kutz (4.7) rank rival models
  this way, and the SINDy literature selects sparse models by AIC.
- `calibrate(method='mcmc')` records the pointwise log-likelihood of every observed value for every posterior draw,
  and its result gains `loo` and `waic`, each with the expected log pointwise predictive density, its standard error,
  and the effective number of parameters, and `loo` with the largest Pareto shape. Other methods report `None`.

### Residual tests

- Both results gain `residuals`, an `xarray.Dataset` along `sample` and `time`, the data of systems, of the observed
  minus the fitted values at the observation times, the one step prediction errors when the fit used the key
  `steps_ahead=1` of `method_params` and the output errors otherwise.
- `whiteness(source, *, inputs=None, lags=20, level=0.05)` in `core/analysis/_whiteness.py` reads residuals as
  observed runs, any type `as_dataset` reads, a `TrajectoryResult`, or an array. It returns a frozen `WhitenessResult` with the Ljung-Box statistic and
  p-value of every path from `statsmodels.stats.diagnostic.acorr_ljungbox`, pooled over runs by summing the
  statistics and their degrees of freedom, the cross-correlations of every residual with every input up to `lags` with
  the bounds `1.96 / sqrt(n)`, and the flags `white` and `independent`. It declares `AnalysisTags(DataKind.SERIES)`.
  Schoukens and Ljung (1902.00683) validate an identified model by exactly these two tests.

### Ensembles of fits

- `identify` gains `replicates=1`, for every method. With more, it fits that many times from seeds drawn from `random_state`, on the
  executor of the experiment, and its result gains `replicate_systems`, the fitted systems, and `spread`, the standard
  deviation of every estimate over them. `system` stays the fit of the first seed, so one call with `replicates=1`
  returns what it did. A method that draws nothing, such as `'sindy'`, gives a spread of zero. The runs of the replicate systems form an ensemble forecast, scored by the probabilistic scores
  of `forecast_skill` that `add-state-estimation` adds.

### Gymnasium

- **The environment is the policy.** Decided on 2026-12-07, after the foundation dropped its environment class. A
  system is an environment through the keywords `observation`, `actions`, `reward`, `terminal`, and `interval` of a
  `PolicyInteraction` it holds, so the bridges read those keywords and take no description of their own. Keywords of
  `make_environment` that repeat them were rejected as a second way of saying what the policy says.
- `make_environment(system, *, policy=None, horizon=None, random_state=None)` clones the system, prepares the clone
  once, and reads the keywords of its `PolicyInteraction`, the one with the label `policy` when it holds several. Its
  solver and backend are settings of the system, so the function takes neither. The observation space is a `Box` of
  the observation paths, bounded by the allowed values of their states. The action space is a `Box` of the continuous
  actions or a `Discrete` of the choices, and several choices give a `MultiDiscrete`.
- The external agent replaces the policy: its laws are left out of the clone, and `step` sets the actions instead.
  A system without a `PolicyInteraction` raises `ValidationError` that names `make_environment` and
  `PolicyInteraction`.
- `reset(seed=...)` starts a fresh run of the compiled problem from the initial states. `step(action)` sets the action
  parameters as drive data set parameters, advances one interval with the private `Simulation` of the runtime and its
  `extend`, and returns the observation, the reward, `terminated` from the terminal observable, and `truncated` at
  `horizon`, the end time of an episode, `None` for the private `_horizon` of the system.
- The function lives in `skcomplex.core.systems` because it reads the prepared system and its compiled problem, and
  the runtime may not import the systems of the core.
- `SIRVaccinationSystem` gains the constructor parameter `policy`, `None` by default for its present behaviour, or the
  learned model of a `PolicyInteraction` whose keywords observe its compartments, act on the vaccination rate within
  its allowed values, reward minus the infected share and the cost of vaccination, and decide every day, as
  `CartPoleSystem` of the foundation holds its policy. `add-off-policy-learning` gives `PendulumSwingUpSystem` the
  same parameter.

### PettingZoo

- `make_parallel_environment(system, *, horizon=None, random_state=None)` makes one agent per `PolicyInteraction` of
  the system, or one agent per member when a policy is bound to a group, named by the policy label and the member
  index. Each agent has the spaces of the keywords of its policy and its own reward. The external agents replace the
  policies of the system.

### Environments as systems

- `GymnasiumSystem(environment, *, model=None, label='system')` is a `BaseSystem` that takes an environment or its
  identifier. Its `_prepare` sets `system_` to a `System` of one `Element` whose values are the observation as a
  vector, the last reward, and the terminated flag, one interaction whose update law steps the environment with the
  current action and writes the three values, and a `PolicyInteraction` with the learned model `model` whose keywords
  observe the vector, act on the action, reward the last reward, end at the flag, and decide every step. The action is
  a parameter of the stepping interaction, with the bounds of a `Box` or the indices of a `Discrete` space as its
  allowed values. `train_policy` trains that policy, and `make_environment` of a `GymnasiumSystem` gives back the
  environment.
- `PettingZooSystem(environment, *, model=None, label='system')` holds one element per agent with the same values, one
  interaction whose update law steps every agent at once, and one policy bound to the group of agents.
- They are recipes of core components used by several fields, in the new concept subpackage
  `systems.general.environments`, approved on 2026-11-10 and named by the concept of reinforcement learning it
  bridges.

## Risks / Trade-offs

- [AIC and BIC of learned weights count every weight, which penalises networks heavily] → The docstring says the
  criteria compare models of few parameters, and the probe compares mechanistic and hybrid forms by a time split as
  well.
- [Pointwise log-likelihoods of long series take memory] → They are kept as float32 arrays of draws by values, and
  `loo` and `waic` are computed once and the arrays dropped.

- [A fitted system cannot enter a scikit-learn `Pipeline` or `GridSearchCV`] → The search runs inside the experiment,
  `make_arrays` serves every pipeline, and the user guide shows both.
- [A search multiplies the cost of a fit by the folds and the settings] → Folds run on the executor of the experiment,
  and the user guide shows a small grid.
- [Gymnasium seeds and the run's random stream differ] → `reset(seed=...)` seeds the run's stream, and the test checks
  that two resets with one seed give equal episodes.
- [External environments are not differentiable] → the update laws of `GymnasiumSystem` and `PettingZooSystem` are
  random functions of whole arrays, so their tags hold `stochastic` and not `differentiable`, and
  `train_policy(method='pathwise')` refuses them before running.
- [`SIRVaccinationSystem` has no policy yet] → this change adds its constructor parameter `policy`, since the checker
  scenario reads it, and `PendulumSwingUpSystem` gains the same in `add-off-policy-learning`.

## Open Questions

- Settled on 2026-12-07: `make_environment` and `make_parallel_environment` live in the new module
  `core/systems/_environments.py`, exported from `skcomplex.core.systems`, since they work on any system with a
  `PolicyInteraction`, the runtime may not import the systems, and the model library holds examples, not functions
  every field reads. Gymnasium and PettingZoo stay runtime dependencies, as the constitution requires for a library
  the core uses. `GymnasiumSystem` and `PettingZooSystem` stay in `skcomplex.systems.general.environments`, since they
  are recipes of an element and an interaction. Rejected: both bridges in `skcomplex.systems.general.environments`
  with the two libraries as an optional extra, which would put a function of every system in the model library.
