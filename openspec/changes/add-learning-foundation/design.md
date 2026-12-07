## Context

- `GradientDescentSolver` (`core/engine/solvers/_gradient_descent.py`) trains parameters of a nested system, named by
  dotted path in `trained`, over epochs, which are the time of the outer system whose solver it is. Its keywords
  `system`, `trained`, `loss`, `data`, `optimizer`, `optimizer_params`, `batch_size`, `truncation`, `metrics`, and
  `precision` are the settings of the training, which a training interaction held until `simplify-user-specs` folded
  it into the solver. It unrolls the nested system on the pure function `traced_` of `JaxBackend`, with one
  `diffrax.diffeqsolve` per inner step for ODEs, and updates the parameters with an Optax optimizer. The learning
  compiler (`core/engine/compile/_learning_compiler.py`) reads the settings into its private record `_Training` and
  makes the trained paths adaptive when it compiles the inner system. Its `data` is a dict with the keys `values`,
  parameter values of shape `(sequences, steps, ...)` on one shared grid of times, `weights`, and `times`.
- `system-data-and-run-query` removes `data` from the solver: training data become the data of `prepare`, bound to the
  inner parameters with the role drive over `sample` or `episode` and `step`, and step weights become compare data of
  the loss or a metric. That change also adds xarray, `as_dataset`, the roles start, drive, and compare, `bindings`,
  and `simulate(horizon, data)`. It lands first, and this change rebases on it.
- `calibrate` (`core/experiments/_calibration.py`) fits parameters named as `get_params` names them, such as
  `growth__r`, within bounds or priors, with SciPy, Optuna, pyabc, and numpyro. Its private
  `_CalibrationObjective.get_traced` compiles a system on JAX and returns the differentiable map from a parameter vector
  to the simulated values at the data times. Its data is one mapping from paths to times and values.
- `identify(data, method=...)` of `core/experiments/_identify.py` learns a surrogate system from series by SINDy, DMD,
  or a reservoir, and returns a `system` that is prepared and simulated like any system. A fitted map runs through an
  `UpdateLaw` with a `Call`.
- A system is prepared and simulated like an estimator is fitted and used to predict: `system.prepare(data)` compiles
  once and takes the history, and `system.simulate(horizon, data)` returns a `TrajectoryResult`. Drive data set
  parameters as the run goes, and `record_draws` and `replay` of `simulate` keep and force named draws. The event
  likelihood of `calibrate` scores recorded draws.
- Interactions own the parameters of their relation and state laws of seven kinds in `laws_` from `_prepare`. An array
  value of an interaction, such as the weight matrices of the Elman network, is a parameter of its shape, addressed by
  path and recorded with its shape. Controls are the values an `ObjectiveLaw` names in `controls`, with their bounds from
  the allowed values in `Annotated` on the element.
- Law functions such as `series`, `lookup`, `normal`, and `categorical` live in `components/laws/utils` and return
  Sage expressions that every backend lowers. `normal` and `categorical` are named draws, kept by `record_draws`.
- The library has no spec. By the constitution, a value a user passes is plain keywords, a list of tuples, or a dict
  checked in the `_check` of its owner, a variant is a string option with a dict of its settings, a value returned to
  users is a frozen `*Result` dataclass, and a record only the library reads is a private frozen dataclass of the
  module that builds it. `Observable` and `Tags` live in `skcomplex.core.components`, the law values in
  `skcomplex.core.components.laws`.
- The drafted changes plan their own learning blocks: `neural_function` and `neural_identification` in
  `add-hybrid-neural-laws`, Equinox training loops in `add-learned-indicators`, `add-generative-samplers`, and
  `add-neural-particle-simulators`, private readers of experiment results in `extend-law-discovery`, and forecast
  errors in `add-torch-surrogates`.

## Goals / Non-Goals

**Goals:**
- Express every data-driven and learning method with the existing concepts: a learned function is a term of a law an
  interaction states, a policy is an interaction, a data set is observed runs in the data of systems, identification
  and training are
  experiments whose results hold a system, and the record of a training is a trajectory.
- One kind of observed data, the data of systems, and one noise option, read by every fit.
- One Optax loop, shared by identification, policy training, and the training of learned analyses.
- Reinforcement learning on any system, with on-policy methods implemented and off-policy and multi-agent methods
  designed so their follow-ups add estimators, not concepts.
- Probes in three fields, on real data where it exists.

**Non-Goals:**
- scikit-learn splitters, scorers, and parameter grids inside `identify`, `calibrate`, and `train_policy`, and the
  Gymnasium and PettingZoo environments. They are the follow-up `add-learning-bridges`. scikit-learn regressors and
  pipelines as learned models and `make_arrays` are part of this change.
- Adapter classes with `fit` and `predict` around systems or experiments. They are rejected below.
- Off-policy methods (Q-learning, soft actor-critic, fitted Q iteration) and multi-agent methods (independent learners,
  centralised critics, self-play). They are designed below and specified by `add-off-policy-learning` and
  `add-multi-agent-learning`.
- Torch models. `add-torch-surrogates` keeps them, trained by their own libraries.
- Mixed effects, covariate maps, and dosing on JAX, which stay in `add-hybrid-neural-laws` on top of these blocks.
- GPU tuning. Everything runs on the CPU in double precision.
- Filters, smoothers, and the likelihood of partially observed stochastic systems by particle filtering. They are
  `add-state-estimation`, which reads the same observed runs and noise option.
- The spread of learned weights over seeds, information criteria, and residual tests. They are `add-learning-bridges`.

## Decisions

### Everything is a system

| Machine-learning notion | Building block |
| --- | --- |
| Data set | observed runs, the data of systems along `sample`, with compared states or observables |
| Observation model, sensor | the compared variables of the data, and the string option `noise` with `noise_params` of the reader |
| Learned model, network, regressor | `learned_function`, a term of a law, with weights as one array parameter of the interaction |
| Hybrid model, universal differential equation | an interaction whose law has a known term and a learned term |
| Learned interaction, learned potential | an interaction whose law calls `learned_function` on the states of its roles |
| Loss | the negative log-likelihood of the `noise` of the reader, or a loss observable |
| Training | a system whose solver is `GradientDescentSolver`, whose time is epochs and whose states are the trained parameters |
| System identification, system from data | the experiment `identify`, whose result holds a system |
| Environment | any system, read through the keywords `observation`, `actions`, `reward`, `terminal`, and `interval` of its policy |
| Agent, controller, policy | `PolicyInteraction`, an interaction whose laws set the actions from its observation |
| Episode, rollout | one `simulate` of a prepared system with recorded draws |
| Reward, return | an observable of the system, summed over decisions with a discount |
| Reinforcement learning | the experiment `train_policy`, whose result holds a system with the trained policy |
| Forecast evaluation | the analysis `forecast_skill` |
| Feature and target arrays | `make_arrays`, from runs to the `X` and `y` of any scikit-learn pipeline |

No machine-learning base class or verb is added. The one new package, `skcomplex.core.data`, holds functions that make
and reshape data, and no class is added for data, noise, or environments. Learned terms are values inside laws, policies are interactions with `prepare` alone, and systems
with learned parts are prepared and simulated like every system.

### scikit-learn inside, not around

Decided on 2026-11-10. A system is the model being simulated, not an estimator, so no system and no experiment is
wrapped in a scikit-learn estimator. scikit-learn enters in three places instead:

- **Learned terms.** A fitted regressor or pipeline is the model of `learned_function`, a term of a law.
- **Model selection inside the experiments.** `identify`, `calibrate`, and `train_policy` accept scikit-learn
  splitters as `cv`, scorers as `scoring`, and parameter grids as `param_grid`, and their frozen results report the
  score of every fold and the selected settings. This is specified by `add-learning-bridges`, since it adds arguments
  and result fields to three experiments and `identify` works without it.
- **Arrays for any pipeline.** `make_arrays` of `skcomplex.core.data` turns runs into `X`, `y`, and `groups`, so any
  pipeline trains on simulated or observed data and any splitter keeps runs whole.

Every family keeps `prepare` and its own verb: systems `simulate`, engine classes `run`, and the other parts none.

Alternatives considered:

- Adapter classes such as `IdentificationEstimator` and `SurrogateEstimator`, with `fit`, `predict`, and `score` around
  `identify` and the surrogate analyses. Rejected: they are a second way of doing what `identify` does, and they make
  a system look like an estimator when it is the model being simulated.
- Systems with `fit` and `predict` themselves. Rejected for the same reasons, and because `prepare` and `simulate`
  already play those roles.

The accepted cost: a fitted system cannot sit inside a scikit-learn `Pipeline` or `GridSearchCV`. Model selection
runs inside the experiments, and pipelines train on the arrays of `make_arrays` or sit inside laws.

### Placement

| Part | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| Observed runs, long frames read as runs | 2, the data of systems along `sample`, read by `as_dataset` | `skcomplex.core.systems`, beside `as_dataset` of `system-data-and-run-query` | ecology (pelt and census counts), epidemiology (reported cases), pharmacology (sparse samples), climate (station series), engineering (sensors), neuroscience (recordings) |
| `noise`, `noise_params` | 2, a string option and its settings, checked by each owner that reads them | `GradientDescentSolver`, `observe`, and the `method_params` of `identify(method='gradient')` | as above |
| `observe`, `split_runs`, `make_arrays` | 2, functions that build the data the fits read and the arrays any pipeline reads, as `sklearn.datasets` and `train_test_split` do | `skcomplex.core.data`, approved on 2026-11-10 | as above |
| `learned_function`, `learned_weights` | 2, a law function the backends lower by the type of its model | `skcomplex.core.components.laws.utils` | ecology and epidemiology (unknown rates), pharmacology (covariate maps), physics (learned potentials, neural cellular automata), engineering (learned controllers), neuroscience (learned couplings) |
| Lowering of learned functions | 2, backend lowering | `core/engine/backends/_jax.py`, `_numpy.py`, and the Numba fallback | as above |
| `PolicyInteraction`, with the environment as its keywords | 2, an interaction whose actions the runtime holds between decisions and whose weights the training finds by type | `skcomplex.core.components.interactions` | engineering (control), epidemiology (interventions), ecology (harvests), economics (decisions of agents), social systems (learning agents), computer science (games) |
| The shared Optax loop and the score estimator | 2, a solver and its estimators | `core/engine/solvers/_gradient_descent.py` | every training |
| `method='gradient'` and `method='derivatives'` of `identify`, and `IdentificationResult` for every method | 2, methods of the one experiment that makes a system from data | `core/experiments/_identify.py` | every field with data |
| `train_policy`, `PolicyTrainingResult` | 2, an experiment over any system with a policy | `skcomplex.core.experiments` | as for `PolicyInteraction` |
| `forecast_skill`, `ForecastSkillResult` | 2, an analysis that reads series by their tags | `skcomplex.core.analysis` | climate, ecology, epidemiology, finance, fluids, and every surrogate |
| `fit_initial`, `fit_noise`, `steps_ahead`, `windows`, and the fits of noise laws | 2, settings of `method='gradient'` in `method_params` | `core/experiments/_identify.py` | ecology and epidemiology (unknown initial populations and reporting noise), neuroscience and climate (long chaotic runs), finance and cell biology (stochastic models) |
| `kind='time'` of `split_runs`, `noise='binomial'` | 2, options of a data function and of every reader of noise | `skcomplex.core.data`, and the owners of `noise` | every field whose data are one run (pelts, outbreaks, climate records), and epidemiology and ecology (under-reported counts) |
| `UniversalLotkaVolterraSystem` | 3, one system | `biology/ecology/_universal_lotka_volterra.py` | biology |
| `LearnedContactSIRSystem` | 3, one system | `biology/epidemiology/_learned_contact.py` | biology |
| `CartPoleSystem` | 3, one system | `engineering/control/_cart_pole.py` | engineering |

The core never imports `skcomplex.systems`. The policy is a core interaction and not a recipe because the runtime
holds its actions between decisions and the training finds its weights and draws by type. The general `ChoiceInteraction` of `systems.general.agents` stays a recipe: it chooses by scores
the user writes, and a learned policy is not a case of it.

### Dependencies

Checked on PyPI on 2026-11-10.

| Library | Version | Released | Status |
| --- | --- | --- | --- |
| equinox | 0.13.8 | 2026-05-05 | Added, the network library of the Diffrax authors, whose modules are pytrees that `jax.grad` and Diffrax take directly |
| xarray | 2026.9.0 | 2026-09-29 | Present once `system-data-and-run-query` lands, the structure of observed runs |
| jax | 0.12.0.1 | 2026-10-21 | Present |
| optax | 0.2.8 | 2026-03-20 | Present, every optimizer |
| diffrax | 0.7.2 | 2026-02-18 | Present, every differentiable ODE solve |
| numpyro | 0.22.0 | 2026-09 | Present, the categorical and normal distributions of policies, their samples and log densities |
| pandas | 3.1.1 | 2026-11-04 | Present, the reader of data frames |
| pysindy | 2.1.0 | 2026-01 | Present, the smoothed derivatives of `method='derivatives'` |
| scikit-learn | 1.9.1 | 2026-09-10 | Present, regressors and pipelines as learned models |

Rejected: Flax, whose modules carry state outside the pytree. Haiku, no longer developed. rlax 0.1.9 (2026-06-12),
the JAX library of reinforcement learning losses, because it requires distrax, which requires `tfp-nightly`, a nightly
build as a hard dependency, and `dm_env` 1.6 of 2022-12-21, past the 24-month limit. The losses of REINFORCE, PPO, and
generalised advantage estimation are a few lines each on Optax and numpyro. stable-baselines3 2.9.2 (2026-10-26) and
skrl 2.1.1 (2026-10-21) train on torch and read Gymnasium environments only, so they are reached through the
Gymnasium bridge of the follow-up, not wrapped. brax 0.14.2 and gymnax 1.0.1 hold their own environments and cannot
step a system of this library.

### Observed data

- **Observed runs are the data of systems.** No class holds them. They are the data of `system-data-and-run-query`, an
  `xarray.Dataset` or any type `as_dataset` reads, with one run per value of the dimension `sample` and the
  observation times on `time`. A variable not observed at a time of a run holds NaN there, so every variable of every
  run keeps its own times, and runs of different lengths end in NaN. Inputs, the control inputs and exogenous series
  of a run, are variables over `sample` and `time` bound with the role drive, held since their last time as drive data
  step. Conditions are variables over `sample` without `time`: a state takes the role start, and a parameter drives
  with one value per run. Observations are states or observables over `sample` and `time`, which take the role compare
  by default. Readouts, such as a reported fraction of a compartment, are observables of the system, given to its
  `observables`, so a compare binding reaches them.
- **Long frames.** `as_dataset` also reads a pandas data frame whose index has the levels `sample` and `time`, one
  column per variable, through `DataFrame.to_xarray`, with NaN where a run has no row at a time of another. A wide
  frame indexed by `time` stays one run, as `system-data-and-run-query` reads it. The function `read_runs` of the
  earlier draft is dropped, since `as_dataset` reads frames and datasets already.
- **Noise.** The noise data were seen with is no class but a string option of its reader, as the constitution makes
  variants: `noise`, one of `'none'`, `'gaussian'`, `'log-normal'`, `'poisson'`, `'negative-binomial'`, and
  `'binomial'`, with `noise_params`, a dict whose key `scale` holds one value or a dict from variable to value, the
  standard deviation, the log standard deviation, the dispersion, or the reporting probability. `observe`,
  `identify`, and `GradientDescentSolver` take both keywords and check them, the solver in `_check`, with an error that
  names the owner and the parameter. Binomial noise draws the reported count from the true count, rounded, with the
  reporting probability, the under-reporting model of epidemiology, and its likelihood uses the continuous extension of
  the binomial coefficient by the gamma function. A public class `Observation` with the paths and the noise was
  considered and rejected: it has no behaviour, and the compared variables already say what is seen.
- **Checks.** `observe`, `split_runs`, `make_arrays`, and the readers of training data refuse data with no run, a
  `time` coordinate that does not increase, and a run in which a variable they read holds no value, naming the
  function, the run, and the variable or time. xarray keeps every run on the same variables, so runs whose paths
  differ, which the earlier draft checked, cannot occur.
- `observe(source, variables, *, noise='none', noise_params=None, times=None, random_state=None)` reads a trajectory,
  a list of trajectories, one run each, or observed runs, any type `as_dataset` reads, a trajectory through
  `TrajectoryResult.to_dataset()`. It samples the states or observables named by `variables` at `times` or at the
  frames, applies its noise with a seeded generator, and returns observed runs along `sample`. The result is labelled
  simulated data in every docstring and example that uses it.
- **Runs come from trajectories, not from experiment results.** Decided on 2026-12-07. `sweep` and `ensemble` return
  dicts of scores, one entry per run, as `cross_validate` does, and keep no trajectory. So `observe` and `make_arrays`
  read runs only: trajectories, lists of trajectories, and the data of systems. The runs of many parameter values are
  the trajectories of prepared clones, such as `[clone(system).set_params(r=r).prepare().simulate() for r in values]`,
  or data recorded elsewhere. The scores of a sweep are already a table: `pandas.DataFrame(sweep(...))` holds one row
  per run with its `param_<name>` and `score_<name>` columns, which a pipeline reads as `X` and `y` directly, so no
  function reads experiment results. Two alternatives were rejected: a keyword of `sweep` and `ensemble` that keeps
  their trajectories, a second return shape of two experiments for one consumer, and a reader of their dicts in
  `skcomplex.core.data`, a second way of reading what `pandas` reads already.
- `split_runs(data, *, validation=0.2, kind='runs', random_state=None)` returns a training and a validation data set, as
  `train_test_split` does. `kind='runs'` splits whole runs so no run leaks into both. `kind='time'` holds out the last
  share of the observation times of every run, as `TimeSeriesSplit` keeps time order, since most real data sets are one
  run, such as the pelt records and the boarding school outbreak of the probes. Its validation runs keep the samples,
  conditions, and inputs of their training runs and hold the later times only, and a fit scores them by running from the
  start of the run, so the held-out values are forecasts of the fitted system. The seed does not change a split by time.
- `make_arrays(data, *, kind='transitions', features=None, targets=None, lags=1, steps_ahead=1, summary='last')`
  reads observed runs, a trajectory, or a list of trajectories, one run each, read as `observe` reads them but without
  noise. It returns `X`, `y`, and `groups`, the index of the run of every row, which `GroupKFold` and the other group
  splitters take so no run is split across training and test rows.
  - `kind='transitions'` gives one row per run and observation time. `X` holds the `features` paths (all observed
    paths by default) at the last `lags` observation times, oldest first, and the inputs of the run at the last of
    them. `y` holds the `targets` paths (the features by default) `steps_ahead` observation times later. So `lags=1`
    and `steps_ahead=1` map states to next states, as the data of a learned map or a reservoir. The keyword is not
    `horizon`, which `system-data-and-run-query` gives the frame times of a run, and it is the name `identify` gives
    the same count of observation steps.
  - `kind='runs'` gives one row per run. `X` holds the `features` paths, by default the variables without `time`,
    such as conditions, each read at the first time of the run when it has one, and `y` holds the `summary` of every
    target path over the run: `'last'`, `'mean'`, `'min'`, `'max'`, or a callable of times and values. So a pipeline
    learns the map from conditions or parameters to outcomes, as an emulator of the system.
  - Rows with a missing value are left out, and paths with their own times enter a row only at the times they share.
  - The name is a verb, as `make_pipeline` and `make_scorer` are, and says the result is new arrays made from the
    runs.
- Every fit reads observed runs. `calibrate` reads data along `sample` as several runs, each prepared with its start
  and drive data, a dict of `(times, values)` being one run. `identify` pools the samples of its data for every method,
  with drive variables as control inputs. The training of `GradientDescentSolver` reads them through the data of
  `prepare`, as below.

### Learned functions

- `learned_function(model, *inputs, weights=None)` in `components/laws/utils/_learned.py` returns one Sage expression
  per output of the model, a call of a private `BuiltinFunction` subclass that holds the static part of the model in a
  registry keyed by its structure, as `series` holds its table. The inputs are expressions of the states and parameters
  the law reads, so a pair law passes the distance and a group law passes member states.
- An Equinox module is split with `equinox.partition(model, equinox.is_array)`. Its arrays become `weights`, the
  expression of one array parameter of the interaction that states the law, such as `s.weights` for an interaction
  constructed with `weights=learned_weights(model)`. `learned_weights(model)` returns the flat vector of the arrays with
  `jax.flatten_util.ravel_pytree`. The parameter is a parameter like any other: its shape follows from its value, it is
  listed by `get_params` as `<label>__weights`, recorded by path, and trained when `trained` names it. No declaration
  and no marker is added. The JAX backend lowers the call to `equinox.combine(unravel(weights), static)(inputs)[k]`,
  vectorised over members and pairs with `jax.vmap`, traced and differentiable. The NumPy backend calls the same
  function compiled with `jax.jit`. The Numba backend falls back to Python with its existing warning.
- A scikit-learn regressor, or a pipeline that ends in one, is cloned when the law is built and called through
  `predict` on the NumPy backend, once per evaluation over all members. It takes no `weights`. An unfitted regressor
  raises `ValidationError` at `prepare` unless the system is the `system` of `identify(method='derivatives')`, which
  fits it. The JAX backend has no form for it, so the compiler reports `not-differentiable`, the issue `calibrate` already
  reads.
- The compiler reports `learned-weights` when the weight vector does not have the length of the module, and
  `learned-inputs` when the number of inputs is not the input size of the model.
- A symbolic learned term is an ordinary expression whose coefficients are parameters of the interaction, such as the
  laws `identify(method='sindy')` returns. `identify(method='gradient')` refines it like any weights, so no third model kind is needed.
- Weights are parameters, so `set_params`, drive data, trajectories, `sweep`, and `calibrate` read them like any
  parameter. A system with learned functions has the tag `differentiable` exactly when every model is an
  Equinox module.
- Array parameters of interactions already exist, as the weight matrices of the Elman network show, so this change
  adds no shape declaration.

### One fit loop

- The loop of `GradientDescentSolver` becomes a private class `_OptaxLoop` of the same module, holding the optimizer,
  its state, the shuffling of batches with the run's random stream, the validation loss, and early stopping. It takes a
  function from parameters and a batch to a loss and its gradient. The solver gives it the pathwise gradient of the
  unrolled run. `train_policy` gives it the score gradient of recorded rollouts. The learned analyses of the drafts that
  build on this change give it their own losses. The engine order holds, since the experiments pass the batches as a
  function and the solver never imports the runtime.
- Observed runs train through the data route of `system-data-and-run-query`. The training data stay the data of
  `prepare` of the system whose solver is `GradientDescentSolver`: drive variables of inner parameters over `sample`
  or `episode` and `step`, as that change defines, and now also compare variables of inner states or observables over
  `sample` and `time`, start variables per sample, and drive inputs over `sample` and `time`. Each run is unrolled on
  the union of its observation and input times, inputs held since their last time, start values set before the run,
  and missing values masked out of the loss. Runs with different times are padded and masked, so a batch compiles
  once. This adds to the requirement "Datasets feed inner parameters at every step", which
  `system-data-and-run-query` owns, and changes none of its scenarios.
- The `loss` of `GradientDescentSolver` is an `Observable`, as today, or the name of a loss: `'squares'`, `'log'` (the
  squares of the logarithms, for concentrations and counts), or `'likelihood'`, the negative log-likelihood of the
  new keywords `noise` and `noise_params` of the solver, read for the compared variables. Poisson and negative
  binomial likelihoods use their continuous extensions in the predicted mean, so gradients exist.
- The new keywords `validation`, `split`, and `patience` of `GradientDescentSolver` hold out the share `validation` of
  the training data with `split_runs`, whole runs with `split='runs'`, the default, or the last times of every run with
  `split='time'`, as the `kind` of `split_runs` chooses, record `solver/validation_loss` every epoch, beside
  `solver/loss`, and stop when it has not fallen for `patience` epochs, keeping the best parameters. The five new
  keywords are stored unmodified and checked in `_check`, and the learning compiler reads them into `_Training` with
  the others.
- The Diffrax solver, tolerances, and adjoint stay those of the solver, lifted to public module constants of
  `core/engine/solvers/_gradient_descent.py` that `identify` and `calibrate(method='variational')` read, so a fit and a
  simulation agree.

### Identification

- **One function.** Decided on 2026-12-07. `identify(data, *, system=None, method='sindy', method_params=None,
  variables=None, scoring=None, validation=0.2, label='surrogate', random_state=None, verbose=0)` of
  `core/experiments/_identify.py` stays the one function that makes a system from data. The fits of a given system are
  two more values of its `method`: `'gradient'` trains named parameters through the run, and `'derivatives'` fits the
  regressors of learned functions to residual rates. `'sindy'`, `'dmd'`, and `'reservoir'` build a surrogate from the
  data alone and refuse a `system`. `'gradient'` and `'derivatives'` clone the `system` given as a keyword and refuse
  a call without one, and they refuse `variables` and `label`, which name the variables and the element of a
  surrogate, since the bindings of the system say what the data compare. Every error names `identify` and the keyword.
  So a system is made from data one way, as scikit-learn has one `cross_validate` for many estimators. A second
  function for the fits of a system was rejected as a second way of doing one thing, and `system` as the first
  positional argument as a break of every call of the surrogate methods.
- **The methods of `identify`.** This change gives five: `'sindy'`, `'dmd'`, and `'reservoir'`, which build a
  surrogate from data, and `'gradient'` and `'derivatives'`, which fit a given system. Every later function that makes
  a runnable system from runs is one more surrogate method, never a function of its own: `'neural_operator'` of
  `add-torch-surrogates`, `'cluster_expansion'` of `extend-law-discovery`, and `'graph_network'`,
  `'hamiltonian_network'`, and `'force_matching'` of `add-neural-particle-simulators`. Each refuses `system`, fills
  `fitted` of `IdentificationResult`, and adds its keys to `METHOD_PARAMS`, and the error for an unknown method lists
  every method that exists at the time.
- `data` is observed runs, any type `prepare` takes, or a list of them. `validation` keeps its meaning for every
  method: the share of the last observation times of every run held out, as `split_runs(kind='time')` holds them out.
  `scoring` scores the fitted system on them: one-step predictions for the surrogate methods, as today, and the forecast
  of the held-out times from the start of every run for the fits of a system. `random_state` seeds every method.
- **Settings of the gradient fit.** They are keys of `method_params`, as `degree` is for `'sindy'`, checked with the
  others by `get_method_params` at the start of the call, with errors that name `identify`, `method_params`, and the
  key. `trained`, required, names parameters as `get_params` names them, such as `predation__weights` or `growth__r`,
  as the bounds of `calibrate` do, and every named parameter becomes a trained state of the training system, so no
  parameter needs a marker. `loss`, `None` by default, takes `'likelihood'` when `noise` is not `'none'` and
  `'squares'` otherwise. `noise` and `noise_params` are the string option of observed data. `fit_initial`, `fit_noise`,
  `steps_ahead`, `windows`, `continuity`, and `paths` are below. `optimizer` and `optimizer_params` are those of
  `GradientDescentSolver`, `'adam'` with a learning rate of 1e-2 by default. `epochs` is 500, `batch_size` is `None`
  for every run, and `patience` is `None` for no early stop.
- **Initial states and noise.** `fit_initial` names dotted states, such as `'prey.x'`, whose initial values are fitted, one
  value per run, started from the first observed value where the state is observed and from the value of the system
  otherwise. `fit_noise=True` fits the scale of `noise` with the likelihood loss, one value per compared variable,
  started from `noise_params`. The key is not `noise`, which names the option. Fitting
  the initial states through the run is the strong constraint 4D-Var of data assimilation, and both are what Carpenter
  (2018) estimates beside the four rates, so the probe compares like for like. The result reports them as
  `initial_states`, a dict from sample to state path to value, and `noise_scales`, a dict from variable to scale.
- **Prediction error and multiple shooting.** Output error through a long run of a chaotic or stiff system has many
  local minima (Kidger 2202.02435, Schoukens and Ljung 1902.00683). `steps_ahead=k` starts a fresh rollout from every
  observation time at which all states are observed and scores the next `k` observations, the k step prediction
  error, which `k=1` makes the one step prediction error of system identification. It raises `ValidationError` naming
  the unobserved states otherwise. `windows=m` cuts every run into `m` windows whose start states are trained, as
  `fit_initial` trains the first one, and adds `continuity` times the squared gap between the end of each window and the
  start of the next, so unobserved states are allowed. `steps_ahead=None` and `windows=None` keep the error of the
  whole run. The key is not `horizon`, which `system-data-and-run-query` gives the frame times of a run, and
  `make_arrays` names the same count `steps_ahead`.
- **Noise laws.** `method='gradient'` accepts systems whose only random laws are `NoiseLaw`s. Every epoch draws
  `paths` Brownian paths per run with `diffrax.VirtualBrownianTree`, seeded from `random_state`, and the loss compares
  the mean and the variance of the paths at every observation time with those of the observed runs that share their
  conditions, so drift and diffusion are both fitted. Gradients are pathwise through Diffrax, after Kidger
  (2202.02435, ch. 4). `JumpLaw`s and random draws in `UpdateLaw`s are still refused, and latent SDEs and SDE GANs are
  left for later.
- `method='gradient'` builds the training system, a `System` that holds the clone as a nested system and whose solver
  is `GradientDescentSolver(system=..., trained=..., loss=..., noise=..., noise_params=..., validation=validation,
  split='time', patience=...)`, prepares it with the observed runs as its data, simulates it with `horizon=epochs`, and
  reads the last or best frame. This is the one path of training, so a user who wants the training as a system writes
  the same solver setting.
- `method='derivatives'` smooths the observed states with pysindy's `SmoothedFiniteDifference`, whose settings are
  the key `smoother_params` of `method_params`, subtracts the known terms of every rate, and fits the scikit-learn
  regressors of the learned functions to the residuals, as SINDy fits a library. It needs every state of a learned rate
  observed, and raises `ValidationError` naming the unobserved state.
- **One result.** `identify` returns a frozen `IdentificationResult` for every method, in place of the dict of the
  surrogate methods, since a value returned to users is a frozen result. Its fields: `system`; `labels` and `states`,
  the variables and the states of a surrogate, empty for the fits of a system; `scores`, the score of every metric of
  `scoring` on the held-out times, NaN when `validation=0`, in place of the `score_<name>` entries; `fitted`, the
  fitted values of the method by name, `features` and `coefficients` of `'sindy'`, `eigenvalues`, `modes`,
  `amplitudes`, `generator`, `input_generator`, `operator`, `input_matrix`, `dictionary`, and `inputs` of `'dmd'`,
  `node`, `readout`, `mean`, and `scale` of `'reservoir'`, and the fitted regressors of `'derivatives'` by
  interaction; `estimates`, parameter name to value, weights excluded; `initial_states`; `noise_scales`; `losses` and
  `validation_losses`, one per epoch; `training_error` and `validation_error`, the root mean squared errors on the
  training and held-out times; and `trajectory`, the run of the training system of `'gradient'`, `None` for the other
  methods. A field a method does not fill is empty, and the docstring says which method fills which field. These field
  names are the convention every function that learns a system follows.
- `identify` is not `calibrate`. `calibrate` fits few named parameters of a known system within bounds and priors, and
  gives uncertainty. `identify` fits many unbounded parameters, learned weights included, over many runs by
  stochastic gradients, and gives a point estimate.

### Reinforcement learning

- **The environment is keywords of the policy.** No environment class is added. What makes a system an environment
  is a group of values the user passes, so by the constitution it is plain keywords of its owner, the policy:
  `observation`, the dotted paths of states or observables it reads, `actions`, a dict from the dotted path of a
  parameter, such as `'push.force'`, to its bounds `(low, high)` for a continuous action or to a list of values for a
  choice, `reward` and `terminal`, observables, and `interval`, the time between decisions, during which the actions
  are held as drive data hold a parameter. Bounds default to the allowed values in `Annotated` of the value, as for
  controls, and must lie inside them. The policy checks them in `_check` with errors that name the policy and the
  keyword. The discount belongs to the training and is the keyword `discount` of `train_policy`. A policy reads its
  observation without noise: noisy sensors and filters belong to `add-state-estimation`. A public class
  `Environment` was considered and rejected, since it has no behaviour of its own.
- `PolicyInteraction(label, *, target, observation, actions, reward, terminal=None, interval=1.0, model,
  weights=None, distribution='normal', scale=0.1)` in `components/interactions/_policy.py`. The role `target` binds the element, group, or nested system the policy
  observes and controls. Its `_prepare` sets `laws_` to one `UpdateLaw` per action, whose value reads
  `learned_function(model, ..., weights=s.weights)` on the observation: the logits of the named draw `categorical` of
  `laws.utils` for choices, the mean of the named draw `normal` of deviation `scale`, clipped to the bounds, for
  continuous actions, or the mean itself with `'deterministic'`. Every draw is named `<label>.action`, so
  `record_draws` keeps it and `replay` forces it. Bound to a group, the policy acts for every member with shared
  weights, and agents of the agent solver read their actions like any value of the group.
- The runtime reads the interval of the interaction by type, as the learning compiler reads the settings of
  `GradientDescentSolver`: it splits the run at the decision times, applies the update laws of the policy there, and
  holds the actions between them as drive data hold parameters, so the laws of the plant read them unchanged on every
  backend. The deterministic policy on the JAX backend is one more term of the traced function, so a closed loop is
  differentiable.
- `train_policy(system, *, method='ppo', method_params=None, trained=None, episodes=16, epochs=200, horizon=None,
  discount=0.99, optimizer='adam', learning_rate=3e-4, executor='serial', random_state=None)` in
  `core/experiments/_policy_training.py`, the same shape as `identify` and `calibrate`. Decided on 2026-12-07. The
  keywords are what every method reads; the settings of one method are keys of `method_params`, listed with their
  defaults in `METHOD_PARAMS` and checked by `get_method_params`, which names `train_policy`, the method, and the key:
  `'ppo'` takes `critic` (required), `gae=0.95`, and `clip=0.2`, and `'reinforce'` and `'pathwise'` take none.
  Flat keywords for the settings of one method were rejected, since a keyword that some methods ignore is a silent
  setting. It clones the system, finds every `PolicyInteraction` by type, and trains their weights, or the parameters
  named by `trained`. The clone is prepared once, and every rollout is one `simulate`
  with recorded draws.
  - `'reinforce'` runs `episodes` rollouts with recorded draws through the runner of `ensemble`, cuts each at the first
    decision where the terminal observable is nonzero or at `horizon`, and takes the gradient of the log densities of
    the recorded actions times the discounted returns minus their mean, Williams (1992).
  - `'ppo'` adds a critic, an Equinox module of the observation passed as `method_params['critic']`, generalised
    advantage estimates
    (Schulman et al. 2015, arXiv 1506.02438), and the clipped surrogate objective of Schulman et al. (2017, arXiv
    1707.06347), with several passes over each batch of rollouts.
  - `'pathwise'` maximises the expected discounted reward through the differentiable run of a system whose tags hold
    `differentiable`, with the deterministic policy, by `GradientDescentSolver`.
- `PolicyTrainingResult` holds `system`, `returns` (mean return per epoch), `losses`, `episodes` (the number of
  rollouts per epoch), and `trajectory` for every method, a trajectory whose times are the epochs and whose series are
  the trained weights, the mean return, and the loss, as the run of a system whose solver is `GradientDescentSolver`
  records an identification.
  So "the record of a training is a trajectory" holds for every method, and `lyapunov`, `rolling`, and plots read the
  training of a policy as they read any run.
- **Off-policy, designed for `add-off-policy-learning`.** A transition is read from recorded runs: the observation, the
  recorded action draw, the reward, and the next observation. The store of transitions is observed runs over `episode`
  and `step`, the data of systems, so data logged elsewhere trains the same way. A Q-function is a second learned
  function passed to `train_policy`, and the temporal-difference loss is one more gradient for `_OptaxLoop`. No new
  concept is needed.
- **Multi-agent, designed for `add-multi-agent-learning`.** Several `PolicyInteraction` parts, each with its own
  observation, actions, and reward, are independent learners trained in one call. A policy bound to a group already
  shares its weights across members. A centralised critic reads the joint observation. PettingZoo exposes the agents
  through the bridges.

### Forecast skill

- `forecast_skill(forecast, truth, *, variables=None, metric='smape', threshold=30.0, baseline='persistence')` in
  `core/analysis/_forecast_skill.py` reads trajectories or arrays. It returns `errors` by lead time and variable, the
  `valid_time`, the first lead at which the error exceeds `threshold`, as in Gilpin's benchmarks of chaotic systems, and
  `skill`, one minus the ratio of the error to that of the baseline. `metric` is also `'nrmse'`. It declares
  `AnalysisTags(DataKind.SERIES)`, so `applicable_analyses` lists it.

### Probes

- **`UniversalLotkaVolterraSystem`** in `biology/ecology/_universal_lotka_volterra.py`, a `BaseSystem` with `prey`,
  `predators`, `r`, `d`, `form='mechanistic'` or `'hybrid'`, `hidden=16`, and `random_state`, whose `_prepare` sets
  `system_`. The hybrid form keeps the growth of hares and the death of lynx and replaces both predation terms by one
  interaction whose laws call one Equinox network of the two populations with two outputs, its weights a parameter of
  that interaction, after the universal differential equations of Rackauckas et al. (2020) that 2306.10335 analyses.
  The data are the hare and lynx pelts of 1900 to 1920 of the build tutorial, as distributed with Carpenter (2018),
  whose posterior means 0.55, 0.028, 0.80, and 0.024 are the reference values of the mechanistic fit. That model also
  estimates the two initial populations and the log-normal noise scale of each series, so the probe fits them with
  `fit_initial` and `fit_noise` under `noise='log-normal'`, and their posterior means are read from the case study as further reference values. The
  held-out years are split with `split_runs(kind='time')`. Primitives: `rates`, `learned-functions`, `observed-data`,
  `learning`.
- **`LearnedContactSIRSystem`** in `biology/epidemiology/_learned_contact.py`, with `population=763`, `beta`, `gamma`,
  `form='constant'` or `'learned'`, and `random_state`. The learned form multiplies the contact rate by a positive
  network of time. The data are the boys confined to bed in the influenza outbreak of a boarding school in the north of
  England in 1978, reported in the British Medical Journal of that year, fetched from that note and checked against the
  copy of the R package `outbreaks`. Only the confined boys are seen, a readout of the infected compartment with
  negative binomial noise, so the probe exercises partial observation and count likelihoods. Its reference values are
  the posterior estimates of Grinsztajn et al. (2021, Statistics in Medicine) for this outbreak. Primitives: `rates`,
  `learned-functions`, `observed-data`, `learning`.
- **`CartPoleSystem`** in `engineering/control/_cart_pole.py`, the cart and pole of Barto, Sutton, and Anderson (1983)
  with the corrected equations of Florian (2007): gravity 9.8, cart mass 1.0, pole mass 0.1, half length 0.5, force 10
  as a choice of push left or right, decisions every 0.02 seconds, reward 1 per decision, and failure past 12 degrees
  or 2.4 metres, the constants of Gymnasium's `CartPole-v1`. The force is a parameter of the push interaction, and
  gravity a parameter of the gravity interaction. Its tuned solver is the explicit Euler solver with steps of 0.02, as
  the reference does, so the bridges follow-up compares the two step by step. Its policy is a `PolicyInteraction`
  whose default keywords give the observation, the action `push.force` with the choices `[-10, 10]`, the reward, the
  terminal observable, and the interval 0.02. A
  return of 475 averaged over 100 episodes of 500 decisions is the threshold at which Gymnasium counts the task solved.
  Primitives: `rates`, `policies`, `learned-functions`, `draws`.

### Follow-up order

1. `add-learning-bridges`: scikit-learn splitters, scorers, and parameter grids inside `identify`, `calibrate`, and
   `train_policy`, a system as a Gymnasium environment and a Gymnasium environment as a system, and the same for
   PettingZoo.
2. `add-off-policy-learning`: Q-learning with a target network, soft actor-critic, and fitted Q iteration from logged
   runs.
3. `add-multi-agent-learning`: independent learners, centralised critics, and self-play, with a probe game.

The drafts that build on this change may follow in any order after it. None needs the follow-ups.

### The data package and its layer

Decided on 2026-11-10. `skcomplex.core.data` is a new package of the core that holds `observe`, `split_runs`, and
`make_arrays`, as `sklearn.datasets` holds what makes data. Observed runs themselves are the data of systems, read by
`as_dataset` of `skcomplex.core.systems`, which `system-data-and-run-query` places beside `BaseSystem`.

The layers contract of `pyproject.toml` runs `experiments`, `analysis`, `systems`, `engine`, `components`, `base`, then
`types`, `enums`, and `errors`. `data` enters between `analysis` and `systems`, so experiments and analyses may import
it and it imports none of them. It imports only `as_dataset` of `skcomplex.core.systems`, `TrajectoryResult` of
`skcomplex.core.engine.runtime`, and the root modules of types and errors. `observe` and `make_arrays` read
trajectories and the data of systems, not the results of experiments, so the package never imports
`skcomplex.core.experiments`. A forbidden contract keeps it from the packages of
`skcomplex.core.components` and from the engine packages other than `runtime`, so data stays a reader of results and
data.

### Decisions of 2026-11-10

- Systems are not scikit-learn estimators, and no adapter class is added, as recorded above.
- Observed runs replace the regular sequences of training data, a breaking change with no alias. Since 2026-12-07
  `system-data-and-run-query` carries the break, by moving training data to the data of `prepare`, and this change
  adds observed runs to that route.
- The package `skcomplex.core.data` is approved and holds `observe`, `split_runs`, and `make_arrays`. The reader
  `read_runs` of that day became `as_dataset` of `system-data-and-run-query` on 2026-12-07.
- The subpackage `skcomplex.systems.general.environments` is approved for the bridges of `add-learning-bridges`.
- From the gap report of the learning drafts, approved the same day: `identify` fits initial states, noise scales, and
  noise laws, and offers prediction error and multiple shooting, `split_runs` splits by time within a run,
  `PolicyTrainingResult.trajectory` exists for every method, and the noise of observed data includes the binomial.
  Filtering, smoothing, and data assimilation are the follow-up `add-state-estimation`, and optimal designs and design
  optimisation the follow-up `add-experimental-design`.

### Fit with the redesigned core

Written after `redesign-core-api` landed on 2026-11-22.

- The values of this change leave the removed package `skcomplex.core.specs`.
- Weights are array parameters of the interaction that states the learned law. The planned whole-number sizes of
  parameter shapes and the marker `adaptive=True` are dropped, since array parameters already have their shape from
  their value, and `trained` names the parameters a fit trains.
- `trained` of `identify` and `train_policy` names parameters as `get_params` does, as `calibrate` names its bounds.
- The policy is an interaction whose laws are update laws with named draws, and the `form='agent'` of the earlier draft
  is dropped, since agents read the values of their group.
- `GradientStepLaw` no longer exists. `GradientDescentSolver` carries the training.
- The data package sits between `analysis` and the `systems` package of the core, which did not exist when it was
  approved.

### Fit with the values of scikit-learn and with system data

Written on 2026-12-07, after `simplify-user-specs` was archived and `system-data-and-run-query` was drafted.

- **No specs.** The constitution has no spec: no class or type alias carries the suffix of a spec. The observation
  model, the observed run, the set of observed runs, and the environment of the earlier draft were frozen specs. None
  had behaviour of its own, so none becomes a class. Observed runs are the data of systems along `sample`, the noise is
  the string option `noise` with `noise_params` of each reader, and the environment is the keywords of
  `PolicyInteraction`. The values returned to users stay frozen results: `IdentificationResult`, `PolicyTrainingResult`,
  and `ForecastSkillResult`. Records only the library reads, such as the batches of the loop, are private frozen
  dataclasses of the modules that build them.
- **No training interaction.** `simplify-user-specs` folded it into `GradientDescentSolver`, whose settings the
  learning compiler reads. The losses by name, the noise, the validation, and the patience of this change are new
  keywords of the solver, stored unmodified and checked in its `_check`.
- **One data route.** Training data are the data of `prepare`, never a keyword of the solver, as
  `system-data-and-run-query` decides. Observed runs reach a training system, `calibrate`, and `identify` through the
  same route, with the roles start, drive, and compare.
- **Order.** `system-data-and-run-query` lands first, since it is the base of data handling: one data structure,
  roles, `prepare(data)`, `simulate(horizon, data)`, xarray, and the removal of `data` from the solver. This change
  lands second and rebases on it. That change owns the MODIFIED requirements of `learning-dynamics`, among them
  "Datasets feed inner parameters at every step" and the rewrite of every requirement that named the training
  interaction. This change only ADDs requirements there, so the two deltas never edit one block.
- **Names freed for the horizon.** `system-data-and-run-query` gives `horizon` the frame times of every experiment that
  runs systems, so the prediction steps of `identify` and the target offset of `make_arrays` are both `steps_ahead`, one
  name for one count of observation steps. The rollout cut of `train_policy` keeps `horizon`, which has that meaning.

### Decisions of 2026-12-07 on the open questions

- **One `identify`.** The fits of a given system are the methods `'gradient'` and `'derivatives'` of the existing
  `identify(data, method=..., method_params=...)`, with the system as the keyword `system` and their settings in
  `method_params`, and every method returns `IdentificationResult`, as recorded under Identification.
- **Runs from trajectories.** `observe` and `make_arrays` read trajectories, lists of trajectories, and the data of
  systems, and the dicts of scores of `sweep` and `ensemble` are read as tables by `pandas`, as recorded under Observed
  data.
- **`steps_ahead` in `make_arrays`.** The target offset of `make_arrays` is `steps_ahead`, as in `identify`, since
  `horizon` names the frame times of a run.

## Risks / Trade-offs

- [Runs of different lengths padded with NaN cost memory on a shared `time` coordinate] → Runs are padded only to the
  union of their times, and a batch reads only its own samples.
- [The registry of static models makes an expression depend on an object outside it] → The key comes from the model
  structure, `clone` and `set_params` keep the model, and a test pickles a system with a learned law and runs it again.
- [Python calls of scikit-learn regressors and NumPy callbacks of Equinox are slow on large groups] → One call per
  evaluation over all members, and the user guide states that JAX is the fast path.
- [Policy gradients have high variance] → PPO with a critic is the default, tests use cart-pole budgets that pass in
  seconds with a loose threshold, and the full threshold is a slow test and the gallery example.
- [Poisson and negative binomial likelihoods of continuous predictions] → The predicted mean is clipped at a small
  positive value, which the docstring states.
- [The real data of the probes are small] → The scenarios check agreement with published estimates and held-out years,
  not the accuracy of a large benchmark.
- [The mean and variance of stochastic paths are noisy estimates of the loss] → `paths` sets the number of paths, the
  seed of every epoch comes from `random_state`, and the scenario fits a process whose stationary moments are known in
  closed form.
- [Multiple shooting adds trained start states that a short run may not determine] → `continuity` weights the gaps,
  and the scenario compares windows with the error of the whole run on a chaotic system where the latter fails.

## Migration Plan

Nothing public is removed by this change. Training data already move from the `data` of `GradientDescentSolver` to the
data of `prepare` in `system-data-and-run-query`, with its migration. `identify` returns `IdentificationResult` in place
of a dict, a breaking change with no alias: `result['system']` becomes `result.system`, `result['score_r2']` becomes
`result.scores['r2']`, and `result['coefficients']` and the other values of a method become `result.fitted[...]`. The
docstrings, the user guide, and the gallery examples that read the dict move in the same change. The calls
`identify(system, data, trained=...)`, `identify(..., noise=True)`, and `identify(..., horizon=k)` of the earlier
draft were never released, and are `identify(data, system=system, method='gradient', method_params={'trained': ...,
'fit_noise': True, 'steps_ahead': k})`.

## Open Questions

- Torch models train outside the one Optax loop, by their own libraries. Whether that stays is the open question of
  `add-torch-surrogates`.
- The runtime reads `PolicyInteraction` by type to hold its actions between decisions. The alternative is a policy in
  a nested discrete system that steps once per decision interval, as co-simulation already steps a discrete child
  inside a continuous parent, so the engine names no interaction class. To be decided before the policy is built.
- Settled on 2026-12-07: the key of `identify(method='gradient')` that names states whose initial values are fitted is
  `fit_initial`, beside `fit_noise`, so `initial` keeps its one meaning, the starting values of the fitted parameters
  in `method_params` of `calibrate(method='local')`.
