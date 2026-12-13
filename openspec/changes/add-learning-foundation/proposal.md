## Why

The library exists to build and simulate systems, and in system theory a learner, a controller, a data set, and an
environment are systems too. Data-driven and machine-learning methods should therefore enter as building blocks of the
same kind: a law whose term is learned, a policy that is an interaction of a system, a fit that is an experiment whose
result holds a system. Today the pieces exist but do not meet. `GradientDescentSolver` trains parameters of a nested
system through an unrolled run, but its training data are regular sequences of parameter values, and
`system-data-and-run-query` moves them to the data of `prepare` without observed states, missing values, or noise.
`calibrate` fits known parameters, but its differentiable run is private. `identify` learns systems from series, but
reads runs its own way. No law can call a network or a regressor, no
interaction can choose actions, and no experiment can train a policy.

The drafted changes, from hybrid laws and learned indicators to torch surrogates and language-model agents, each
plan their own network primitive, their own training loop, their own data reading, or their own dependency on Equinox.
This change defines those shared blocks once, so every draft becomes a realization on top of them and new methods,
from system identification to reinforcement learning, plug into the same parts.

## What Changes

- **Observed data.** No new class. Observed runs are the data of systems of `system-data-and-run-query`, an
  `xarray.Dataset` or any type `as_dataset` reads, with one run per value of the dimension `sample`, irregular times
  and missing values as NaN, inputs bound with the role drive, conditions with start, and observations with compare.
  `as_dataset` also reads a data frame indexed by `sample` and `time`. The noise data were seen with is a string
  option `noise` with `noise_params` of the function or solver that reads it, checked there. A new package
  `skcomplex.core.data`, approved on 2026-11-10, holds the functions that make and reshape data: `observe`, which
  turns trajectories into observed runs with a noise, `split_runs`, which splits whole runs, or the times of every run,
  into training and validation sets, and `make_arrays`, which turns runs or trajectories into the arrays `X` and `y` of
  scikit-learn, from conditions to summaries or from states to the states `steps_ahead` observations later with lags,
  so any scikit-learn pipeline trains on simulated or observed data. `sweep` and `ensemble` keep returning dicts of
  scores, which `pandas` reads as tables, so no function reads the results of experiments. Every fit reads
  observed runs: `calibrate`, `identify`, and the training of `GradientDescentSolver`.
- **Learned functions in laws.** New law function `learned_function(model, *inputs, weights=...)` that calls a learned
  model inside any law an interaction states. The model is an Equinox module, whose weights are one array parameter of
  the interaction that the JAX and NumPy backends lower and differentiate, or a scikit-learn regressor or pipeline,
  which the NumPy backend calls. A learned term added to a known term is a hybrid law, a learned pair energy is a
  learned interaction, and a symbolic term with trained coefficients needs nothing new.
- **One fit loop.** The Optax loop of `GradientDescentSolver` becomes the one loop of the library. It takes batches of
  runs and a gradient from one of two estimators, pathwise through a differentiable run or by the score of recorded
  draws, with the new keywords `validation` and `patience` for validation runs and early stopping. Losses follow from
  the new keywords `noise` and `noise_params` of the solver: squares,
  squares of logarithms, or the likelihood of Gaussian, log-normal, Poisson, negative binomial, or binomial noise, the
  last for counts reported with a probability, as under-reported cases are.
- **Observed runs train.** Decided on 2026-11-10 and rebased on `system-data-and-run-query`. The training data of a
  system whose solver is `GradientDescentSolver` stay the data of its `prepare`, and may now hold observed runs:
  inner states or observables compared over `sample` and `time`, runs of different lengths, and missing values.
- **scikit-learn inside, not around.** Systems are not scikit-learn estimators, and no class gains `fit` or
  `predict`. scikit-learn enters as learned terms of laws and through `make_arrays`, and its splitters, scorers, and
  parameter grids enter `identify`, `calibrate`, and `train_policy` in `add-learning-bridges`. Systems keep `prepare`
  and `simulate`, engine classes `prepare` and `run`, and the other parts `prepare` alone.
- **Identification is one experiment.** The existing `identify(data, method=..., method_params=...)` gains the
  keyword `system` and two methods that fit a given system: `method='gradient'` clones it and trains the parameters
  named by `method_params['trained']`, learned weights included, through the run with the shared loop, and
  `method='derivatives'` fits its scikit-learn regressors to the residual rates of observed states. The settings of
  the gradient fit are keys of `method_params`: it also fits the initial states of every run and, with `fit_noise`,
  the scale of its `noise`, as published fits of real data do, fits systems whose stochastic laws are noise laws
  through Diffrax, and replaces the error of the whole run by the error of `steps_ahead` predictions or of windows
  (multiple shooting) for long or chaotic runs. **BREAKING:** every method returns a frozen `IdentificationResult`,
  whose `system` is the fitted clone or the surrogate, in place of the dict of `'sindy'`, `'dmd'`, and `'reservoir'`.
- **Reinforcement learning.** New core interaction `PolicyInteraction`, a policy as a part of the system, whose laws
  set the actions from a learned function of the observation by a named categorical, normal, or deterministic draw.
  Its plain keywords read any system as an environment: `observation`, the paths it reads, `actions`, a dict from a
  parameter path to bounds or a list of choices, `reward` and `terminal`, observables, and `interval`, the time
  between decisions, all checked in its `_check`. No environment class is added. New
  experiment `train_policy(system, *, method, method_params, ...)` with `'reinforce'` and `'ppo'`, on-policy by the score of recorded
  draws, and `'pathwise'`, through the differentiable run of a system. It returns a frozen `PolicyTrainingResult` whose
  `system` holds the trained policy and whose `trajectory` records the training, epoch by epoch, for every method. A
  policy bound to a group acts for every member with shared weights. Off-policy and multi-agent methods are designed
  here and specified by follow-up changes.
- **Forecast skill.** New analysis `forecast_skill(forecast, truth, ...)` that scores a forecast against the truth by
  lead time, with the valid prediction time and the skill against persistence, for every learned or pretrained
  forecaster.
- **Probes.** New systems, each with model parameters, reference values, and a gallery example:
  - `UniversalLotkaVolterraSystem` in `biology/ecology`, the predator and prey model with a learned predation term,
    identified from the hare and lynx pelt records that the user guide already uses
  - `LearnedContactSIRSystem` in `biology/epidemiology`, an outbreak whose contact rate is a learned function of time,
    identified from the bed-confined counts of the 1978 boarding school influenza outbreak, observed partially and with
    count noise
  - `CartPoleSystem` in `engineering/control`, the cart and pole of Barto, Sutton, and Anderson (1983), balanced by a
    policy trained with `train_policy`
- **Dependencies.** Equinox 0.13.8 becomes a runtime dependency. xarray comes with `system-data-and-run-query`.
- **Order.** `system-data-and-run-query` lands first, since it is the base of data handling, and owns the MODIFIED
  requirements of `learning-dynamics`. This change rebases on it and only adds requirements there.

## Capabilities

### New Capabilities

- `observed-data`: observed runs as data along `sample` with irregular times, missing values, inputs, and
  conditions, long data frames read as runs, noise as a string option of its reader, simulated observations, splits of
  runs, and the arrays of scikit-learn made from runs.
- `learned-functions`: Equinox modules and scikit-learn regressors and pipelines called from laws, weights as array
  parameters of interactions, hybrid laws, and learned interactions.
- `reinforcement-learning`: systems read as environments, policies as interactions, and the training of policies as an
  experiment.

### Modified Capabilities

- `learning-dynamics`: observed runs train the inner system through the data of `prepare`, losses follow from the
  noise of the solver, validation runs stop training early, and the Optax loop is shared with every training, all as
  ADDED requirements.
- `experiments`: the fits of a given system by `identify`, and `calibrate` reads observed runs.
- `data-driven-dynamics`: `identify` pools observed runs along `sample` and returns `IdentificationResult` for every
  method.
- `trajectory-analysis`: the forecast skill of learned and pretrained forecasters.
- `model-library`: the universal Lotka-Volterra, learned contact SIR, and cart-pole systems.
- `package-layout`: the package `skcomplex.core.data` and its place between analysis and the systems of the core.

## Impact

- Core: `as_dataset` of `core/systems`, a new module `components/laws/utils/_learned.py`, the JAX and NumPy backends
  and the Numba fallback, `components/interactions` with the new module `_policy.py`,
  `core/engine/solvers/_gradient_descent.py`, `core/engine/compile/_learning_compiler.py`, a new module
  `_policy_training.py` in `core/experiments`, `_calibration.py`, `_identify.py`, a new
  `core/analysis/_forecast_skill.py`, and the new package `core/data` with its layer in the import contracts of
  `pyproject.toml`.
- Systems: new modules in `biology/ecology`, `biology/epidemiology`, and `engineering/control`.
- API: no public class is removed, and every new value a user passes is a plain keyword, list, or dict checked by its
  owner. `GradientDescentSolver` gains the keywords `noise`, `noise_params`, `validation`, `split`, and `patience`, and
  its `loss` takes the names `'squares'`, `'log'`, and `'likelihood'`. `identify` gains `system` and the methods
  `'gradient'` and `'derivatives'`, and returns `IdentificationResult` in place of a dict.
- Dependencies: `equinox>=0.13.8` (0.13.8, released 2026-05-05). xarray, JAX, Optax, Diffrax, numpyro, pandas,
  pysindy, and scikit-learn are already runtime dependencies once `system-data-and-run-query` lands.
- Docs: sections in the build, calibrate, experiments, and analysis pages of the user guide, three gallery examples,
  and the inventory primitives `observed-data`, `learned-functions`, and `policies`.
- Follow-up drafts, in order: `add-learning-bridges` (scikit-learn splitters, scorers, and parameter grids inside
  `identify`, `calibrate`, and `train_policy`, information criteria and residual tests, and Gymnasium and PettingZoo
  environments), `add-off-policy-learning`, and `add-multi-agent-learning`. `add-state-estimation` (filters,
  smoothers, and data assimilation on observed runs and their noise) and `add-experimental-design` (optimal designs and design
  optimisation) also build on it.
- Drafts that build on it: `add-hybrid-neural-laws`, `extend-law-discovery`, `add-learned-indicators`,
  `add-generative-samplers`, `add-neural-particle-simulators`, `add-equilibrium-census`, `add-torch-surrogates`,
  `extend-network-and-emergence-measures`, `add-diversity-search`, and `add-language-model-agents`.
