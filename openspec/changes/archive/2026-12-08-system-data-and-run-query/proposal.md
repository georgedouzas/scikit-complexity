# Proposal

## Why

The end time and the time between frames of a run are both constructor parameters of every system and arguments of
`simulate` that override them for one call, a second way with no scikit-learn analog. Data has no general place in a
system either: observed series reach a run only through `calibrate`, forcing only through `schedule=`, starting values
only through `initial_state=`, and training data only through the `data` argument of `GradientDescentSolver`. This
change gives a system one place for its settings, one for its history, and one for its query, as an estimator has its
constructor, `fit(X, y)` and `predict(X)`, and gives every kind of data one structure. It lands after
`simplify-user-specs` (#81) is archived.

## What Changes

- **Run settings rule.** The constructor holds the model and how it is computed: model parameters, `solver`,
  `solver_params`, `backend`, `backend_params`, `random_state`, `observables`, `invariants`, the new `bindings`, and the
  new learning option. `prepare` takes the history. `simulate` takes the query.
- **BREAKING:** `until` and `dt` leave the constructor of `BaseSystem`, `System` and every ready-made system, and leave
  `simulate`. One argument `horizon` replaces them in `simulate`: a number, the end time with frames at the default
  spacing of the system, or an array of frame times, like the forecasting horizon `fh` of sktime.
- **BREAKING:** the tuned end time and frame spacing of each ready-made system move to the private class attribute
  `_horizon`, documented in the system docstring, which `simulate` uses when no horizon is given.
- **One data structure.** Data is named variables over named dimensions, the model of xarray, which becomes a runtime
  dependency. A dict of `name: (times, values)`, a pandas DataFrame, an `xarray.Dataset` and a `TrajectoryResult` all
  convert to an `xarray.Dataset`, and a trajectory converts back with a named method, so data in and data out share
  one structure. The core reads the dimensions `time`, `member`, `site` and the space axes, `sample`, `episode`, `step`
  and `event`, and keeps any other dimension as it is.
- **Three roles of data.** A binding maps a data variable to a system variable and a role: start sets a state before
  the run, drive makes a variable take the data values as the run goes, and compare pulls a variable toward the data
  or scores it against them. A parameter defaults to drive, a state at one time to start, and a state or observable
  over time to compare. A free name binds to a declared role of an interaction, so data reaches laws by the route
  parameters take.
- **BREAKING:** `system.prepare(data=None)` checks and aligns the data with members, sites and times, compiles drive and
  compare terms into the problem, sets the start values, and, when the learning option asks for it, runs the system
  over the history and keeps what it learned, such as `initial_state_` and the learned adaptive values. Only the data
  changing skips compiling again.
- **BREAKING:** `system.simulate(horizon=None, data=None, observers=(), ...)` runs from the prepared state. Its `data`
  holds drivers over the horizon only. `initial_state=` and `schedule=` are removed, and the class attribute
  `schedule` of `BaseSystem` goes.
- **BREAKING:** the experiments that run systems take `horizon` and `data` instead of `until`, `dt`, initial states
  and schedules, and route them to `simulate` and `prepare`, as `cross_validate` routes the arguments of `fit`.
  `calibrate`, `calibrate_individuals`, `identifiability`, `posterior_coverage` and `identify` take the same data type,
  and read frame times and sample spacing from its time coordinate.
- **BREAKING:** `GradientDescentSolver` loses its `data` argument. Training data reaches the nested system through the
  data of `prepare`, bound to its parameters with the drive role over the dimensions `sample` (or `episode`) and
  `step`.
- The constitution's Project Profile states the new rule for run settings and adds `xarray` to the runtime
  dependencies.

## Capabilities

### New Capabilities

- `system-data`: the data a system takes, its conversion to one labelled structure, its dimensions, the roles start,
  drive and compare, bindings and their defaults, the learning option of `prepare`, and the learned attributes it sets.

### Modified Capabilities

- `simulation`: `simulate` takes `horizon` and drivers, the default horizon is a private class value, initial states and
  schedules become data, and frames follow the horizon.
- `base-interfaces`: ready-made systems keep run settings off their constructor, and `prepare` takes data and keeps
  what it learns.
- `model-catalog`: tuned run settings become the private `_horizon` and the defaults of `observables` and
  `invariants`.
- `model-library`: ready-made systems take no `until` or `dt` and hold their tuned horizon as a private class value.
- `experiments`: experiments route `horizon` and `data`, scenarios carry drivers as data, and calibration reads system
  data.
- `learning-dynamics`: training data, step weights and optimizer schedules arrive as bound data, epochs follow the
  horizon, and every requirement that names the removed training interaction or gradient-step law names the settings
  of `GradientDescentSolver`.
- `data-driven-dynamics`: identification takes the data structure, and identified systems are driven by data.
- `system-modeling`: invariants are a setting of the system, not an argument of `simulate`.

## Impact

- `src/skcomplex/core/systems` (`BaseSystem`, `System`), `src/skcomplex/core/engine/runtime` (`run_problem`,
  `Simulation`, `TrajectoryResult`), `src/skcomplex/core/engine/compile` (drive and compare terms),
  `src/skcomplex/core/engine/solvers/_gradient_descent.py`, every module of `src/skcomplex/core/experiments`, and every
  ready-made system of `src/skcomplex/systems`, most of which tune `until` and `dt` today.
- The tests that mirror these modules, the user guide pages, the gallery examples, the README and the constitution.
- New runtime dependency `xarray`, already installed through `dit`, `pydmd` and `pysd`.
- Lands after `simplify-user-specs` (#81) and before `add-learning-foundation`, which rebases on it and reads its
  data for training, identification and observed runs.
