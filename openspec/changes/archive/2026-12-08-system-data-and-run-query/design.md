# Design

## Context

See proposal.md for the motivation. This design is written against the code of 2026-12-04 and assumes that
`simplify-user-specs` (#81) is archived first. Where #81 still edits a requirement this change modifies, the delta
copies the text #81 leaves.

How runs take their settings and data today:

- `BaseSystem.__init__` and `System.__init__` take `until` and `dt` beside `random_state`, `observables`,
  `invariants`, `solver`, `solver_params`, `backend` and `backend_params`. Ready-made systems pass tuned defaults, such
  as `until=20.0, dt=0.1` in `LotkaVolterraSystem`.
- `BaseSystem.simulate(until=None, *, dt=None, initial_state=None, observers=(), schedule=None, clock=None,
  checked=False, record_draws=False, replay=None)` calls `_simulate`, which falls back to `self.until`, `self.dt`,
  `self.initial_state_` and the class attribute `schedule`, then calls `run_problem` of
  `src/skcomplex/core/engine/runtime/_utils.py`.
- `run_problem` builds a `Simulation` (`_simulations.py`) with `until`, `dt`, `schedule` and `initial_state`. The
  simulation advances frames at `step * dt_`, applies every schedule function of time once per frame in
  `_apply_schedule`, and copies the initial values into the problem. A named initial value such as `'ground'` forces a
  new compile, any numeric one does not.
- `initial_state_` is a learned attribute of `BaseSystem`, `None` unless `_prepare` sets it, which one ready-made system
  does. No ready-made system overrides the class attribute `schedule`.
- The experiments carry `until` and `dt` in their private `_Task`, and scenarios carry changes as
  `(time, path, value)` triples that `_schedule` of `_runs.py` turns into step functions. `calibrate` takes a dict of
  `(times, values)` or a `TrajectoryResult`, reads it in `_series_of`, and runs candidates through `simulate_system`
  of `_utils.py` with its own `dt`. `identify` takes arrays or trajectories with a separate `dt`.
- Training data is the `data` argument of `GradientDescentSolver`, a dict with the keys `values`, `weights` and
  `times`, read by the learning compiler. #81 folded the former training interaction into the solver, so no training
  interaction exists in the code, and the Elman network is the only system that builds such data.

Sizes measured on 2026-12-04 with `grep` over `src`, `tests`, `docs` (without `docs/generated`) and `README.md`:

| What | src | tests | docs | README |
| --- | --- | --- | --- | --- |
| `.simulate(` calls | 322 | 1920 | 1611 | 12 |
| `until=` | 1078 | 2064 | 1068 | 8 |
| `dt=` | 997 | 1586 | 657 | 7 |
| `initial_state=` | 23 | 44 | 14 | 1 |
| `schedule=` (simulate, scenarios and unrelated solver options) | 75 | 110 | 23 | 1 |
| files with `until=` or `dt=` | 582 | 560 | 576 | 1 |

In `src/skcomplex/systems`, 714 constructor signatures tune `until` and 571 tune `dt`, in 403 files. The core reads
`self.until` or `self.dt` 90 times. In `docs`, 723 gallery examples and 48 user guide pages hold a call site.

## Goals / Non-Goals

**Goals:**

- One place for each value: settings in the constructor, history in `prepare(data)`, query in `simulate(horizon, data)`.
- One data structure for every input and for the output of a run.
- Learning from data expressed as a run driven by data, so the core needs data in the problem and no separate learning
  mechanism.
- Every ready-made system keeps its trajectory on fixed seeds when simulated with no arguments.

**Non-Goals:**

- An ensemble Kalman filter or any other assimilation method beyond nudging. The option `learning` is shaped to take
  more methods later.
- Reinforcement learning environments or agents. Offline RL data fits the structure, and online RL stays a system
  coupled to another system, as today.
- Interpolating drive data between data times. Drive data steps, as scenario changes step today.
- Moving `clock`, `checked`, `record_draws` or `replay` off `simulate`. Each exists in one place already, so none is a
  second way.
- Lazy or out-of-core data through Dask.
- A new package for data. Placement in a new package would need the user's approval first.

## Decisions

### 1. The run settings rule

| Place | Holds | scikit-learn analog |
| --- | --- | --- |
| constructor | model parameters, `solver`, `solver_params`, `backend`, `backend_params`, `random_state`, `observables`, `invariants`, `bindings`, `learning`, `learning_params` | estimator parameters |
| `prepare(data=None)` | the history: start values, drivers, observations, training data | `fit(X, y)` |
| `simulate(horizon=None, data=None, observers=(), clock=None, checked=False, record_draws=False, replay=None)` | the query: frame times and drivers over them, plus run callbacks and options | `predict(X)` |

`until` and `dt` leave both the constructor and `simulate`. `initial_state=` and `schedule=` leave `simulate`, and the
class attribute `schedule` of `BaseSystem` goes. Alternatives considered: keeping `until` and `dt` on the constructor
only (rejected by the user, since an end time is a question asked of a fitted model, not a property of the model), and
keeping them on `simulate` only with `dt` beside `until` (rejected because one array of frame times says both).

### 2. The name `horizon`

`simulate` takes one argument `horizon`: a number is the end time with frames at the default spacing, and an array is
the frame times. Alternatives considered:

- `times`: plain, but reads as a property of the trajectory and clashes with `TrajectoryResult.times`.
- `t_eval` of `scipy.integrate.solve_ivp`: familiar to SciPy users, but it is only the output times there, with the span
  given separately, and the abbreviation is jargon.
- `fh` of sktime: the closest meaning, a forecasting horizon of relative or absolute steps, but an opaque abbreviation.
- `until`: reads well for a number and badly for an array of times.

`horizon` reads well for both forms, matches the forecasting meaning, and is a full word.

### 3. Meaning of a horizon

- Times are absolute, as `until` is today. The run starts at `start_time_`, 0 unless the start data or the learning
  option set it, and the trajectory holds the start frame followed by every horizon time after it.
- A number `T` gives frames at the default spacing of the form, 1 for discrete forms, and for continuous forms the rule
  `Simulation._get_default_dt` already applies.
- A system that trains or rewrites, or any discrete form, rejects frame times that are not whole steps, with an error
  that names the form and the time.
- `simulate(horizon=None)` reads the private class attribute `_horizon`, which takes the same values. A static system
  needs none. Any other system with neither raises `ValidationError`, built in a variable, that shows how to pass a
  horizon.
- In the engine, `Simulation` takes `times` in place of `until` and `dt`, `_advance_frames` walks those times, and
  `apply` and `extend` take times. The public `run_problem` follows.

The migration writes `_horizon` so the frames stay identical: a system that tuned `until=T, dt=h` gets
`_horizon = np.arange(n + 1) * h` with `n = round(T / h)`, the same products `step * dt_` the simulation computes today,
and a system that tuned only `until=T` gets `_horizon = T`. Each system docstring states its horizon in one sentence,
such as "`simulate()` runs to time 20 in frames 0.1 apart by default."

### 4. xarray as the data model

Data is named variables over named dimensions, the model of `xarray.Dataset`. Libraries surveyed:

- xarray: labelled N-dimensional arrays, the standard of climate, ocean and remote sensing data, reads from pandas,
  netCDF and Zarr, and is actively maintained. Release 2026.12.0 is of 2026-12-03, with releases about every two months
  through 2026. Chosen.
- pandas alone: one index and columns, so members, sites, samples and steps would need a MultiIndex for every variable.
- plain dicts of NumPy arrays: no labels, so every reader would rebuild the alignment xarray gives.
- netCDF4 and Zarr: storage formats, not an in-memory model, and xarray reads both.
- Awkward Array: ragged data, younger API for labelled dimensions, and no time index.

`xarray` becomes a runtime dependency because `skcomplex.core.systems` and `skcomplex.core.engine.runtime` import it.
The floor is `xarray>=2025.11.0`, whose own floors, NumPy 1.26 and pandas 2.2, fit the project floors of NumPy 2.1 and
pandas 2.2.2. The lock already holds 2026.9.0, pulled in by `dit`, `pydmd` and `pysd`, so the install does not grow.
`deptry` then sees it as a direct dependency, and the Project Profile lists it.

### 5. Conversion and placement

- `as_dataset(data)` is a public function of `skcomplex.core.systems`, beside `BaseSystem`, which reads data, and the
  experiments import it from that surface. A dict maps a name to `(times, values)` for a series, or to a plain value or
  array for a value at one time, such as `{'ball.x': 20.0}` or `{'voters.opinion': x0}` along `member`. A DataFrame
  gives its index as `time` and its columns as variables. A Dataset passes through. A `TrajectoryResult` calls
  `to_dataset()`.
- `TrajectoryResult.to_dataset()` lives in `skcomplex.core.engine.runtime` beside the trajectory, as a named method.
- The type alias `Data` replaces `Run` and `Runs` in `skcomplex.core.experiments.types`, moved to the lowest package
  that names its types, so one alias names the accepted inputs.
- Alternative considered: `as_dataset` in the package `skcomplex.core.data`, approved on 2026-11-10 and created by
  `add-learning-foundation` for `observe`, `split_runs`, and `make_arrays`. Rejected, since `prepare` of `BaseSystem`
  calls `as_dataset` and `skcomplex.core.data` sits above `skcomplex.core.systems` in the layers, so the conversion stays
  beside `BaseSystem` and the data package imports it.

### 6. Roles and bindings

- `bindings` is a constructor parameter, a dict from a data variable to `(system variable, role)`, as
  `ColumnTransformer` takes its columns, and `_check` validates the roles and paths with an error that names the system
  and the binding.
- Resolution, in `prepare`: an explicit binding wins. Otherwise a data variable binds to the system variable of the
  same dotted name. Its default role follows the variable and the data: a parameter drives, a state without a `time`
  dimension or at one time starts, and a state or observable over `time` compares. A variable that names nothing
  raises `ValidationError` listing the names of the system.
- Free names, such as `features` bound to `fit.X`, need no new mechanism: they are explicit bindings to parameters of an
  interaction, so data reaches laws by the route parameters take, which fits the rule that model parameters live on
  interactions.
- `bindings_` keeps the resolved dict with every role, which `calibrate` reads to find the compared variables.

### 7. Lowering the roles into the problem

- Start values go where `initial_state` goes today, through the copy of the initial values into the problem. Named
  start values, such as `'ground'`, still compile again, as today.
- Drive values replace the schedule functions. The simulation keeps a private table of `(times, values)` per driven
  entry and sets each entry at every frame with `np.searchsorted(times, t, side='right') - 1`, inside the place where
  `_apply_schedule` runs today, so domain and matrix checks stay as they are. The experiments' step functions in
  `_runs.py` go, since drive data does the same.
- Compare values are kept in the same table with no effect on the run. With `learning='nudging'`, `prepare` appends a
  private interaction that adds `strength * (d - x)` to the rate law of every compared state of a continuous form, or
  to the update law of a discrete form, with `d` a driven hidden parameter. Nudging an observable that is no state, or
  a form with jumps, rules or no time, raises `ValidationError` naming the form or the variable.

### 8. The learning option

- Name: `learning`, a string option with `learning_params`, as `solver` pairs with `solver_params`. Values: `None`, the
  default, learns nothing. `'run'` runs the system over the history with its drive data. `'nudging'` also pulls the
  compared states toward the data, with `strength` in `learning_params`, 1.0 by default.
- What it sets: `initial_state_`, the end state of the history run, adaptive values included, such as the policy
  weights of an agent or the analysis state of an assimilated model, and `start_time_`, the last history time. These
  are learned attributes in the scikit-learn sense, so `simulate` continues from them.
- Alternatives considered for the name: `assimilation` (fits nudging and filters, not replayed experience), `history`
  (names the input, not the choice), `warm_start` (a boolean of scikit-learn with another meaning), `fit_method` (reads
  like an experiment), and `spin_up` (a climate term for running to equilibrium).
- Why learning in `prepare`: learning from data is a run driven by data, so `prepare` reuses `simulate` over the history
  times, with the system's `random_state`, and the core gains no learning mechanism of its own.

### 9. Preparing again without compiling

`_prepared_from` holds the parameter values at the last compile, and the data stays out of `_get_values`. When no
parameter changed and the set of driven and compared entries is unchanged, `prepare` only converts and aligns the new
data, rebinds, sets start values and runs the learning option. A new compared state under nudging changes the laws,
so it compiles again. This keeps experiments that vary start values or drivers at one compile, as they are today.

### 10. Data of `simulate`

The data of `simulate` holds drivers over the horizon only. For the same variable it takes precedence over the drive
data of `prepare` from its first time on. A start or compare variable raises `ValidationError` that says to pass it to
`prepare`.

### 11. Experiments

- Every experiment that runs systems takes `horizon=None` and `data=None` in place of `until`, `dt` and initial states,
  and routes them to `simulate` and `prepare`. `_Task` holds `horizon` in place of `until` and `dt`.
- Scenarios, the dict of dicts that #81 introduces, use the key `data` in place of `schedule`, routed to `simulate` as
  drivers. Dotted state paths in sweep rows and scenario overrides become start data of `prepare`.
- `calibrate`, `calibrate_individuals`, `identifiability`, `posterior_coverage` and `virtual_population` convert their
  data once with `as_dataset`, prepare each candidate with it, simulate at the data times, and score the variables
  that `bindings_` compares. They take no `dt`. `loss='events'` keeps replaying a recorded trajectory through
  `replay`.
- `identify` takes data or a list of data and reads the sample spacing from the `time` coordinate, so `dt` goes, and
  methods that need even spacing reject uneven times with a named error.
- Alternative considered: one dict `params` routed to `simulate`, as scikit-learn routes metadata. Two named keywords
  read better and are checked by Python.

### 12. Training data

`GradientDescentSolver` loses `data`. The learning compiler reads the drive bindings of the nested system's parameters
from the problem, over `sample` or `episode` and `step`, the step weights from variables bound with the role compare to
the loss or a metric, and the ends of inner ODE steps from the `step` coordinate, which replaces the key `times`. A
ready-made system may give default history through a private hook `_get_default_data`, `None` on `BaseSystem`, which
`prepare(data=None)` reads, as `_horizon` gives the default query. `ElmanNetworkSystem` returns its temporal XOR stream
from it, built from `n_bits`, `window` and `random_state`, so its default behaviour stays.

### 13. Constitution

The Project Profile sentence "The settings of its runs, the seed, the end time, the time between frames, and what a run
records or checks, such as observables and invariants, are constructor parameters of the system" becomes the rule of
decision 1, and `xarray` joins the runtime dependencies. This is a MINOR amendment, version 1.18.0.

### 14. Spec deltas

The deltas modify every requirement whose text or scenarios show `until=`, `dt=`, `initial_state=` or the schedule of
`simulate` as code. Scenarios elsewhere that say "runs until 20" in words keep their meaning, since a horizon of 20 ends
at 20. When #81 archives, `openspec validate system-data-and-run-query --strict` runs again, and any MODIFIED block whose
archived text differs from the copy here is rebased. #81 was archived on 2026-12-07 without rewriting the main spec of
`learning-dynamics`, whose requirements still name the removed training interaction and gradient-step law. This change
owns `learning-dynamics`: its delta rewrites every requirement that names either to the settings of
`GradientDescentSolver` (`system`, `trained`, `loss`, `optimizer`, `optimizer_params`, `batch_size`, `truncation`,
`metrics`, `precision`, and the reporters `solver/loss` and `solver/<metric>`), beside the requirements it changes for
data and horizons.

### 15. Order with `add-learning-foundation`

Both changes touch training data. This change lands first, since it is the base of data handling: the data of
`prepare`, its roles, and the end of the `data` argument of `GradientDescentSolver`. `add-learning-foundation` lands
second and rebases on it. It owns no MODIFIED requirement of `learning-dynamics`: observed runs, losses from the noise
of the data, validation, and the shared loop arrive there as ADDED requirements that read the data of `prepare`, so
"Datasets feed inner parameters at every step" has one owner, this change. That change also creates the package
`skcomplex.core.data`, approved on 2026-11-10, for `observe`, `split_runs` and `make_arrays`, above
`skcomplex.core.systems`, so `as_dataset` stays here beside `BaseSystem` and the new package imports it.

## Risks / Trade-offs

- [The migration touches most files of the repository] → Waves by field with at most four agents, a script that
  rewrites the mechanical cases (`until=T, dt=h` in signatures to `_horizon`, `simulate(until=T, dt=h)` to
  `simulate(horizon=...)`), and hand edits for the rest.
- [Frame times drift when `_horizon` is written differently from `step * dt`] → `_horizon` is built as
  `np.arange(n + 1) * h`, and a conformance test compares the trajectories of every catalog system before and after on
  fixed seeds.
- [Importing xarray adds start-up time] → The change measures `python -X importtime -c "import skcomplex.core.systems"`
  before and after, and reports the difference in the commit that adds the import.
- [Converting data per run slows experiments of many runs] → Experiments convert once and pass the Dataset, and
  `prepare` skips compiling when only data changed.
- [Nudging with a large strength makes explicit solvers unstable] → The docstring of `learning_params` says so, and the
  default solver of ODEs detects stiffness.
- [Drive data that steps between frames is seen only at the next frame] → Documented in the guide, with the advice to
  include the data times in the horizon, the same behaviour schedules have today.

## Migration Plan

No deprecation period, since breaking changes need no aliases. The change lands in waves on `development`, each wave
merged before the next starts, with fast checks per merge and the full suite at the end. Rollback is a revert of the
merge commits of the change.

## Implementation Decisions

Choices the implementation made where the decisions above left room, for review.

- `Data` names the trajectory through a protocol, `DatasetSourceProtocol` with `to_dataset()`, so the runtime types do
  not import `TrajectoryResult` and no import cycle forms.
- A composed `System` has no `_horizon`, so its `simulate()` raises the error that shows how to pass a horizon. Only
  ready-made systems hold a tuned horizon.
- `_horizon` keeps the old frames exactly: `np.arange(n + 1) * dt`, `np.arange(n + 1.0)` when `dt` is 1, the end time
  appended when it is no whole number of steps, and the end time alone when a system gave only `until`.
- The data of `simulate` drive the run from their first time, and drive data of `prepare` hold before it. Drive data
  with no time apply from the start of the run.
- A data variable of `simulate` that names a value of a group of agents, held by the agents and not by the state
  vector, drives it, as schedules set agent values before. Other states in the data of `simulate` raise the error that
  sends start values to `prepare`.
- A parameter with members binds by its whole name, such as `cells.rate`, as well as by the name of each member.
- The start time is the time of the start data, and start data at several times raise an error.
- Nudging builds a separate copy of the built system with one private interaction per compared state, runs it over the
  history, and leaves the problem of the user unchanged. It needs rate laws, so it takes only ordinary and stochastic
  differential equations, since an update law takes no second law on the same state.
- Learning leaves the system at the end state of the history, with `start_time_` the last history time. The values of
  agent groups are not carried into `initial_state_`.
- Training data reach the learning problem through `LearningProblem.get_with_data`. Their names are
  `<nested system>.<path>` for the inner values and `solver/<label>` for the step weights of the loss and metrics.
- `ElmanNetworkSystem` draws its stream when it builds, before its weights, so its runs match the old ones, and returns
  it from `_get_default_data`.
- Experiments prepare a shallow copy of the compiled system per run with `prepare_system`, which compiles once and
  keeps runs on threads apart.
- Calibration finds the compared variables by preparing the system with the data once, and every candidate is prepared
  with the same data so forcing drives it. A trajectory recorded for the loss `'events'` still gives its scalar states.
- `identify` no longer takes bare arrays, and every method rejects uneven times, since all of them step one sample at a
  time.
- `orbit_diagram` keeps `transient` and `keep`, and its default horizon is `transient + np.arange(keep)`.
- `as_dataset` names the axes of dict values `member`, then `<name>_dim_<k>`.
- The scenario "Scheduled probability above one" is not met. The engine has never checked the rows of a transition
  matrix that a draw reads, before this change or after it, so the matching test was left out. A check needs the draw
  kernels to validate their weights at run time, which is left for a follow-up.
- `calibrate` with the old `dt=24` in the off-lattice tumour example now runs its candidates at the data times only,
  every 48, which may change that stochastic run.

## Open Questions

- Should drive data later take an interpolation option, such as `drive='previous'` or `'linear'` on the system? The
  step rule of this change stays the default either way.
- Should `replay=` of `simulate` later become data with recorded draws, once data can hold them?
- Which library would back an ensemble Kalman filter as a further value of `learning`? FilterPy has had no release since
  2018, so a survey is needed first.
