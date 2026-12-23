# system-data Specification

## Purpose

Lets every system take data in one labelled structure, named variables over named dimensions, and use it in three
roles, to start a run, to drive it, and to compare it with observations, so forecasts with forcing, data assimilation,
calibration and learning all enter a system the same way.

## Requirements

### Requirement: Data converts to one labelled structure
The library SHALL turn a dict of `name: (times, values)`, a pandas DataFrame indexed by time, an `xarray.Dataset` and a
`TrajectoryResult` into an `xarray.Dataset`, through the public function `as_dataset` of `skcomplex.systems`, which
`prepare`, `simulate` and the experiments call on the data they receive. Any other input SHALL raise a
`ValidationError` that names the accepted types.

#### Scenario: Observed series as a dict
- **WHEN** a user calls `as_dataset({'population.x': ([0.0, 1.0, 2.0], [10.0, 14.0, 19.0])})`
- **THEN** the result is an `xarray.Dataset` with the variable `population.x` over the dimension `time`, whose
  coordinate is `[0.0, 1.0, 2.0]`

#### Scenario: A table of forcing
- **WHEN** a user calls `as_dataset` on a DataFrame indexed by time with the columns `forcing.F` and `forcing.G`
- **THEN** the result holds both columns as variables over `time`

#### Scenario: An unknown input
- **WHEN** a user passes a list of numbers as data
- **THEN** a `ValidationError` names the accepted types of data

### Requirement: Trajectories convert to the same structure
`TrajectoryResult.to_dataset()` SHALL return an `xarray.Dataset` that holds every recorded state and observable by
dotted name over `time`, with `member` or the space axes for the values of groups and fields, so the output of one run
can be the data of another.

#### Scenario: Round trip of a run
- **WHEN** a logistic growth run until 20 is converted with `to_dataset()` and passed as data to `calibrate`
- **THEN** the variable `population.x` holds the recorded values over the recorded times, and the calibration reads it
  as observed series

#### Scenario: Values of a group
- **WHEN** a trajectory of a group of 11 voters is converted with `to_dataset()`
- **THEN** `voters.opinion` has the dimensions `time` and `member`, with 11 members

### Requirement: The core reads a fixed vocabulary of dimensions
The core SHALL read the dimensions `time`, `member`, `site` and the axes of a space, `sample`, `episode`, `step` and
`event`, and SHALL keep any other dimension as it is. Aligning data SHALL check that a `member` dimension matches the
size of its group and that space axes match the shape of the space, and SHALL raise a `ValidationError` that names the
variable, the dimension and both sizes otherwise.

#### Scenario: Wrong number of members
- **WHEN** data gives `voters.opinion` 2 values along `member` to a group of 11 voters
- **THEN** preparing raises a `ValidationError` that names `voters.opinion`, `member`, 2 and 11

#### Scenario: Events at irregular times
- **WHEN** data holds reported cases along `event` with a `time` coordinate of irregular times
- **THEN** preparing reads them as a series at those times

#### Scenario: A dimension the core does not read
- **WHEN** data holds a variable over `time` and a dimension `scenario` that no binding reads
- **THEN** preparing keeps the variable as it is and raises no error

### Requirement: Bindings give each data variable a system variable and a role
A system SHALL take the constructor parameter `bindings`, a dict from a data variable to a pair of a dotted system
variable and a role, one of `'start'`, `'drive'` and `'compare'`, such as
`{'obs': ('agent.observation', 'drive')}`. A data variable with no binding SHALL bind to the system variable of the same
name. An unknown role or system variable SHALL raise a `ValidationError` naming the binding and the accepted values.

#### Scenario: Explicit binding of a free name
- **WHEN** a system with `bindings={'temperature': ('forcing.F', 'drive')}` is prepared with data that holds
  `temperature` over time
- **THEN** the parameter `forcing.F` takes the values of `temperature` during the run

#### Scenario: Unbound free name
- **WHEN** data holds the variable `rain`, which no binding names and which is no variable of the system
- **THEN** preparing raises a `ValidationError` that names `rain` and lists the variables of the system

### Requirement: Roles default from the variable and the data
A binding without a role SHALL take a default: a parameter SHALL drive, a state given at one time SHALL start, and a
state or an observable given over time SHALL compare. A value that the rules of an interaction or an agent declare in
`_reports` SHALL be an observable under the path `<owner>.<name>` that the trajectory records. `prepare` SHALL keep the
bindings it resolved, with their roles, in `bindings_`.

#### Scenario: Defaults of a forecast
- **WHEN** a system is prepared with data that holds `forcing.F` over time, `ocean.T` at time 0 and `ocean.T_obs`, an
  observable, over time
- **THEN** `bindings_` gives `forcing.F` the role drive, `ocean.T` start and `ocean.T_obs` compare

#### Scenario: Report of a market
- **WHEN** a Brock-Hommes market is prepared with data that holds `pricing.deviation`, the reported deviation of the
  price, over time
- **THEN** `bindings_` gives `pricing.deviation` the role compare, and calibration fits the market to it

### Requirement: Free names reach interactions as parameters do
A data variable bound to a parameter of an interaction by its dotted path SHALL reach the laws of that interaction as
the value of that parameter at each step, so a law reads data and parameters in one way.

#### Scenario: Features of a learned law
- **WHEN** an interaction `fit` with the parameters `X` and `y` read by its laws is prepared with
  `bindings={'features': ('fit.X', 'drive'), 'labels': ('fit.y', 'drive')}`
- **THEN** at each step its laws read the rows of `features` and `labels` for that step

### Requirement: Start data sets states before the run
A variable with the role start SHALL set its state before the run, one value per member or one shared value, and the
run SHALL start at the time of the start data, or at 0 when it has none. A named starting value, such as `'ground'` for
the whole state of a quantum system, SHALL be accepted as today.

#### Scenario: Opinions of voters
- **WHEN** a voter system built from a group `voters` on `nx.star_graph(10)` and an update law is prepared with data
  `{'voters.opinion': x0}` and simulated
- **THEN** the opinions of the first frame equal `x0`

#### Scenario: Ground state of a chain
- **WHEN** a spin chain is prepared with data `{'chain.state': 'ground'}` and simulated
- **THEN** it starts from the lowest eigenstate of its Hamiltonian

### Requirement: Drive data sets variables as the run goes
A variable with the role drive over `time` SHALL set its system variable at every frame to the data value at the last
data time at or before the frame time, and before its first data time to the value the system holds. Driven values
SHALL be checked against the domain of their variable and SHALL be recorded in the trajectory.

#### Scenario: Forcing of a climate model
- **WHEN** a system with the parameter `forcing.F` is driven by data that steps from 0 to 4 at time 10
- **THEN** the trajectory records `forcing.F` as 0 before time 10 and 4 from time 10

#### Scenario: A driven value outside its domain
- **WHEN** drive data sets the probability of staying in a two-state chain to 1.5 at time 3
- **THEN** a `ParameterError`, caught by `except ValidationError`, names the parameter and the time 3

### Requirement: Compare data scores or pulls the run toward observations
A variable with the role compare SHALL leave a run unchanged unless the learning option of the system uses it. The
experiments that fit a system SHALL score a run against the compare data of its bindings, and a learning option that
assimilates SHALL pull the compared variables toward the data.

#### Scenario: Compare data in a plain run
- **WHEN** a system with the default learning option is prepared with compare data and simulated
- **THEN** the trajectory equals that of the same system prepared without the compare data

### Requirement: Prepare aligns the history and compiles once
`system.prepare(data=None)` SHALL convert and align the data, compile the drive and compare terms into the problem and
set the start values. Preparing again with other data and unchanged parameters SHALL NOT compile again.

#### Scenario: New data, same problem
- **WHEN** a prepared system is prepared again with other start values and other drive data of the same variables
- **THEN** the problem is compiled once, and each run follows its own data

### Requirement: The learning option runs the system over its history
A system SHALL take the constructor parameters `learning` and `learning_params`. `learning=None`, the default, SHALL
learn nothing. `'run'` SHALL run the system over the history with its drive data, and `'nudging'` SHALL also add
`strength * (data - x)` to the change of every compared state, `strength` in `learning_params`. Both SHALL keep the end
state, with any adaptive values the laws changed, in `initial_state_`, and its time in `start_time_`.

#### Scenario: Physical systems learn nothing by default
- **WHEN** a Lotka-Volterra system is prepared with no learning option
- **THEN** `initial_state_` is `None`, `start_time_` is 0, and the run equals the one before this change

#### Scenario: Nudging toward observations
- **WHEN** a Lorenz system started far from the truth is prepared with `learning='nudging'` and compare data of `x` from
  a true run until 20
- **THEN** `initial_state_` lies within 5% of the true state at time 20, and `start_time_` is 20

#### Scenario: Replayed experience trains an agent
- **WHEN** an agent whose update laws change adaptive policy weights is prepared with `learning='run'` and drive data of
  observations, actions and rewards along `episode` and `step`
- **THEN** `initial_state_` holds the policy weights the laws reached at the end of the history

#### Scenario: Nudging a form it cannot change
- **WHEN** a system of jump laws is prepared with `learning='nudging'`
- **THEN** a `ValidationError` names the form and says that nudging needs rate or update laws

### Requirement: Simulate data holds drivers only
The `data` of `simulate` SHALL hold drivers over the horizon, which take precedence over the drive data of `prepare` for
the same variable. A variable of `simulate` data whose role is start or compare SHALL raise a `ValidationError` that
says to pass it to `prepare`.

#### Scenario: A forcing scenario
- **WHEN** a prepared climate system is simulated with `horizon=2100` and data of `forcing.F` from 2025 to 2100
- **THEN** the run follows that forcing from 2025

#### Scenario: Start values in the query
- **WHEN** a user calls `simulate(data={'ball.x': 20.0})`
- **THEN** a `ValidationError` names `ball.x` and says that start values go to `prepare`
