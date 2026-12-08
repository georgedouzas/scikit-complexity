## MODIFIED Requirements

### Requirement: Scenarios compare policies
An experiment SHALL run named scenarios that override parameters before a run, set start values as data of `prepare`,
and change parameters during it through drive data given to `simulate`.

#### Scenario: Policy at a time
- **WHEN** a scenario holds drive data that halves the harvesting effort at time 50 and the baseline keeps it
- **THEN** both scenarios run with the same seeds, and their results differ only after time 50

### Requirement: Calibration fits parameters to data
`calibrate(system, data, bounds, ...)` SHALL fit the model parameters of a system within bounds to data of any type
`prepare` takes, scoring each candidate against the variables its bindings compare, and SHALL return a frozen
`CalibrationResult` holding the fitted `system`, the `estimates`, and the scores `r2`, `rmse`, `mae`, and `mape`. Its
`method` SHALL default to `'local'`, the local SciPy fit, so a call without `method` keeps its former estimates.

#### Scenario: Recover logistic parameters
- **WHEN** a user calibrates the logistic growth system on data generated with `r = 0.8` and `K = 500` plus 1% noise
- **THEN** `estimates` lies within 5% of the true values and `r2` exceeds 0.99

#### Scenario: Default method
- **WHEN** a user calibrates the logistic growth system without `method` and again with `method='local'`
- **THEN** both results hold the same estimates

#### Scenario: Forcing and observations in one dataset
- **WHEN** a user calibrates a system on one `xarray.Dataset` that holds a forcing parameter and an observed state over
  time
- **THEN** every candidate run is driven by the forcing and scored against the observed state alone

### Requirement: Experiments prepare and simulate systems
Every experiment function SHALL take a system that it clones, sets parameters on, prepares with the history, and
simulates with the query, in the way `cross_val_score` fits and predicts. An experiment that varies only start values,
drive data, or random states SHALL compile once.

#### Scenario: An ensemble prepares once
- **WHEN** a user calls `ensemble(system, n_runs=100, random_state=0)`
- **THEN** the system is compiled once and simulated 100 times with independent streams

#### Scenario: A sweep prepares per point
- **WHEN** a user calls `sweep(system, {'gravity__g': [1.62, 3.71, 9.81]}, horizon=1.4)`
- **THEN** each point clones the system, sets the nested parameter, prepares, and simulates, and the user's system is
  unchanged

#### Scenario: A sweep of start values compiles once
- **WHEN** a user sweeps the dotted state `ball.x` over 10 values
- **THEN** every point prepares the system with its start value as data, and the problem is compiled once

## ADDED Requirements

### Requirement: Experiments route the horizon and the data
Every experiment that runs a system SHALL take `horizon` and `data` and SHALL pass them unchanged to `simulate` and to
`prepare` of every run, as `cross_validate` routes the arguments of `fit`, and SHALL take no `until` or `dt`. An
experiment that fits data SHALL read the frame times from its data and take no `horizon`.

#### Scenario: Horizon of an ensemble
- **WHEN** a user calls `ensemble(system, n_runs=10, horizon=50)`
- **THEN** every run ends at time 50

#### Scenario: Removed arguments
- **WHEN** a user calls `sweep(system, grid, until=10)` or `calibrate(system, data, bounds, dt=0.5)`
- **THEN** Python raises a `TypeError` for the unexpected keyword

#### Scenario: Frames of a calibration
- **WHEN** `calibrate` fits a system to observed values at the times 0, 3, and 9
- **THEN** every candidate run records frames at those times
