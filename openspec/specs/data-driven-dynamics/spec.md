# data-driven-dynamics Specification

## Purpose
Lets a user fit runnable surrogate systems to trajectories, by mode decomposition, sparse identification of symbolic laws, or reservoir computing, and run them through the same interface as hand-written systems.

## Requirements

### Requirement: Linear surrogates by mode decomposition
`identify(data, method='dmd')` SHALL learn dynamic mode decomposition and extended DMD from trajectories and SHALL
return a dict that holds the modes, the eigenvalues, and a `system` that `simulate` runs.

#### Scenario: Linear system recovered
- **WHEN** `identify` with the method `'dmd'` runs on a trajectory of a known linear ODE
- **THEN** the continuous eigenvalues of its result equal those of the system matrix within 1e-6

### Requirement: Sparse symbolic surrogates
`identify(data, method='sindy')` SHALL learn sparse symbolic laws from trajectories that the compiler accepts, and
SHALL return them in a dict with the candidate `features` and their `coefficients`.

#### Scenario: Lorenz rediscovered
- **WHEN** `identify` with the method `'sindy'` runs on a noise-free Lorenz trajectory with the degree 2
- **THEN** it recovers the seven nonzero terms of the Lorenz system with coefficients within 1%

### Requirement: Surrogates are systems
The result of `identify` SHALL hold `system`, a `System` of one element with ordinary laws whose kinds imply its time,
continuous for mode decomposition and sparse identification of rates, and discrete for reservoirs and sparse
identification of maps with `discrete=True`, and that system SHALL validate and run through `simulate` like a
hand-written system.

#### Scenario: Surrogate validated
- **WHEN** the `system` of the result of `identify` with the method `'sindy'` on a Lorenz trajectory is prepared
- **THEN** it has no error, its time is continuous, and the automatic solver is an ODE solver

#### Scenario: Reservoir under discrete time
- **WHEN** the `system` of the result of `identify` with the method `'reservoir'` is simulated
- **THEN** it declares discrete time, and each step applies the readout once

#### Scenario: Sparse map under discrete time
- **WHEN** the `system` of the result of `identify` with the method `'sindy'` and `discrete=True` is prepared
- **THEN** it has no error, it declares discrete time, and each step applies the fitted map once

### Requirement: Reservoir surrogates
`identify(data, method='reservoir')` SHALL learn echo state networks and next-generation reservoirs from trajectories
and SHALL return a dict whose `system` starts at the last sample with the memory of the reservoir, so its run is the
autonomous forecast.

#### Scenario: Chaotic forecast
- **WHEN** a next-generation reservoir is fitted on 40 Lyapunov times of a Lorenz trajectory
- **THEN** the run of its system stays within 10% of the attractor size for at least one Lyapunov time

### Requirement: Mode decomposition with control inputs
`identify(data, method='dmd')` SHALL take `inputs` in `method_params`, the names of the variables that are control
inputs, and SHALL then fit dynamic mode decomposition with control, `g(t + dt) = A g(t) + B u(t)`, on the variables or
on the observables of its dictionary. Its result SHALL hold `operator` and `input_matrix`, and its `system` SHALL take
every input as a bounded adaptive parameter that its rate laws read and that drive data sets.

#### Scenario: Linear system with input
- **WHEN** the experiment with one input runs on runs of a known linear system driven by a random
  piecewise-constant input
- **THEN** `operator` and `input_matrix` equal the matrices of the system's one-sample map within 1e-6

#### Scenario: Input as a control
- **WHEN** the `system` of the result is simulated with drive data of its input parameter
- **THEN** the trajectory records the input at every frame, and the states follow the fitted map

### Requirement: Identification is scored on held-out samples
`identify` SHALL hold out the end of every run by `validation` and SHALL score the one-step predictions of the fitted
model on the held-out samples with every metric of `scoring`, functions of the observed and the predicted values, as
`score_<name>` entries of its result, NaN when no sample is held out.

#### Scenario: Perfect fit of a linear system
- **WHEN** `identify` with the method `'dmd'` runs on a trajectory of a known linear ODE
- **THEN** `score_r2` is 1 within 1e-10, and it is NaN with `validation=0`

### Requirement: Identification reads the data of systems
`identify` SHALL take its data as any type `prepare` takes, or a list of them for several runs, and SHALL read the
sample spacing from the `time` coordinate, so it takes no `dt`. Runs whose times are not evenly spaced SHALL raise a
`ValidationError` that names the run and the method.

#### Scenario: A trajectory as data
- **WHEN** a user calls `identify(trajectory.to_dataset(), method='sindy')` on a run with frames 0.01 apart
- **THEN** the fit uses the spacing 0.01 and its `system` simulates like a hand-written system

#### Scenario: Uneven times
- **WHEN** a user calls `identify` with `method='dmd'` on a series at the times 0, 1, and 3
- **THEN** a `ValidationError` names the run and the method `'dmd'`

### Requirement: Sparse identification of maps
`identify(data, method='sindy')` SHALL take the setting `discrete`, false by default. With `discrete=True` it SHALL fit
the next sample of every variable as a sparse sum of the candidate monomials of the current sample, SHALL return the
`features` and `coefficients` of that map, and SHALL score the predicted next samples on the held-out samples.

#### Scenario: Logistic map recovered
- **WHEN** `identify` with the method `'sindy'`, `degree` 2, and `discrete=True` runs on 300 iterates of
  `x_(t+1) = 3.7 x_t (1 - x_t)` from 0.3
- **THEN** the coefficients over the features `1`, `x`, and `x^2` equal 0, 3.7, and -3.7 within 1e-6, and
  `score_r2` is above 0.999

#### Scenario: Continuous default unchanged
- **WHEN** `identify` with the method `'sindy'` runs without `discrete` on the same iterates with `dt=1.0`
- **THEN** it fits rates as before, and its coefficients are those of the rate law it fitted before this setting

#### Scenario: Map run as a map
- **WHEN** the `system` of the discrete fit of the logistic map is simulated for 10 steps from 0.3
- **THEN** its states equal the first 11 iterates of the map within 1e-6
