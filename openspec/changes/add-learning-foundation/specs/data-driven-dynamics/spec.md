# Spec Delta

## MODIFIED Requirements

### Requirement: Linear surrogates by mode decomposition
`identify(data, method='dmd')` SHALL learn dynamic mode decomposition and extended DMD from trajectories and SHALL
return an `IdentificationResult` whose `fitted` holds the modes and the eigenvalues and whose `system` `simulate` runs.

#### Scenario: Linear system recovered
- **WHEN** `identify` with the method `'dmd'` runs on a trajectory of a known linear ODE
- **THEN** the continuous eigenvalues in `fitted` of its result equal those of the system matrix within 1e-6

### Requirement: Sparse symbolic surrogates
`identify(data, method='sindy')` SHALL learn sparse symbolic laws from trajectories that the compiler accepts, and
SHALL return them in an `IdentificationResult` whose `fitted` holds the candidate `features` and their
`coefficients`.

#### Scenario: Lorenz rediscovered
- **WHEN** `identify` with the method `'sindy'` runs on a noise-free Lorenz trajectory with the degree 2
- **THEN** it recovers the seven nonzero terms of the Lorenz system with coefficients within 1%

### Requirement: Reservoir surrogates
`identify(data, method='reservoir')` SHALL learn echo state networks and next-generation reservoirs from trajectories
and SHALL return an `IdentificationResult` whose `system` starts at the last sample with the memory of the reservoir,
so its run is the autonomous forecast.

#### Scenario: Chaotic forecast
- **WHEN** a next-generation reservoir is fitted on 40 Lyapunov times of a Lorenz trajectory
- **THEN** the run of its system stays within 10% of the attractor size for at least one Lyapunov time

### Requirement: Identification is scored on held-out samples
`identify` SHALL hold out the end of every run by `validation` and SHALL score the fitted model on the held-out
samples with every metric of `scoring`, functions of the observed and the predicted values, in the dict `scores` of
its result, NaN when no sample is held out. The surrogate methods SHALL score one-step predictions, and the fits of a
given system the forecast of the held-out samples from the start of every run.

#### Scenario: Perfect fit of a linear system
- **WHEN** `identify` with the method `'dmd'` runs on a trajectory of a known linear ODE
- **THEN** `scores['r2']` is 1 within 1e-10, and it is NaN with `validation=0`

#### Scenario: Forecast of a fitted system
- **WHEN** `identify` with the method `'gradient'` fits a logistic growth system to one noise-free run with
  `validation=0.25`
- **THEN** `scores['r2']` scores the run of the fitted system on the last quarter of the times, and is 1 within 1e-6

## ADDED Requirements

### Requirement: Identification returns one result for every method
`identify` SHALL return a frozen `IdentificationResult` for every method, with `system`, `scores`, `fitted`, the
values of its method by name, and the fields of the fits of a given system, which a surrogate method leaves empty.

#### Scenario: Result of a surrogate method
- **WHEN** `identify(data, method='sindy')` runs on a Lorenz trajectory
- **THEN** it returns an `IdentificationResult` whose `fitted` holds `features` and `coefficients`, whose `estimates`
  is empty, and whose `trajectory` is `None`

#### Scenario: The result is frozen
- **WHEN** a user sets the field `system` of the result of `identify`
- **THEN** Python raises `FrozenInstanceError`

### Requirement: Identification pools observed runs
`identify` SHALL read data with a `sample` dimension as one run per sample, pool the runs in one fit for every method,
and take the variables bound with the role drive as control inputs where the method has them.

#### Scenario: Runs along samples
- **WHEN** `identify(data, method='sindy')` reads three noise-free Lorenz runs as one dataset along `sample`
- **THEN** it returns the same coefficients as on the list of the three trajectories within 1e-10

#### Scenario: Drive variables as inputs
- **WHEN** `identify(data, method='dmd')` reads runs along `sample` whose input `u` is a variable bound with the role
  drive
- **THEN** its `fitted` holds `input_matrix` with one column for `u`, as with `u` named in `inputs`
