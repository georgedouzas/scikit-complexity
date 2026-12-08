## ADDED Requirements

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

## MODIFIED Requirements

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
