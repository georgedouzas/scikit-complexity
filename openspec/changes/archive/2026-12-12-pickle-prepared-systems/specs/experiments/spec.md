## MODIFIED Requirements

### Requirement: Posterior coverage is an experiment
`posterior_coverage(system, bounds, times, ...)` SHALL draw parameters from the priors, simulate data at them, calibrate
each data set with a posterior method, and return a frozen `CoverageResult` with the empirical coverage of the central
credible intervals at each requested level, by parameter, and the rank of every true value among its samples. Each
calibration in its results SHALL hold its fitted system unprepared, so the calibrations run on any executor.

#### Scenario: Calibrated posterior
- **WHEN** a user calls `posterior_coverage` on the logistic growth system with MCMC, 40 truths, and the levels 0.5 and
  0.9
- **THEN** the empirical coverage at each level lies within 0.2 of the level for every parameter

#### Scenario: Calibrations on processes
- **WHEN** a user calls `posterior_coverage` with `executor='process'`
- **THEN** it returns the truths and ranks of the serial run, and every calibration holds its fitted system unprepared
