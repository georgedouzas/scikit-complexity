## MODIFIED Requirements

### Requirement: Bounds are priors
Every bound of `calibrate` SHALL be a pair `(low, high)`, read as a uniform prior, or a SciPy distribution, read as the
prior of that parameter. Point fits SHALL search within the pair, or within the central 99.9% of the distribution. The
local point fit SHALL search in units of that box, from 0 at its lower bound to 1 at its upper one, so parameters of
very different sizes take steps of the same size.

#### Scenario: Normal prior
- **WHEN** a user calibrates the logistic growth system by MCMC with the prior `scipy.stats.norm(0.8, 0.05)` on `r`
- **THEN** the standard deviation of the samples of `r` is below 0.05 and their mean lies within 0.1 of 0.8

#### Scenario: Bound that is neither
- **WHEN** a user passes the string `'wide'` as the bound of `r`
- **THEN** `calibrate` raises `ValidationError`, whose message asks for a pair or a SciPy distribution

### Requirement: Posterior predictive checks are part of the result
A `CalibrationResult` of a posterior method SHALL hold in `predictive` the 5%, 50%, and 95% quantiles of the simulated
series of posterior draws at the data times, by path, and the share of observed points inside the central 90% band.
The check SHALL run when `predictive` is first read, and once only.

#### Scenario: Well-specified model
- **WHEN** a user calibrates the logistic growth system by MCMC on data from the same system with 5% Gaussian noise
- **THEN** the share of observed points inside the 90% band lies between 0.75 and 1

#### Scenario: Check nobody reads
- **WHEN** a user calibrates by a posterior method and never reads `predictive`
- **THEN** no simulation of the predictive check runs

### Requirement: ABC-SMC samples an approximate posterior
`calibrate` with `method='abc_smc'` SHALL sample an approximate posterior by sequential Monte Carlo approximate
Bayesian computation, comparing the summaries of simulated and observed data with an adaptive distance, and SHALL stop
at a final tolerance or after `budget` simulations. With an `executor` other than `'serial'` it SHALL run its
candidates on that executor, each with its own runs one after the other and a seed of its own.

#### Scenario: Stochastic SIR
- **WHEN** a user calibrates `beta` and `gamma` of the stochastic SIR system by ABC-SMC to the infected counts of one
  run at `beta = 0.3` and `gamma = 0.1`
- **THEN** the central 90% interval of the weighted samples of each parameter holds its true value

#### Scenario: Summary statistics
- **WHEN** a user passes `summary=` a function that maps the series to the final counts of three cell phases
- **THEN** ABC-SMC compares the three counts of every simulation with the three observed counts

#### Scenario: Candidates on a pool
- **WHEN** a user calibrates the logistic growth system by ABC-SMC with `executor='thread'`
- **THEN** the candidates run on a thread pool and the weights of the samples sum to 1

## ADDED Requirements

### Requirement: Repeated candidates reuse their run
A calibration objective SHALL reuse the values of a run when a candidate is scored again with the same parameter
values and seed, without compiling or simulating it again, and the reused values SHALL equal a new run.

#### Scenario: Repeated candidate
- **WHEN** a profile scores the same parameter vector twice with the same seed
- **THEN** the second score reuses the first run, without compiling or simulating, and equals it
