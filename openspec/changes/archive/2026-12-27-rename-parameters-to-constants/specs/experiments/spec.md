## RENAMED Requirements

- FROM: `### Requirement: Designs sweep parameters and initial states`
- TO: `### Requirement: Designs sweep constants and initial states`

- FROM: `### Requirement: Sensitivity analysis ranks parameters`
- TO: `### Requirement: Sensitivity analysis ranks constants`

- FROM: `### Requirement: Calibration fits parameters to data`
- TO: `### Requirement: Calibration fits constants to data`

- FROM: `### Requirement: Virtual populations keep plausible parameters`
- TO: `### Requirement: Virtual populations keep plausible constants`

## MODIFIED Requirements

### Requirement: Designs sweep constants and initial states
A design SHALL be the `design=` argument of `sweep`, one of `'grid'`, `'random'`, `'latin_hypercube'`, and `'sobol'`,
which gives the rows of model constants and dotted initial states or component params that the system runs over.

#### Scenario: Orbit diagram sweep
- **WHEN** a user sweeps the growth rate of the logistic map over 200 values and keeps its last 100 values per run
- **THEN** the result holds 200 rows with the swept rate and the kept values

#### Scenario: Design without an experiment
- **WHEN** a user calls `sweep(system, {'r': (0.5, 1.5), 'K': (100, 1000)}, design='sobol', n=64)`
- **THEN** the result holds 64 runs, each with a value of `r` and of `K` inside its bounds

### Requirement: Scenarios compare policies
An experiment SHALL run named scenarios that override params before a run, set start values as data of `prepare`,
and change constants during it through drive data given to `simulate`.

#### Scenario: Policy at a time
- **WHEN** a scenario holds drive data that halves the harvesting effort at time 50 and the baseline keeps it
- **THEN** both scenarios run with the same seeds, and their results differ only after time 50

### Requirement: Sensitivity analysis ranks constants
The experiments layer SHALL hold `sensitivity`, a function that, called on a system with bounds,
computes one-at-a-time effects, Morris elementary effects, or Sobol indices of an output with respect to those
bounds, and returns them as fields of its result.

#### Scenario: Sobol indices of a known function
- **WHEN** a user calls `sensitivity` on the Ishigami function wrapped as a system with `method='sobol'`
- **THEN** the first-order indices in `first_order` of its result match the known values within 0.05

### Requirement: Calibration fits constants to data
`calibrate(system, data, bounds, ...)` SHALL fit the model constants of a system within bounds to data of any type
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
- **WHEN** a user calibrates a system on one `xarray.Dataset` that holds a forcing constant and an observed state over
  time
- **THEN** every candidate run is driven by the forcing and scored against the observed state alone

### Requirement: Experiments are functions
Sweeps, ensembles, scenarios, sensitivity, basin stability, calibration, and posterior coverage SHALL be
public functions of a system or of a factory of systems, in the role of `validation_curve`, `cross_validate` with
repeats, and the search functions of scikit-learn, and SHALL return tidy results. Every experiment SHALL check the tags
it needs, such as `stochastic` for an ensemble over seeds or `differentiable` for gradient calibration.

#### Scenario: A sweep
- **WHEN** a user calls a sweep of a system over one param with a bound analysis
- **THEN** it returns a table with one row per value and the analysis's result per row

#### Scenario: Calibration fits a system
- **WHEN** a user calls `calibrate` on a system and observed data
- **THEN** it returns a `CalibrationResult` whose `system` holds the system with the fitted constants

#### Scenario: Variational calibration needs a differentiable system
- **WHEN** a user calls `calibrate` with `method='variational'` on a system whose tags do not hold `differentiable`
- **THEN** it raises `ValidationError`, whose message names the tag `differentiable` and the methods that do not need it

### Requirement: Bounds are priors
Every bound of `calibrate` SHALL be a pair `(low, high)`, read as a uniform prior, or a SciPy distribution, read as the
prior of that constant. Point fits SHALL search within the pair, or within the central 99.9% of the distribution. The
local point fit SHALL search in units of that box, from 0 at its lower bound to 1 at its upper one, so constants of
very different sizes take steps of the same size.

#### Scenario: Normal prior
- **WHEN** a user calibrates the logistic growth system by MCMC with the prior `scipy.stats.norm(0.8, 0.05)` on `r`
- **THEN** the standard deviation of the samples of `r` is below 0.05 and their mean lies within 0.1 of 0.8

#### Scenario: Bound that is neither
- **WHEN** a user passes the string `'wide'` as the bound of `r`
- **THEN** `calibrate` raises `ValidationError`, whose message asks for a pair or a SciPy distribution

### Requirement: Global point fits search the bounds
`calibrate` with `method='global'` SHALL search the bounds with a seeded tree-structured Parzen estimator for `budget`
evaluations of the loss, and SHALL return the best evaluated constants as the estimates.

#### Scenario: Rough loss of a stochastic model
- **WHEN** a user calibrates the two belief constants of the Brock-Hommes system to its own simulated prices with
  `method='global'`, a budget of 200, and seed 0, twice
- **THEN** both calls return the same estimates, and the loss at them is below the loss at the midpoints of the bounds

### Requirement: ABC-SMC samples an approximate posterior
`calibrate` with `method='abc_smc'` SHALL sample an approximate posterior by sequential Monte Carlo approximate
Bayesian computation, comparing the summaries of simulated and observed data with an adaptive distance, and SHALL stop
at a final tolerance or after `budget` simulations. With an `executor` other than `'serial'` it SHALL run its
candidates on that executor, each with its own runs one after the other and a seed of its own.

#### Scenario: Stochastic SIR
- **WHEN** a user calibrates `beta` and `gamma` of the stochastic SIR system by ABC-SMC to the infected counts of one
  run at `beta = 0.3` and `gamma = 0.1`
- **THEN** the central 90% interval of the weighted samples of each constant holds its true value

#### Scenario: Summary statistics
- **WHEN** a user passes `summary=` a function that maps the series to the final counts of three cell phases
- **THEN** ABC-SMC compares the three counts of every simulation with the three observed counts

#### Scenario: Candidates on a pool
- **WHEN** a user calibrates the logistic growth system by ABC-SMC with `executor='thread'`
- **THEN** the candidates run on a thread pool and the weights of the samples sum to 1

### Requirement: MCMC samples the posterior of a likelihood
`calibrate` with `method='mcmc'` SHALL sample the posterior of the Gaussian likelihood or of the event likelihood with
`n_samples` draws per chain. It SHALL use a gradient-based sampler on a differentiable system and a gradient-free
ensemble sampler otherwise.

#### Scenario: Logistic posterior
- **WHEN** a user calibrates the logistic growth system by MCMC on data with 2% noise, with four chains of 500 samples
- **THEN** the diagnostics hold a split R-hat below 1.05 and an effective sample size above 200 for every constant

### Requirement: The event likelihood scores the model's own draws
`calibrate` with `loss='events'` SHALL take as data a trajectory recorded with its draws, and SHALL score candidate
constants by the log-probability of those draws when the run is replayed under the candidate constants.

#### Scenario: Bounded confidence from interactions
- **WHEN** a user calibrates `confidence` of the stochastic Deffuant system with steepness 50 by `loss='events'` on a
  recorded run of 100 agents over 50 steps at `confidence = 0.25`
- **THEN** the estimate lies within 0.02 of 0.25

#### Scenario: Gillespie firings
- **WHEN** a user calibrates `beta` and `gamma` of the stochastic SIR system by `loss='events'` on one recorded
  Gillespie run of 1000 people
- **THEN** both estimates lie within 10% of the true values

### Requirement: Posterior results hold samples and diagnostics
A `CalibrationResult` of a posterior method SHALL hold the samples by constant as `samples`, their normalised weights
as `weights`, the diagnostics of the method as `diagnostics`, and the posterior median as `estimates`. A point fit SHALL
hold `None` in `samples`, `weights`, and `predictive`.

#### Scenario: Fields of a point fit
- **WHEN** a user calibrates with `method='local'`
- **THEN** `samples`, `weights`, and `predictive` are `None`, and `covariance` holds the Jacobian covariance

#### Scenario: Diagnostics of ABC-SMC
- **WHEN** a user calibrates with `method='abc_smc'`
- **THEN** `diagnostics` holds the tolerance and the acceptance rate of every generation

### Requirement: Posterior coverage is an experiment
`posterior_coverage(system, bounds, times, ...)` SHALL draw constants from the priors, simulate data at them, calibrate
each data set with a posterior method, and return a frozen `CoverageResult` with the empirical coverage of the central
credible intervals at each requested level, by constant, and the rank of every true value among its samples. Each
calibration in its results SHALL hold its fitted system unprepared, so the calibrations run on any executor.

#### Scenario: Calibrated posterior
- **WHEN** a user calls `posterior_coverage` on the logistic growth system with MCMC, 40 truths, and the levels 0.5 and
  0.9
- **THEN** the empirical coverage at each level lies within 0.2 of the level for every constant

#### Scenario: Calibrations on processes
- **WHEN** a user calls `posterior_coverage` with `executor='process'`
- **THEN** it returns the truths and ranks of the serial run, and every calibration holds its fitted system unprepared

### Requirement: Identifiability is an experiment function
The experiments layer SHALL hold `identifiability(system, data, bounds, *, method, ...)`, with `method` one of
`'profile'` and `'refits'`, which returns a frozen `IdentifiabilityResult` with the best-fit estimates and a verdict
per constant, and SHALL raise `ValidationError` naming both methods for any other value.

#### Scenario: Unknown method
- **WHEN** a user calls `identifiability` with `method='fisher'`
- **THEN** it raises `ValidationError`, whose message names `'profile'` and `'refits'`

### Requirement: Profile likelihood gives intervals and verdicts
With `method='profile'`, `identifiability` SHALL profile the negative Gaussian log-likelihood over each constant
within its bounds, re-optimising the others, and SHALL return each profile, the likelihood-ratio interval at `level`,
and the verdict `'identifiable'` when both ends of the interval lie inside the bounds, else `'not identifiable'`.

#### Scenario: Logistic growth through saturation
- **WHEN** a user profiles `r` and `K` of the logistic growth system on 30 points that reach saturation with 2% noise
- **THEN** both verdicts are `'identifiable'`, and each 95% interval holds the true value

#### Scenario: Data before saturation
- **WHEN** a user profiles `r` and `K` on points that end while the population is below a tenth of `K`
- **THEN** the verdict of `K` is `'not identifiable'`, and its interval reaches the upper bound

### Requirement: Refits under noise give relative errors
With `method='refits'`, `identifiability` SHALL simulate the best fit at the data times, add Gaussian noise of each
relative level in `noise` to `n` copies, refit every copy, and return the average relative error of every constant
per level, with the verdict `'strong'` at most the level, `'weak'` at most ten times it, and `'none'` above.

#### Scenario: Saturating logistic data
- **WHEN** a user runs refits of the logistic growth system with 100 copies at the noise level 0.01 on data that reach
  saturation
- **THEN** the verdicts of `r` and `K` are `'strong'` or `'weak'`

#### Scenario: Reproducible refits
- **WHEN** a user runs the same refits twice with seed 3
- **THEN** both results hold the same relative errors

### Requirement: Virtual populations keep plausible constants
The experiments layer SHALL hold `virtual_population(system, bounds, outputs, constraints, *, n, ...)`, which draws `n`
constant rows from the priors, runs each, computes the named outputs of each trajectory, and returns a frozen
`VirtualPopulationResult` with the plausible rows, whose outputs lie inside the constraints, and the acceptance rate.

#### Scenario: Plausible patients
- **WHEN** a user samples 500 patients of the immuno-oncology QSP system with the constraint that the baseline tumour
  diameter lies between 1 and 10 centimetres
- **THEN** every plausible row has a baseline diameter in that range, and the acceptance rate equals their share of 500

#### Scenario: No plausible patient
- **WHEN** no row satisfies the constraints
- **THEN** `virtual_population` raises `ExperimentError`, whose message names the constraint that rejected most rows

### Requirement: Individuals are calibrated one by one
The experiments layer SHALL hold `calibrate_individuals(system, data, bounds, *, known=None, ...)`, which calls
`calibrate` on the data of every individual, with that individual's known model constants set first, and returns a
frozen `IndividualCalibrationResult` with the calibration of every individual and a table of their estimates.

#### Scenario: Digital twins of virtual patients
- **WHEN** a user calibrates the tumour growth rate and the T cell killing rate of five virtual patients of the QSP
  system, each with its own dose, from their simulated tumour diameters with 2% noise
- **THEN** every estimate lies within 10% of that patient's true value, and the table holds one row per patient

#### Scenario: Known parameter that is also fitted
- **WHEN** a user names a constant both in `known` for an individual and in `bounds`
- **THEN** `calibrate_individuals` raises `ValidationError`, whose message names the constant and the individual

### Requirement: Experiments prepare and simulate systems
Every experiment function SHALL take a system that it clones, sets params on, prepares with the history, and
simulates with the query, in the way `cross_val_score` fits and predicts. An experiment that varies only start values,
drive data, or random states SHALL compile once.

#### Scenario: An ensemble prepares once
- **WHEN** a user calls `ensemble(system, n_runs=100, random_state=0)`
- **THEN** the system is compiled once and simulated 100 times with independent streams

#### Scenario: A sweep prepares per point
- **WHEN** a user calls `sweep(system, {'gravity__g': [1.62, 3.71, 9.81]}, horizon=1.4)`
- **THEN** each point clones the system, sets the nested param, prepares, and simulates, and the user's system is
  unchanged

#### Scenario: A sweep of start values compiles once
- **WHEN** a user sweeps the dotted state `ball.x` over 10 values
- **THEN** every point prepares the system with its start value as data, and the problem is compiled once

### Requirement: Ensembles vary the seed of each replicate's system
An ensemble of a system that has a `random_state` param SHALL give every replicate a system seed spawned from the
experiment's seed, so replicates start from different initial states and stay reproducible.

#### Scenario: Replicates start apart
- **WHEN** an ensemble of 40 Curie Weiss runs at low temperature runs with seed 3
- **THEN** the initial spins differ between replicates and both signs of the magnetisation appear

#### Scenario: Ensembles stay reproducible
- **WHEN** the same ensemble runs twice with seed 3
- **THEN** both return identical results

### Requirement: Repeated candidates reuse their run
A calibration objective SHALL reuse the values of a run when a candidate is scored again with the same constant
values and seed, without compiling or simulating it again, and the reused values SHALL equal a new run.

#### Scenario: Repeated candidate
- **WHEN** a profile scores the same constant vector twice with the same seed
- **THEN** the second score reuses the first run, without compiling or simulating, and equals it
