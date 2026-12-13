# experiments Specification

## Purpose

Lets a user study a system through many runs: replicates, parameter designs, scenarios, sensitivity analysis, and
calibration, with reproducible results.

## Requirements

### Requirement: Ensembles run replicates with independent streams
An experiment SHALL run replicates of a system, each with its own random stream derived from the experiment's seed, and
the results SHALL not depend on the number of worker processes.

#### Scenario: Reproducible ensemble
- **WHEN** an ensemble of 20 stochastic SIR runs with seed 7 executes serially and again on four processes
- **THEN** both executions return identical results

#### Scenario: Independent replicates
- **WHEN** an ensemble of 20 stochastic runs executes
- **THEN** no two replicates have identical trajectories

### Requirement: Designs sweep parameters and initial states
A design SHALL be the `design=` argument of `sweep`, one of `'grid'`, `'random'`, `'latin_hypercube'`, and `'sobol'`,
which gives the rows of model parameters and dotted initial states or component parameters that the system runs over.

#### Scenario: Orbit diagram sweep
- **WHEN** a user sweeps the growth rate of the logistic map over 200 values and keeps its last 100 values per run
- **THEN** the result holds 200 rows with the swept rate and the kept values

#### Scenario: Design without an experiment
- **WHEN** a user calls `sweep(system, {'r': (0.5, 1.5), 'K': (100, 1000)}, design='sobol', n=64)`
- **THEN** the result holds 64 runs, each with a value of `r` and of `K` inside its bounds

### Requirement: Scenarios compare policies
An experiment SHALL run named scenarios that override parameters before a run, set start values as data of `prepare`,
and change parameters during it through drive data given to `simulate`.

#### Scenario: Policy at a time
- **WHEN** a scenario holds drive data that halves the harvesting effort at time 50 and the baseline keeps it
- **THEN** both scenarios run with the same seeds, and their results differ only after time 50

### Requirement: Results are tidy and summarised
Experiment results SHALL hold one row per run with its design values, scenario, replicate, and seed, SHALL summarise
outputs across replicates after discarding a declared warm-up, and SHALL return the ensemble of a named series as one
array with one row per run aligned on common times.

#### Scenario: Summary across replicates
- **WHEN** a user summarises an ensemble of 50 runs per design point
- **THEN** the summary gives the mean, standard deviation, and quantiles of every output per design point and scenario

#### Scenario: Ensemble of a series
- **WHEN** a user reads the ensemble of `x` from an experiment of 200 replicates of an Ornstein-Uhlenbeck process
- **THEN** the result has one row per replicate and one column per common time, and the rows carry their seeds

### Requirement: Sensitivity analysis ranks parameters
The experiments layer SHALL hold `sensitivity`, a function that, called on a system with bounds,
computes one-at-a-time effects, Morris elementary effects, or Sobol indices of an output with respect to those
bounds, and returns them as fields of its result.

#### Scenario: Sobol indices of a known function
- **WHEN** a user calls `sensitivity` on the Ishigami function wrapped as a system with `method='sobol'`
- **THEN** the first-order indices in `first_order` of its result match the known values within 0.05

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

### Requirement: Dead worker processes raise a named error
An experiment run on processes SHALL raise a named error when its worker processes die, and the message SHALL name the
main guard that a script needs and the executors that avoid processes.

#### Scenario: Script without a main guard
- **WHEN** a script without `if __name__ == '__main__':` builds an orbit diagram with `executor='process'`
- **THEN** it raises `ExperimentError`, whose message names the main guard and `executor='thread'`

### Requirement: Basin stability is an experiment
The experiments layer SHALL estimate the basin stability of the attractors of a system by running it from initial
states sampled within bounds and classifying each final state, as the experiment function `basin_stability` whose
result holds the fraction of runs per attractor.

#### Scenario: Bistable system
- **WHEN** a user runs a basin stability experiment of a symmetric double-well system over symmetric bounds of the
  initial position
- **THEN** each of the two attractors gets a fraction within 0.05 of one half

### Requirement: Experiments are functions
Parameter sweeps, ensembles, scenarios, sensitivity, basin stability, calibration, and posterior coverage SHALL be
public functions of a system or of a factory of systems, in the role of `validation_curve`, `cross_validate` with
repeats, and the search functions of scikit-learn, and SHALL return tidy results. Every experiment SHALL check the tags
it needs, such as `stochastic` for an ensemble over seeds or `differentiable` for gradient calibration.

#### Scenario: A sweep
- **WHEN** a user calls a sweep of a system over one parameter with a bound analysis
- **THEN** it returns a table with one row per value and the analysis's result per row

#### Scenario: Calibration fits a system
- **WHEN** a user calls `calibrate` on a system and observed data
- **THEN** it returns a `CalibrationResult` whose `system` holds the system with the fitted parameters

#### Scenario: Variational calibration needs a differentiable system
- **WHEN** a user calls `calibrate` with `method='variational'` on a system whose tags do not hold `differentiable`
- **THEN** it raises `ValidationError`, whose message names the tag `differentiable` and the methods that do not need it

### Requirement: Calibration methods are named
`calibrate` SHALL take `method`, one of `'local'`, `'global'`, `'abc_smc'`, `'mcmc'`, and `'variational'`, and SHALL
raise `ValidationError` naming the allowed methods for any other value, and naming the allowed losses when the loss
does not fit the method.

#### Scenario: Unknown method
- **WHEN** a user calls `calibrate` with `method='nested'`
- **THEN** it raises `ValidationError`, whose message lists the five methods

#### Scenario: Loss that does not fit the method
- **WHEN** a user calls `calibrate` with `method='abc_smc'` and `loss='events'`
- **THEN** it raises `ValidationError`, whose message names the losses that ABC-SMC accepts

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

### Requirement: Global point fits search the bounds
`calibrate` with `method='global'` SHALL search the bounds with a seeded tree-structured Parzen estimator for `budget`
evaluations of the loss, and SHALL return the best evaluated parameters as the estimates.

#### Scenario: Rough loss of a stochastic model
- **WHEN** a user calibrates the two belief parameters of the Brock-Hommes system to its own simulated prices with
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
- **THEN** the central 90% interval of the weighted samples of each parameter holds its true value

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
- **THEN** the diagnostics hold a split R-hat below 1.05 and an effective sample size above 200 for every parameter

### Requirement: Variational calibration runs through differentiable runs
`calibrate` with `method='variational'` SHALL fit a variational posterior by stochastic gradients of the expected loss
plus the divergence from the prior, differentiating the simulated series through the run. With `loss='likelihood'` the
loss SHALL be the negative Gaussian log-likelihood, and with `loss='squares'` the sum of squares.

#### Scenario: Differentiable epidemic agents
- **WHEN** a user calibrates the three location betas of the differentiable COVID agent system to the log daily
  infections of a run at `(0.9, 0.6, 0.3)` with `method='variational'`
- **THEN** the posterior median of every beta lies within 0.15 of its true value

### Requirement: The event likelihood scores the model's own draws
`calibrate` with `loss='events'` SHALL take as data a trajectory recorded with its draws, and SHALL score candidate
parameters by the log-probability of those draws when the run is replayed under the candidate parameters.

#### Scenario: Bounded confidence from interactions
- **WHEN** a user calibrates `confidence` of the stochastic Deffuant system with steepness 50 by `loss='events'` on a
  recorded run of 100 agents over 50 steps at `confidence = 0.25`
- **THEN** the estimate lies within 0.02 of 0.25

#### Scenario: Gillespie firings
- **WHEN** a user calibrates `beta` and `gamma` of the stochastic SIR system by `loss='events'` on one recorded
  Gillespie run of 1000 people
- **THEN** both estimates lie within 10% of the true values

### Requirement: Posterior results hold samples and diagnostics
A `CalibrationResult` of a posterior method SHALL hold the samples by parameter as `samples`, their normalised weights
as `weights`, the diagnostics of the method as `diagnostics`, and the posterior median as `estimates`. A point fit SHALL
hold `None` in `samples`, `weights`, and `predictive`.

#### Scenario: Fields of a point fit
- **WHEN** a user calibrates with `method='local'`
- **THEN** `samples`, `weights`, and `predictive` are `None`, and `covariance` holds the Jacobian covariance

#### Scenario: Diagnostics of ABC-SMC
- **WHEN** a user calibrates with `method='abc_smc'`
- **THEN** `diagnostics` holds the tolerance and the acceptance rate of every generation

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

### Requirement: Identifiability is an experiment function
The experiments layer SHALL hold `identifiability(system, data, bounds, *, method, ...)`, with `method` one of
`'profile'` and `'refits'`, which returns a frozen `IdentifiabilityResult` with the best-fit estimates and a verdict
per parameter, and SHALL raise `ValidationError` naming both methods for any other value.

#### Scenario: Unknown method
- **WHEN** a user calls `identifiability` with `method='fisher'`
- **THEN** it raises `ValidationError`, whose message names `'profile'` and `'refits'`

### Requirement: Profile likelihood gives intervals and verdicts
With `method='profile'`, `identifiability` SHALL profile the negative Gaussian log-likelihood over each parameter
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
relative level in `noise` to `n` copies, refit every copy, and return the average relative error of every parameter
per level, with the verdict `'strong'` at most the level, `'weak'` at most ten times it, and `'none'` above.

#### Scenario: Saturating logistic data
- **WHEN** a user runs refits of the logistic growth system with 100 copies at the noise level 0.01 on data that reach
  saturation
- **THEN** the verdicts of `r` and `K` are `'strong'` or `'weak'`

#### Scenario: Reproducible refits
- **WHEN** a user runs the same refits twice with seed 3
- **THEN** both results hold the same relative errors

### Requirement: Virtual populations keep plausible parameters
The experiments layer SHALL hold `virtual_population(system, bounds, outputs, constraints, *, n, ...)`, which draws `n`
parameter rows from the priors, runs each, computes the named outputs of each trajectory, and returns a frozen
`VirtualPopulationResult` with the plausible rows, whose outputs lie inside the constraints, and the acceptance rate.

#### Scenario: Plausible patients
- **WHEN** a user samples 500 patients of the immuno-oncology QSP system with the constraint that the baseline tumour
  diameter lies between 1 and 10 centimetres
- **THEN** every plausible row has a baseline diameter in that range, and the acceptance rate equals their share of 500

#### Scenario: No plausible patient
- **WHEN** no row satisfies the constraints
- **THEN** `virtual_population` raises `ExperimentError`, whose message names the constraint that rejected most rows

### Requirement: Virtual populations match observed values by inclusion
Given `target`, observed values of one output, `virtual_population` SHALL select among the plausible rows with the
probability of inclusion proportional to the density of the observed values over the density of the plausible
population at each row's output, and SHALL hold the selected rows and their probabilities in the result.

#### Scenario: Match an observed distribution
- **WHEN** a user samples 2000 patients of the QSP system with a target of 100 observed log ratios of CD8 to
  regulatory T cells drawn from a normal distribution
- **THEN** the two-sample Kolmogorov-Smirnov statistic between the selected outputs and the target is below 0.15

### Requirement: Individuals are calibrated one by one
The experiments layer SHALL hold `calibrate_individuals(system, data, bounds, *, known=None, ...)`, which calls
`calibrate` on the data of every individual, with that individual's known model parameters set first, and returns a
frozen `IndividualCalibrationResult` with the calibration of every individual and a table of their estimates.

#### Scenario: Digital twins of virtual patients
- **WHEN** a user calibrates the tumour growth rate and the T cell killing rate of five virtual patients of the QSP
  system, each with its own dose, from their simulated tumour diameters with 2% noise
- **THEN** every estimate lies within 10% of that patient's true value, and the table holds one row per patient

#### Scenario: Known parameter that is also fitted
- **WHEN** a user names a parameter both in `known` for an individual and in `bounds`
- **THEN** `calibrate_individuals` raises `ValidationError`, whose message names the parameter and the individual

### Requirement: Basin stability starts count states from integers

Basin stability SHALL draw each start of a state whose domain holds only integers from the integers within the given
bounds, and each start of a real state from the real interval.

#### Scenario: Basin stability of a counting process

- **WHEN** basin stability is run on a system whose state counts events, with bounds from 0 to 5
- **THEN** every start of that state is an integer from 0 to 5 and the runs finish without a domain error

#### Scenario: Real states are unchanged

- **WHEN** basin stability is run on a double well with real states and a fixed seed
- **THEN** the starts and the fractions equal those drawn before this change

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

### Requirement: Ensembles vary the seed of each replicate's system
An ensemble of a system that has a `random_state` parameter SHALL give every replicate a system seed spawned from the
experiment's seed, so replicates start from different initial states and stay reproducible.

#### Scenario: Replicates start apart
- **WHEN** an ensemble of 40 Curie Weiss runs at low temperature runs with seed 3
- **THEN** the initial spins differ between replicates and both signs of the magnetisation appear

#### Scenario: Ensembles stay reproducible
- **WHEN** the same ensemble runs twice with seed 3
- **THEN** both return identical results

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

### Requirement: Basin stability samples every component of a vector state
`basin_stability` SHALL draw every component of a state that is not a scalar, a vector or the states of the members
of a group, on its own from the range of its path, and SHALL record one entry per component in every row, labelled
`path[i]`. The serial and the vectorised runs SHALL start from the same drawn states.

#### Scenario: Two components off the diagonal
- **WHEN** a user runs `basin_stability` with seed 0 and 200 initial states over `{'bob.x': (-2, 2)}` on a system
  whose element `bob` holds a state `x` of shape `(2,)`
- **THEN** every row holds `bob.x[0]` and `bob.x[1]`, the runs start from those two values, and fewer than 1 percent
  of the rows have `|bob.x[0] - bob.x[1]| < 1e-9`

#### Scenario: Vectorised runs match the serial runs
- **WHEN** the same call runs with `vectorized=True` and with `vectorized=False` and the same seed
- **THEN** both results hold the same rows and the same labels

#### Scenario: Nodes of a network element
- **WHEN** a user runs `basin_stability` over `{'elements.x': (-2, 2)}` on `TippingCascadeNetworkSystem` on a path of
  two nodes
- **THEN** the two nodes of every run start from the two values `elements.x[0]` and `elements.x[1]` of its row

### Requirement: Experiments accept indexed paths
Every experiment that takes dotted paths SHALL accept an indexed path `path[i]`, or `path[i, j]` for a state of two
axes, that names one component of a vector state or one member of a group. An indexed path SHALL override the value
or range of its whole path for that component, and a component no path names SHALL keep the initial value of the
system. An index out of range or an index on a scalar SHALL raise `ValidationError` naming the path and its shape.

#### Scenario: Per-component ranges
- **WHEN** a user runs `basin_stability` over `{'bob.x[0]': (-2, 2), 'bob.x[1]': (5, 6)}` on a system whose state
  `bob.x` has shape `(2,)`
- **THEN** every run starts with its first component in `[-2, 2]` and its second in `[5, 6]`

#### Scenario: One component given
- **WHEN** a user runs `basin_stability` over `{'bob.x[1]': (5, 6)}` on a system whose state `bob.x` starts at
  `[1.0, 1.5]`
- **THEN** every run starts with its first component at 1.0 and its second in `[5, 6]`

#### Scenario: Index out of range
- **WHEN** a user runs `basin_stability` over `{'bob.x[2]': (-2, 2)}` on a system whose state `bob.x` has shape
  `(2,)`
- **THEN** it raises `ValidationError`, whose message names `bob.x[2]` and the shape `(2,)`

### Requirement: Classifiers of process runs are checked before the runs
With `executor='process'`, `basin_stability` SHALL check that its classifier can be pickled before it starts any run,
and SHALL raise `ExperimentError` otherwise, whose message names the classifier and tells the user to define it at
module level or to use `executor='thread'`. A classifier defined at module level SHALL run on processes.

#### Scenario: Module-level classifier on processes
- **WHEN** a script with a main guard runs `basin_stability(MagneticPendulumSystem, {'x': (-2, 2), 'y': (-2, 2)},
  cls, n=4, until=1, executor='process')` with a classifier `cls` defined at module level
- **THEN** it returns fractions that sum to 1 and raises no `AttributeError` about a local object

#### Scenario: Lambda classifier on processes
- **WHEN** a script runs the same call with a lambda classifier
- **THEN** it raises `ExperimentError` before any run, whose message names the classifier, module level, and
  `executor='thread'`

### Requirement: Basin labels keep their type
`basin_stability` SHALL keep every label as its classifier returned it, so a classifier MAY return any hashable value,
such as a string, a number, or a tuple, and the fractions and errors SHALL be keyed by those values.

#### Scenario: Tuple labels
- **WHEN** a user runs `basin_stability` of `LogisticGrowthSystem` with a classifier that returns `('a', 1)`
- **THEN** the labels are tuples and the fractions are `{('a', 1): 1.0}`

### Requirement: Repeated candidates reuse their run
A calibration objective SHALL reuse the values of a run when a candidate is scored again with the same parameter
values and seed, without compiling or simulating it again, and the reused values SHALL equal a new run.

#### Scenario: Repeated candidate
- **WHEN** a profile scores the same parameter vector twice with the same seed
- **THEN** the second score reuses the first run, without compiling or simulating, and equals it
