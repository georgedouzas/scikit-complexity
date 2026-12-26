# Spec Delta

## ADDED Requirements

### Requirement: Sparse identification in weak form
`identify(data, method='sindy')` SHALL take the setting `weak` in `method_params`, false by default. With `weak=True`
it SHALL fit the laws to integrals of the series and the library against compactly supported test functions over
`subdomains` of every run, so no derivative of the series is estimated, and SHALL return the same kind of system as
without the weak form.

#### Scenario: Noisy Lorenz
- **WHEN** `identify` with the method `'sindy'` and the settings `weak=True` and `degree=2` runs on a Lorenz trajectory
  with Gaussian noise of 5% of the standard deviation of every variable
- **THEN** it keeps exactly the seven terms of the Lorenz system, with coefficients within 5% of their true values

#### Scenario: Same system without noise
- **WHEN** it runs with and without the weak form on a noise-free Lorenz trajectory
- **THEN** both results keep the same terms, and their coefficients agree within 1%

### Requirement: Ensemble sparse identification
`identify(data, method='sindy')` SHALL take the setting `ensemble`, a number of models fitted on resampled samples or
on libraries with terms dropped, seeded by its `random_state`, and SHALL then return `inclusion`, the share of the
models that keep every term, and fit the system with the median coefficients of the models.

#### Scenario: Inclusion of the true terms
- **WHEN** an ensemble of 50 models runs with a fixed `random_state` on a Lorenz trajectory with noise of 5%
- **THEN** every true term has an inclusion of at least 0.9, every other term at most 0.1, and a second run with the
  same `random_state` gives the same result

#### Scenario: Ensemble size not positive
- **WHEN** the setting `ensemble=0` is given
- **THEN** it raises `ValidationError` that names `identify` and the setting and says it is a positive integer or
  `None`

### Requirement: Parametric sparse identification
`identify(data, method='sindy')` SHALL take the setting `parameters`, the names of conditions of the observed runs of
its data, with one value per run along `sample`, and SHALL fit a library of products of the terms of the states and of
the parameters. Every parameter SHALL be a value of the fitted system that `set_params` changes before `prepare` and
that drive data of `simulate` set.

#### Scenario: Lorenz over rho
- **WHEN** it runs on observed Lorenz runs whose conditions set `rho` to 20, 28, and 35, with the setting
  `parameters=('rho',)`
- **THEN** the rate of `y` holds the term `rho x` with a coefficient within 1% of 1, and its system with `rho=24` set
  through `set_params` and prepared again matches a Lorenz run at `rho=24` within 1% for one time unit

#### Scenario: Run without the condition
- **WHEN** one of three runs has no condition `rho`
- **THEN** it raises `ValidationError` that names the parameter and the run

### Requirement: Sparse identification with control inputs
`identify(data, method='sindy')` SHALL take the setting `inputs`, the names of variables that are control inputs, and
SHALL read the drive variables of observed runs as inputs, and SHALL fit the laws of the other variables over a
library of the states and inputs. Its system SHALL hold every input as a value bounded by the range of the observed
input that its rate laws read, as the system of `identify(method='dmd')` does.

#### Scenario: Forced oscillator
- **WHEN** it runs on runs of a damped oscillator forced by a random piecewise-constant input `u`, with the setting
  `inputs=['u']`
- **THEN** the rate of the velocity holds `u` with a coefficient within 1% of the true gain, and no rate is given for
  `u`

#### Scenario: Input driven by data
- **WHEN** the `system` of the result is prepared and simulated with drive data of `u`
- **THEN** the trajectory records the input at every frame, and the states follow the fitted laws

### Requirement: Sparse identification from runs of many parameter values
`identify(data, method='sindy')` SHALL fit the observed runs that `observe` of `add-learning-foundation` builds from the
trajectories of prepared clones of a system, one run per parameter value, with the set values as the conditions of
every run. It SHALL read no result of `sweep` or `ensemble`, which keep no trajectory.

#### Scenario: Swept parameter as a condition
- **WHEN** the trajectories of three clones of a Lorenz system with `rho` set to three values are observed and fitted
  with the setting `parameters=('rho',)`
- **THEN** the fit equals the fit of the same three runs read from a data frame through `as_dataset` within 1e-10

#### Scenario: Scores are not runs
- **WHEN** the dict that `sweep` returns is given as data
- **THEN** it raises `ValidationError` that says `identify` reads runs and names `observe`

### Requirement: Koopman eigenfunctions
`fitted` of the result of `identify(data, method='dmd')` SHALL hold `eigenfunctions`, the Koopman eigenfunctions as
coefficients over the observables of the left eigenvectors of the one-sample map, `eigenfunction_errors`, the relative
error `|phi(g(t + dt)) - mu phi(g(t))|` over `|phi(g(t))|` of each on the held-out pairs, and `valid`.

#### Scenario: Slow manifold
- **WHEN** it runs on runs of `x' = -0.1 x`, `y' = -(y - x^2)` with the observables `x`, `y`, and `x^2`
- **THEN** it gives three eigenfunctions, proportional to `x`, `x^2`, and `y - x^2 / 0.8`, each with an error below 1e-6

#### Scenario: Spurious eigenfunction
- **WHEN** it runs on a Duffing trajectory with polynomial observables of degree 3
- **THEN** every eigenfunction whose error is above the setting `eigenfunction_tolerance` of 0.1 is false in `valid`

### Requirement: Lifted systems record the original variables
With a dictionary, `identify(data, method='dmd')` SHALL fit a linear readout of the variables from the observables,
return it as `readout`, and build its system with one `Observable` per variable through that readout in its
`observables`, so `observables_` holds them and trajectories of the system give the original variables.

#### Scenario: Variables of a lifted run
- **WHEN** the system of a fit with `PolynomialFeatures(2)` on runs of the slow manifold is simulated
- **THEN** its trajectory records `x` and `y` as observables, within 1e-6 of a run of the true system

### Requirement: Time-delay observables
`identify(data, method='dmd')` SHALL take the setting `delays`, a number of past samples stacked with every sample as
observables, and the delayed copies SHALL be states of its system, so a series of fewer variables than modes is
decomposed.

#### Scenario: One sine series
- **WHEN** it runs with the setting `delays=1` on the series `sin(t)` sampled every 0.1
- **THEN** its continuous eigenvalues are `i` and `-i` within 1e-6

#### Scenario: Negative delays
- **WHEN** the setting `delays=-1` is given
- **THEN** it raises `ValidationError` that names `identify` and the setting

### Requirement: Dictionaries chosen by validation error
`identify(data, method='dmd')` SHALL accept a list of candidate dictionaries in the setting `dictionary`, fit every
candidate on the training samples, keep the one of smallest error on the held-out samples as `dictionary`, and return
the error of every candidate as `dictionary_errors`.

#### Scenario: Polynomial chosen
- **WHEN** the candidates `None` and `PolynomialFeatures(2)` are given on runs of the slow manifold
- **THEN** the result keeps `PolynomialFeatures(2)`, and its validation errors hold one value per candidate

#### Scenario: No validation samples
- **WHEN** candidates are given with `validation=0`
- **THEN** it raises `ValidationError` that says the choice needs a positive validation share

### Requirement: Many-body interaction laws by cluster expansion
`identify(data, method='cluster_expansion', method_params={'group': ..., 'cutoff': ..., 'order': ...})` SHALL learn one
acceleration law shared by the members of a particle group from trajectories with positions and velocities. The law
SHALL read the velocity of a member and the relative positions and velocities of its neighbours within `cutoff`, and
SHALL be a sum of one term per body order up to `order`.

#### Scenario: Equivariance
- **WHEN** the learned law is evaluated on an environment, and on the same environment with every position and velocity
  rotated by one rotation
- **THEN** the second acceleration is the first rotated, within 1e-10, in two and in three dimensions

#### Scenario: Permutation invariance
- **WHEN** the neighbours of an environment are listed in another order
- **THEN** the acceleration is the same within 1e-12

#### Scenario: Group without velocities
- **WHEN** the group of the trajectory has positions but no velocities
- **THEN** it raises `ValidationError` that names the group and says the law needs positions and velocities

### Requirement: Body orders are separate
The term of body order `k` SHALL be a sum over the distinct sets of `k - 1` neighbours, so it vanishes on every
environment with fewer than `k - 1` neighbours, and `fitted` of the result SHALL hold the contribution of every body
order to the acceleration of every sample.

#### Scenario: Pairwise collective
- **WHEN** it runs with `order=3` on runs of `bird_swarm`, whose law is pairwise
- **THEN** the relative force error on held-out runs is below 5%, and the 3-body contribution is below 1% of the
  acceleration in norm

#### Scenario: Many-body collective
- **WHEN** it runs with `order=4` on runs of `many_body_alignment_swarm` with its 3-body and 4-body terms on
- **THEN** the contribution of every body order is within 10% of the true term in norm, while a fit with `order=2` has
  a relative force error above 20%

### Requirement: Cluster expansions are fitted by Bayesian ridge
The coefficients SHALL be fitted by ridge regression whose penalty maximises the evidence of the training samples, with
a penalty that grows with the polynomial degree of every basis function, so no samples are held out to choose it.
`fitted` of the result SHALL hold the coefficients, the penalty, and the predictive standard deviation of the
acceleration.

#### Scenario: Same data, same law
- **WHEN** it runs twice on the same runs
- **THEN** the coefficients are equal element by element

#### Scenario: Uncertainty away from the data
- **WHEN** the law is evaluated on an environment with neighbours closer than any training sample
- **THEN** the predictive standard deviation is larger than its median over the training samples

### Requirement: Learned interaction laws are group systems
The `IdentificationResult` of the method `'cluster_expansion'` SHALL hold `system`, a system of one particle group under
continuous time whose velocity follows the learned law through one interaction per body order, each stating a
`DynamicLaw` rate on the second derivative of the position, so `prepare`, `simulate`, `sweep`, and the analyses accept
it like any group system.

#### Scenario: Law and system agree
- **WHEN** the system of the result starts from a frame of a training run
- **THEN** the rate of the velocity of every member equals the acceleration the law predicts within 1e-8

#### Scenario: Free run
- **WHEN** the system learned from `bird_swarm` is prepared with the start data of a held-out initial state and
  simulated with `simulate(horizon=20)`
- **THEN** the group stays cohesive like the true system, with the mean distance to the centre within 10% of the true
  one at the end

### Requirement: Sparse identification recovers learned terms
`identify(data, system=..., method='sindy')` SHALL take a system whose laws call learned functions and the setting
`learned`, evaluate the trained models at the states of the data, fit a sparse library to their outputs, and return
the system with every recovered learned term replaced by the found expression, leaving the system passed in unchanged.

#### Scenario: Interaction terms of Lotka-Volterra
- **WHEN** the hybrid `UniversalLotkaVolterraSystem` is identified on 31 points over 3 time units of a Lotka-Volterra
  run with `alpha=1.3`, `beta=0.9`, `gamma=0.8`, `delta=1.8` from `(0.44249296, 4.6280594)` with 1% noise, as in
  Rackauckas et al. (2001.04385), and passed to `identify` with the method `'sindy'` and `degree` 2
- **THEN** each output keeps only the term `x y`, with coefficients within 5% of -0.9 and 0.8, where the paper reports
  0.9239 and 0.8145, and the returned system matches the true run within 2% over 3 time units

#### Scenario: System without learned functions
- **WHEN** the `system` passed to `identify` holds no call of `learned_function`
- **THEN** it raises `ValidationError` that names `learned_function`

### Requirement: Slow coordinates by TICA and VAMP
`embedding` SHALL take the kinds `'tica'` and `'vamp'`, with `lag` and `dimension` in `kind_params`, which return the
slowest linear coordinates of series at a lag, their implied timescales, and for VAMP the singular values and the VAMP-2
score.

#### Scenario: Two relaxation rates
- **WHEN** a two-dimensional Ornstein-Uhlenbeck process with independent relaxation rates 1 and 10, mixed by a rotation
  of 30 degrees, is sampled every 0.01 for 2000 time units and analysed with `'tica'` at a lag of 10 samples
- **THEN** the implied timescales are within 5% of 1 and 0.1, and the first coordinate is aligned with the slow
  direction with an absolute cosine above 0.99

#### Scenario: VAMP of a reversible process
- **WHEN** the same series is analysed with `'vamp'`
- **THEN** its singular values are within 5% of `exp(-0.1)` and `exp(-1)`
