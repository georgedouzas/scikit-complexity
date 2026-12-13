# Spec Delta

## MODIFIED Requirements

### Requirement: Basin stability is an experiment
The experiments layer SHALL estimate the basin stability of the attractors of a system by running it from initial
states sampled within bounds and classifying each final state, as the experiment function `basin_stability` whose
result holds the fraction of runs per attractor. With `vectorized=True` it SHALL run the states as batches of runs of
one prepared system of any kind, with the rows, labels, and fractions of `vectorized=False`.

#### Scenario: Bistable system
- **WHEN** a user runs a basin stability experiment of a symmetric double-well system over symmetric bounds of the
  initial position
- **THEN** each of the two attractors gets a fraction within 0.05 of one half

#### Scenario: System of many members
- **WHEN** a user runs basin stability of a Kuramoto system of 100 oscillators over 1000 initial states with
  `vectorized=True`
- **THEN** it returns the same fractions as with `vectorized=False`

#### Scenario: The snippet of issue 135
- **WHEN** a user runs `basin_stability(TippingCascadeNetworkSystem(graph=nx.path_graph(2)), {'elements.x': (-2,
  2)}, lambda trajectory: 0, n=4, until=1, vectorized=True)`
- **THEN** it returns the fractions `{0: 1.0}` and raises no replication error

#### Scenario: Two coupled tipping elements
- **WHEN** a user estimates with seed 0 the basins of the four joint states of two coupled tipping elements over 400
  initial states, with `{'elements.x[0]': (-2, 2), 'elements.x[1]': (-2, 2)}` and `vectorized=True`
- **THEN** the rows, the labels, and the fractions equal those of `vectorized=False`

#### Scenario: Oscillator network
- **WHEN** a user estimates the basins of the synchronised and the incoherent states of `KuramotoSystem` on a
  Watts-Strogatz network of 20 oscillators over 100 initial phases with `vectorized=True`
- **THEN** the fractions equal those of `vectorized=False` with the same seed

#### Scenario: Field on a lattice
- **WHEN** a user estimates the basins of the sign of the mean of `AllenCahnSystem` on an 8 by 8 lattice over 50
  initial fields within `(-0.1, 0.1)` per site with `vectorized=True`
- **THEN** the fractions equal those of `vectorized=False` with the same seed

#### Scenario: Network on a SciPy integrator
- **WHEN** a user runs vectorised basin stability of `TippingCascadeNetworkSystem` with a SciPy solver
- **THEN** it warns once with `BackendWarning` naming the solver and the solvers that batch, and returns the fractions
  of the runs one by one

## ADDED Requirements

### Requirement: Experiments of runs run in batches
`ensemble`, `sweep`, `compare_scenarios`, `basin_stability`, and `orbit_diagram` SHALL take `vectorized`, which SHALL
default to `True`, and `batch_size`, and with `vectorized=True` SHALL run the runs that share a compiled structure as
batches, one batch per task of the executor.

#### Scenario: Batched by default
- **WHEN** a user runs an ensemble of 100 stochastic SIR runs with seed 7 without passing `vectorized`
- **THEN** the runs execute in batches, and the result equals the result with `vectorized=False`

#### Scenario: Vectorised sweep
- **WHEN** a user sweeps the growth rate of the logistic map over 200 values with `vectorized=True`
- **THEN** the result equals the result with `vectorized=False`

#### Scenario: Reaction networks batch
- **WHEN** an ensemble of 50 runs of a stochastic SIR reaction network executes with `vectorized=True`
- **THEN** it returns 50 runs and raises no role error

#### Scenario: Scenarios with schedules batch
- **WHEN** two scenarios, one of which halves a parameter at time 50, run 20 replicates each with `vectorized=True`
- **THEN** the result equals the result with `vectorized=False`

### Requirement: Batched experiments are benchmarked against runs one by one
The benchmarks SHALL time every experiment of runs with `vectorized=True` against `vectorized=False` on the same
machine, on the NumPy and Numba backends and the JAX backend, at small and large run counts, and batched runs SHALL take
at most the time of runs one by one in every case.

#### Scenario: Small ensemble does not lose
- **WHEN** an ensemble of 10 runs of the logistic map runs with `vectorized=True` and with `vectorized=False` on the
  Numba backend, in a test marked `benchmark`
- **THEN** the batched run takes at most the time of the runs one by one

#### Scenario: Ensemble of a stochastic reaction network
- **WHEN** 100000 replicates of a stochastic SIR reaction network of 1000 people run with `GillespieSolver` by
  `ensemble`, with `vectorized=True` on the Numba backend and with `executor='process'`, in a test marked `benchmark`
- **THEN** the batched run takes at most the time of the process run

#### Scenario: Orbit diagram on a GPU
- **WHEN** an orbit diagram of the logistic map over 1000000 values of `r` runs with `vectorized=True` on
  `JaxBackend(device='gpu')`, in a test marked `benchmark` and `gpu`
- **THEN** it takes at most a fifth of the time of the same diagram on the Numba backend with `vectorized=True`
