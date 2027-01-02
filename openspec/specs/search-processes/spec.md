# search-processes Specification

## Purpose
Lets a user build optimisers as processes: a population of candidate solutions moving on an objective landscape, one
generation per time step.

## Requirements

### Requirement: Optimisation moves a population of candidates
`OptimizationInteraction` SHALL bind a group of candidates holding a vector state in a box, an objective of the array of
candidates, and an algorithm by name, such as `'differential-evolution'` or `'particle-swarm'`, with its settings
in `algorithm_params`. It SHALL advance the population by one generation per step of discrete time, write the
candidates into the members, and report the `best` and `mean` objective values every step. Runs with the same seed
SHALL be identical.

#### Scenario: Differential evolution on Rastrigin
- **WHEN** `OptimizationInteraction` with `algorithm='differential-evolution'` moves 40 candidates on the two-dimensional
  Rastrigin function in `[-5.12, 5.12]` with `random_state=1`
- **THEN** the reported best value is below 1e-3 by step 50 and never increases from one step to the next

#### Scenario: Algorithm that is not a spec
- **WHEN** an `OptimizationInteraction` takes the string `'ga'` as its algorithm
- **THEN** checking it raises a `ValidationError` that lists the algorithm names

### Requirement: Annealing follows a cooling temperature
The `objective` of a `StaticLaw` SHALL divide its energy by a temperature that is a function of time, as
`AnnealingInteraction` of the gallery script
`docs/examples/computer_science/evolutionary_computation/plot_evolutionary_optimisers.py` does, so a Metropolis
acceptance of `MetropolisSolver` with the `'gaussian'` move anneals a group of candidates whose energy reads no
neighbours.

#### Scenario: Cooling
- **WHEN** simulated annealing runs with a temperature falling geometrically to 1e-3 of the initial temperature
- **THEN** the share of proposals accepted falls with the temperature, from above 0.8 at the start to below 0.2 in the
  last tenth of the run, and the energy of a quadratic objective ends within 0.01 of its minimum
