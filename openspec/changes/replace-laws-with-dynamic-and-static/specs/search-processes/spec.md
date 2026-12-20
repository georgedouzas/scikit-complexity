## MODIFIED Requirements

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
