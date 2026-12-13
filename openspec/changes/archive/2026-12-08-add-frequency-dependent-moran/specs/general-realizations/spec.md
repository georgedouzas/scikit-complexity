## ADDED Requirements

### Requirement: Moran replacement re-evaluates the population
`EvolutionInteraction` SHALL take the option `evaluation`, `'offspring'` or `'population'`. With `'offspring'`, the
default, the Moran replacement SHALL evaluate only the offspring of every event, as before. With `'population'` it SHALL
call `evaluate` on the strategies of the whole population after every birth and death and write the fitness of every
member, so a fitness that depends on the composition of the population is current at every selection.

#### Scenario: Frequency-dependent fitness
- **WHEN** a Moran `EvolutionInteraction` with `evaluation='population'` and an `evaluate` that returns the share of
  members with the same strategy runs one generation
- **THEN** at every selection each member holds the share of its strategy in the current population

#### Scenario: Offspring evaluation unchanged
- **WHEN** a Moran `EvolutionInteraction` runs with the default `evaluation` and a seed
- **THEN** its strategies and fitness equal those recorded before the change with the same seed

#### Scenario: Unknown evaluation
- **WHEN** `evaluation` is a string other than `'offspring'` or `'population'`
- **THEN** `prepare` raises a validation error that names the interaction and `evaluation`
