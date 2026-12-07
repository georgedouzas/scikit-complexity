## ADDED Requirements

### Requirement: Sample-space-reducing processes choose their restart
`SampleSpaceReducingSystem` SHALL take a `restart`, `'top'` by default, where a ball at state 1 restarts at the top
state, or `'random'`, where it restarts at a state drawn uniformly from all states, as Thurner et al. (2018) pose it.
Its documentation SHALL state that with `'top'` the top state is visited as often as state 1.

#### Scenario: Restart at the top
- **WHEN** 200 balls run for 2000 steps on 10 states with `lam = 1` and the default restart
- **THEN** the visits of every state `i` below the top times `i`, over the visits of state 1, lie within 0.1 of 1, and
  the top state is visited as often as state 1 within 5 percent

#### Scenario: Restart at random
- **WHEN** the same balls run with `restart='random'`
- **THEN** the visits of every state `i`, the top included, times `i`, over the visits of state 1, lie within 0.1 of 1

### Requirement: Ageing random walks state their rule
`AgeingRandomWalkSystem` SHALL document its rule, an up step with probability `p / (1 + k)^nu` after `k` up steps, as
distinct from the ageing walk of Thurner et al. (2018, Sec. 6.4.3.1). The library SHALL provide
`PersistentAgeingWalkSystem` in `mathematics/stochastic_processes`, Thurner's walk: after `t` steps a walker draws a
direction and keeps it for `ceil(t^beta)` steps, counting its decisions.

#### Scenario: Up steps of the decaying rule
- **WHEN** 2000 walkers of `AgeingRandomWalkSystem` with `p = 0.5` and `nu = 1` run for 1000 steps
- **THEN** their mean number of up steps lies within 5 percent of `sqrt(1000)`, the growth `n^(1 / (1 + nu))`

#### Scenario: Decisions of Thurner's walk
- **WHEN** walkers of `PersistentAgeingWalkSystem` with `beta = 0.5` run for 10,000 steps
- **THEN** every walker has made the same number of decisions, within 2 of `t^(1 - beta) / (1 - beta) = 200`

#### Scenario: Recorded in the inventory
- **WHEN** the inventory check runs
- **THEN** `persistent_ageing_walk` is registered under `mathematics.stochastic_processes` with the source
  `Th 6.4.3.1`, an implemented entry, and a gallery example, and `ageing_random_walk` no longer cites that section
