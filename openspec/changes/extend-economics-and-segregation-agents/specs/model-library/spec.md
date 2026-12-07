## ADDED Requirements

### Requirement: Boltzmann wealth exchange has a pair schedule
`BoltzmannWealthSystem` SHALL take the schedule `'random-sequential'`, the default sweep, in which every agent with
wealth gives one unit to a random agent in random order, or `'random-site'`, the pair exchange, in which a step is
`n_agents` exchanges, each between a random ordered pair of distinct agents where the first gives one unit to the
second when it has any. Both SHALL conserve the
total wealth, and an unknown schedule SHALL raise a `ValidationError`.

#### Scenario: Geometric stationary law
- **WHEN** 500 agents with one unit each exchange under `schedule='random-site'` until 2000
- **THEN** the share of agents with no wealth, averaged over frames 1000 to 2000, lies within 0.02 of 0.5, and the
  share with one unit within 0.02 of 0.25

#### Scenario: Sweeps unchanged
- **WHEN** the same agents exchange under the default schedule with the seed of a run made before this change
- **THEN** the trajectory equals that run, whose broke share is about 0.46

#### Scenario: Unknown schedule
- **WHEN** `BoltzmannWealthSystem(schedule='pair')` is prepared
- **THEN** a `ValidationError` names the schedules `'random-sequential'` and `'random-site'`

### Requirement: Schelling segregation records its segregation index
`SchellingSystem` under the rules `'threshold'` and `'big-sort'` SHALL record at every frame `like_share`, the mean
over residents with a neighbour of the share of their Moore neighbours within the grid that share their kind, and
`largest_cluster`, the share of the residents in the largest cluster of one kind connected through Moore neighbours.

#### Scenario: Random start
- **WHEN** a Schelling system of 40 by 40 cells with the minority share 0.3 is prepared and run until 0
- **THEN** `like_share` at frame 0 lies within 0.03 of `0.3^2 + 0.7^2 = 0.58`

#### Scenario: Segregation grows
- **WHEN** the same system with the threshold 0.5 runs until 100
- **THEN** `like_share` at the last frame exceeds 0.75, and `largest_cluster` is larger than at frame 0

#### Scenario: Same value as the analysis
- **WHEN** a user computes the like share of a frame with `neighbors(kind='like-share')` on the grid of kinds with
  fixed edges and diagonal neighbours
- **THEN** it equals the recorded `like_share` of that frame within 1e-12

### Requirement: Sugarscape foragers can age, die, and be replaced
`SugarscapeSystem` SHALL take `lifespan`, `None` for immortal foragers or the bounds of a uniform integer lifespan,
and `replace`. Every step every forager SHALL age by one and die when its age exceeds its lifespan or its sugar falls
below zero. With `replace` a dead forager SHALL be replaced by a new random forager, of age 0, on a random empty cell.

#### Scenario: Defaults unchanged
- **WHEN** the system runs with its defaults and the seed of a run made before this change
- **THEN** the trajectory of the foragers' sugar and positions equals that run

#### Scenario: Constant population with replacement
- **WHEN** 250 foragers run with `lifespan=(60, 100)` and `replace=True` until 500
- **THEN** the population stays 250 at every frame, no forager is older than 100, and the Gini coefficient of the
  sugar averaged over frames 400 to 500 differs from its average over frames 300 to 400 by less than 0.03

#### Scenario: Extinction without replacement
- **WHEN** foragers run with `lifespan=(60, 100)` and `replace=False` until 102
- **THEN** no forager is alive at the last frame

#### Scenario: Replaced foragers draw new traits
- **WHEN** a forager is replaced
- **THEN** its vision, metabolism, sugar, and lifespan are drawn anew from the ranges of the system
