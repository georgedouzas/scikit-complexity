## ADDED Requirements

### Requirement: Diversity search is an experiment
The experiments layer SHALL hold `diversity_search(system, parameters, *, descriptors, objective, method, method_params,
horizon, ...)`, which clones the system, sets the parameters of each row inside the bounds, prepares, and simulates, as
`sweep` does. It SHALL return a frozen `DiversitySearchResult` with the archive, the coverage, the quality-diversity
score, the nearest-neighbour diversity, and the history over iterations. An unknown method or setting SHALL raise
`ValidationError`.

#### Scenario: Unknown method
- **WHEN** a user calls `diversity_search` with `method='random-walk'`
- **THEN** it raises `ValidationError`, whose message names `diversity_search`, `'map-elites'`, `'cma-me'`, `'novelty'`,
  and `'goal-exploration'`

#### Scenario: Same seed
- **WHEN** a user runs one search twice with the same random state
- **THEN** both results hold the same archive of parameters, descriptors, and objectives

### Requirement: Quality diversity by pyribs
The methods `'map-elites'` and `'cma-me'` SHALL fill a grid archive of the descriptor space through pyribs, keeping in
every cell the parameters of the best objective, and `'novelty'` SHALL keep the runs whose descriptors lie far from
their nearest neighbours in a proximity archive.

#### Scenario: Map of a known function
- **WHEN** a user searches a system whose two descriptors equal its two parameters in `[0, 1]`, with the setting
  `cells=10` and 2000 runs of `'map-elites'`
- **THEN** the coverage exceeds 0.95

#### Scenario: Novelty without an objective
- **WHEN** a user runs `'novelty'` with no objective on the same system
- **THEN** the archive holds runs in every quarter of the descriptor square

### Requirement: Goal exploration samples goals in the descriptor space
The method `'goal-exploration'` SHALL draw a goal in the descriptor bounds, take the archived run whose descriptors lie
nearest to it, perturb its parameters, run them, and archive the result, after a first batch of random rows.

#### Scenario: Goals reached on a known map
- **WHEN** a user explores a system whose descriptors are a smooth invertible map of its parameters
- **THEN** after 500 runs the mean distance from 100 fresh goals to their nearest archived descriptors is below a tenth
  of the width of the bounds

### Requirement: Diversity search reaches learned weights
`diversity_search` SHALL take as a parameter the weight vector of a learned function or of a policy of
`add-learning-foundation`, with one pair of bounds for every entry, so policies and learned laws are searched by
quality diversity as by neuroevolution.

#### Scenario: Diverse cart-pole policies
- **WHEN** a user searches the weights of a linear policy of `CartPoleSystem` by `'cma-me'` with the mean cart position
  and the mean pole angle as descriptors and the return as objective, for 2000 runs
- **THEN** the archive holds policies in at least half of a 10 by 10 grid, and its best objective is above the return
  of the policy with zero weights
