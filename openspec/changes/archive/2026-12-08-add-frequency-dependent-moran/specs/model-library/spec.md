## ADDED Requirements

### Requirement: Frequency-dependent Moran process
`MoranProcessSystem` SHALL take a 2 by 2 `payoff` matrix, first row and column for the mutants (trait 1), and a
selection intensity `w`. With `i` mutants in `N`, the payoffs SHALL be `pi_A = (a (i - 1) + b (N - i)) / (N - 1)` and
`pi_B = (c i + d (N - i - 1)) / (N - 1)`, the fitness `1 - w + w pi`, and every birth and death SHALL use the fitness of
the current composition. With `payoff=None` it SHALL keep the fitness `(1 + selection)^trait`.

#### Scenario: Prisoner's dilemma fixation
- **WHEN** `MoranProcessSystem(n_individuals=10, mutants=1, payoff=[[3, 0], [5, 1]], w=0.1)` runs until absorption
  for many seeds
- **THEN** the share of runs in which the cooperator fixes is within sampling error of `0.0432`, below the neutral
  `1 / N = 0.1`

#### Scenario: Fitness follows the composition
- **WHEN** a payoff matrix is given and one birth and death changes the count of mutants from `i` to `i + 1`
- **THEN** every individual holds the fitness `1 - w + w pi` of its type at `i + 1`, not at `i`

#### Scenario: Neutral game
- **WHEN** the payoff matrix has four equal entries
- **THEN** a single mutant fixes in a share of runs within sampling error of `1 / N`

#### Scenario: Invalid payoff
- **WHEN** `payoff` is not 2 by 2, `w` is outside `[0, 1]`, or `payoff` is given with a nonzero `selection` or
  `mutation`
- **THEN** `prepare` raises a validation error that names `MoranProcessSystem` and the parameter

#### Scenario: Constant fitness unchanged
- **WHEN** `MoranProcessSystem(n_individuals=10, selection=0.5)` runs with a seed
- **THEN** its trajectory equals the one recorded before the change with the same seed

### Requirement: Moran runs record the mutant count
`MoranProcessSystem` SHALL record at every frame the observable `mutants`, the number `i(t)` of individuals of trait
1, so that a run without mutation has fixed when the last frame holds `i = N` and lost the mutant when it holds `i = 0`.

#### Scenario: Count at every frame
- **WHEN** a Moran system with `n_individuals=10` and `mutants=3` is simulated
- **THEN** the trajectory holds `mutants` at every frame, `3` at the first frame, and an integer between 0 and 10 at
  every other frame

#### Scenario: Absorption
- **WHEN** a run without mutation lasts until one type has fixed
- **THEN** the last value of `mutants` is 0 or `n_individuals`, and every later frame keeps it

### Requirement: Exact fixation probability of a Moran process
`MoranProcessSystem` SHALL provide `get_fixation_probability()`, which returns the exact probability that its initial
`mutants` fix without mutation: `(1 + sum_{k<m} prod_{j<=k} g_j / f_j) / (1 + sum_{k<N} prod_{j<=k} g_j / f_j)` with
the fitness `f_j` of mutants and `g_j` of residents at `j` mutants for a payoff matrix, which is `rho` of #132 for one
mutant, and `(1 - r^-m) / (1 - r^-N)` with `r = 1 + selection` otherwise.

#### Scenario: Prisoner's dilemma value
- **WHEN** `get_fixation_probability()` is called on `MoranProcessSystem(n_individuals=10, mutants=1,
  payoff=[[3, 0], [5, 1]], w=0.1)`
- **THEN** it returns `0.04315` within `1e-5`

#### Scenario: Neutral mutant
- **WHEN** it is called with `selection=0` and no payoff, or with a payoff of four equal entries
- **THEN** it returns `mutants / n_individuals`

#### Scenario: Constant selection
- **WHEN** it is called on `MoranProcessSystem(n_individuals=10, mutants=1, selection=0.5)`
- **THEN** it returns `(1 - 1 / 1.5) / (1 - 1 / 1.5^10)`

#### Scenario: Mutation has no fixation
- **WHEN** it is called on a system with a nonzero `mutation`
- **THEN** it raises a validation error that names `mutation`
