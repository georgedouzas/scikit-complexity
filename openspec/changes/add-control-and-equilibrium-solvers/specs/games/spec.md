## Purpose

Solves games that a system states as objectives reading each other's values, finding Nash equilibria of finite,
continuous, and differential games, and returns each player's values and objective at the equilibrium.

## ADDED Requirements

### Requirement: A game runs under the equilibrium solver
A system whose objectives form a game SHALL run under `EquilibriumSolver`, its default solver, which returns a Nash
equilibrium: values of every player from which no player lowers its objective by changing its own values alone.

#### Scenario: Default solver
- **WHEN** a user runs a system of two players without naming a solver
- **THEN** the run uses `EquilibriumSolver` and reports no `game-unsolved` issue

### Requirement: The method follows the players
`EquilibriumSolver` SHALL pick `'finite'` when every value of every player has a finite domain, `'open-loop'` when the
objectives are run objectives, and `'kkt'` otherwise, unless `method` names one of `'finite'`, `'best-response'`,
`'kkt'`, and `'open-loop'`, with its settings in `method_params`.

#### Scenario: Finite strategies
- **WHEN** both players of a game choose among values of a finite set
- **THEN** the solver uses the method `'finite'`

#### Scenario: A method that does not fit
- **WHEN** a user names `'finite'` for players with values on an interval
- **THEN** validation reports an issue that names the players with infinite domains

### Requirement: Finite games return every equilibrium found
The method `'finite'` SHALL build the payoff tensor of every profile of strategies and return every equilibrium that
the normal-form solvers of the extra `games` find. Over 10^6 profiles it SHALL report an issue that names the count.

#### Scenario: Matching pennies
- **WHEN** two players play matching pennies
- **THEN** the result holds one mixed equilibrium with probability 1/2 on each strategy within 1e-9

#### Scenario: Missing extra
- **WHEN** the method `'finite'` runs in an install without the extra `games`
- **THEN** a `MissingExtraError` names the extra `games`

### Requirement: Continuous games converge to an equilibrium
The methods `'best-response'` and `'kkt'` SHALL return an equilibrium of players with continuous values within `tol`,
and `'best-response'` SHALL stop after `max_iter` rounds with an error that names the last change and suggests `'kkt'`.

#### Scenario: Cournot duopoly
- **WHEN** two firms with linear demand and equal constant costs are solved with each method
- **THEN** each quantity matches the closed-form Cournot quantity within 1e-6

#### Scenario: A cycle
- **WHEN** best responses cycle and never settle
- **THEN** the run stops after `max_iter` rounds with an error that names the last change and suggests `'kkt'`

### Requirement: Differential games solve open-loop strategies
The method `'open-loop'` SHALL solve games whose objectives are run objectives, by the stationarity conditions of every
player stacked with the dynamics, through the extra `control`.

#### Scenario: Linear-quadratic differential game
- **WHEN** two players steer one scalar state with quadratic costs over a finite horizon
- **THEN** the open-loop controls match the solution of the coupled open-loop Riccati equations within 1e-3

### Requirement: The result names every player
A solved game SHALL return an `EquilibriumResult` holding, for each player by the label of its law, its values and its
objective at the equilibrium, with the method and the number of iterations.

#### Scenario: Reading a player
- **WHEN** a user reads the result of a duopoly whose laws are labelled `first` and `second`
- **THEN** the result holds the quantity and the profit of `first` and of `second`
