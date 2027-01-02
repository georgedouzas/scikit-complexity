## ADDED Requirements

### Requirement: The extras of control and games hold their libraries
The extra `control` SHALL hold CasADi for the direct methods of optimal control and the open-loop games, and the extra
`games` SHALL hold QuantEcon for finite games. `all` SHALL hold both.

#### Scenario: Installing control
- **WHEN** a user installs `scikit-complexity[control]`
- **THEN** `OptimalControlSolver(method='collocation')` runs without a missing extra

#### Scenario: Installing games
- **WHEN** a user installs `scikit-complexity[games]`
- **THEN** `EquilibriumSolver(method='finite')` runs without a missing extra
