# Spec Delta

## ADDED Requirements

### Requirement: Cart and pole agrees with Gymnasium
The Gymnasium environment that `make_environment` makes of `cart_pole` SHALL agree step by step with Gymnasium's `CartPole-v1`, the reference implementation of
the constants of Barto, Sutton, and Anderson (1983) and of the equations of Florian (2007).

#### Scenario: Same states for the same actions
- **WHEN** `make_environment(CartPoleSystem())` and `CartPole-v1` start from the same state and take the same 200 random
  actions
- **THEN** their observations agree within 1e-12 at every step until one terminates, and both terminate at the same
  step

### Requirement: The vaccination system takes a policy
`SIRVaccinationSystem` SHALL take the constructor parameter `policy`, `None` by default for its present behaviour, or
the learned model of a `PolicyInteraction` that observes its compartments, sets its vaccination rate within its allowed
values, and is rewarded by minus the infected share and the cost of vaccination.

#### Scenario: Default behaviour kept
- **WHEN** `SIRVaccinationSystem()` is prepared and simulated with a seed
- **THEN** its trajectory equals the trajectory before this change within 1e-12
