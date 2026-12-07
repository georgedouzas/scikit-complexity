# Spec Delta

## ADDED Requirements

### Requirement: Pendulum swing-up takes a policy
`pendulum_swing_up` SHALL take the constructor parameter `policy`, `None` for the energy-pumping controller of Åström
and Furuta (2000), or the learned model of a `PolicyInteraction` that observes the cosine and sine of the angle and the
angular velocity, sets the pivot acceleration within its bounds, and is rewarded by an observable of closeness to the
upright position, which scores the controller too.

#### Scenario: Reference controller is rewarded
- **WHEN** `PendulumSwingUpSystem().prepare().simulate(horizon=20)` runs the energy-pumping controller from the hanging
  position
- **THEN** the mean reward over the last half of the run is above the mean reward of the pendulum left hanging

#### Scenario: Default behaviour kept
- **WHEN** `PendulumSwingUpSystem()` is prepared and simulated
- **THEN** its trajectory equals the trajectory before this change within 1e-12
