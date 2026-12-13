## ADDED Requirements

### Requirement: Linear SDEs are sampled exactly at any step
The library SHALL provide a solver that samples an SDE whose drift is affine in the state with constant coefficients
and whose noise amplitudes are constant from its exact Gaussian transition over each frame interval, with shared and
correlated noise, so that recorded states carry no discretisation error whatever the step. Its draws SHALL come from
the run's random stream.

#### Scenario: Ornstein-Uhlenbeck at a coarse step
- **WHEN** 20000 members of `dx = -x dt + sqrt(0.5) dW` start at 0 and are recorded with the exact solver every 1
  time unit
- **THEN** the variance after one frame is within 3% of `0.25 (1 - e^(-2))`, and the lag-1 autocorrelation of a
  stationary series of 20000 frames is within 0.02 of `e^(-1)`

#### Scenario: Deterministic linear flow
- **WHEN** the flow `dx/dt = A x` with `A = [[-1, -2], [2, -1]]` and no noise is recorded every 0.7 with the exact
  solver
- **THEN** every frame equals `expm(0.7 A)` applied to the previous one within 1e-12

#### Scenario: Same seed
- **WHEN** a linear SDE runs twice with the exact solver and random state 0
- **THEN** the two trajectories are equal

### Requirement: The exact sampler refuses problems that are not linear
The exact solver SHALL raise a `SolverError` that names the first offending state and suggests the numerical SDE
solver when the drift is not affine in the state, when a coefficient depends on time, or when a noise amplitude depends
on the state, and validation SHALL reject events, jumps, boundaries, delays, and renewals under it.

#### Scenario: Nonlinear drift
- **WHEN** `WeakeningOrnsteinUhlenbeckSystem` is simulated with the exact solver
- **THEN** it raises a `SolverError` that names `particles.x` and suggests `SDESolver`

#### Scenario: Multiplicative noise
- **WHEN** a state with the rate `-x` and the noise amplitude `0.3 x` is simulated with the exact solver
- **THEN** it raises a `SolverError` that names the state
