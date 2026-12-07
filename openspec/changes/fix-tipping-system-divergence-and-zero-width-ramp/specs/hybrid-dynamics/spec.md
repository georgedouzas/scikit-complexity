## MODIFIED Requirements

### Requirement: Drivers force laws in time
Laws SHALL use step, ramp, pulse, pulse train, and interpolated series inputs of time, and the solver SHALL respect
their discontinuities, also when it keeps one integrator across frames and the run has no end time. A ramp whose end
equals its start SHALL be a step to its height at the start.

#### Scenario: Step response
- **WHEN** a first-order system receives a step input at time 5
- **THEN** its response before 5 is exactly the unforced solution and after 5 matches the analytic step response within
  1e-6

#### Scenario: Pulse train in a persistent integrator
- **WHEN** a decay receives a pulse train of period 21 and width 1/24 and runs with `ScipyODESolver` until time 10
- **THEN** the next breakpoint after time 1 is 21, and the final state matches the analytic response within a relative
  tolerance of 1e-5

#### Scenario: Zero-width ramp
- **WHEN** a law uses a ramp from time 2 to time 2 of height 5
- **THEN** the input is 0 before time 2 and 5 from time 2 on, with no division by zero

