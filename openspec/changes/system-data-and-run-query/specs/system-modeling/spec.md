## MODIFIED Requirements

### Requirement: Runs check invariants
A system built with `invariants={name: tolerance}` SHALL check, at every frame of every run, that each named observable
stays within its tolerance of its first value, and SHALL raise `ConservationError` naming the observable and the first
frame that breaks it. `invariants` SHALL be a constructor parameter of the system, not an argument of `simulate`.

#### Scenario: Violated invariant
- **WHEN** a law creates wealth from nothing in a system whose run declares the observable `total_wealth` invariant
- **THEN** the run raises `ConservationError` naming `total_wealth` and the first frame that breaks it

### Requirement: States declare an order with initial derivatives
The order of a state SHALL be the highest derivative its laws give or read, and the compiler SHALL add the derivatives
of orders 1 to `k - 1` as states named with primes. Their initial values SHALL come from the start data and default
to zero, and they SHALL appear in trajectories by name and be readable in laws with `derivative`.

#### Scenario: Initial angular velocity
- **WHEN** a pendulum interaction gives `theta.diff(t, 2)` and the system is prepared with the data
  `{"bob.theta'": 0.5}` and `theta=0.1`
- **THEN** the run starts with angle 0.1 and angular velocity 0.5, and the trajectory returns both `bob.theta` and
  `bob.theta'`

#### Scenario: First order unchanged
- **WHEN** the laws of a state give only its first derivative
- **THEN** the system compiles with no derived states

### Requirement: Derivatives, lags, and delays are written in Sage
A law SHALL be written in Sage, with every state a function of the time `t`: derivatives as `x.diff(t, k)`, past values
as `x(t=t - k)`, and delays as `x(t=t - tau)`. The library SHALL define no functions of its own for them, and the order
of a state SHALL be the highest derivative or lag its laws use.

#### Scenario: A pushed particle
- **WHEN** a user prepares a particle under gravity with the data `{"ball.x'": 1.5}` and simulates it
- **THEN** the run starts with the velocity 1.5, and `trajectory.get_values("ball.x'")` returns the velocity

#### Scenario: A difference equation with two lags
- **WHEN** an interaction returns `UpdateLaw(y, a * y(t=t - 1) + b * y(t=t - 2))`
- **THEN** the compiled map keeps two past values of `y`, and `states_` lists `economy.y`, `economy.y[-1]`, and
  `economy.y[-2]`

### Requirement: Components are prepared against their context
Elements, interactions, spaces, neighbourhoods, and systems SHALL derive from `BaseComponent`, which gives `label`,
parameters, cloning, tags, and `prepare(context)`, and no `run`. An interaction SHALL implement `_prepare` against the
namespace of the elements its roles bind and set `laws_`, and the engine SHALL prepare a clone of it for every binding.
Laws SHALL be frozen values, and systems SHALL also have `simulate`.

#### Scenario: An interaction learns its laws
- **WHEN** a user prepares a gravity interaction against a namespace with the symbol `x` of its target
- **THEN** `laws_` holds `RateLaw(x.diff(t, 2), -g)`, and the interaction has no `run`

#### Scenario: The user's interaction stays unchanged
- **WHEN** a user prepares a system that binds one interaction object to two groups
- **THEN** the engine prepares a clone per binding, and the user's interaction has no `laws_`

#### Scenario: A system is prepared and simulated
- **WHEN** a user calls `system.prepare().simulate(horizon=10)`
- **THEN** the call returns a trajectory up to time 10
