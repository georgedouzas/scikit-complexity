## ADDED Requirements

### Requirement: Fixed points of periodic states cover one period
For a state whose rates are all periodic in it, by its declared period or by being unchanged under a shift of `2π`,
the fixed-point analysis SHALL return every fixed point in one period, each with its classification, and SHALL report
points that differ by whole periods once.

#### Scenario: Both branches of the Adler equation
- **WHEN** a user analyses `AdlerEquationSystem(detuning=0.5, epsilon=1.0)` without `points`
- **THEN** the fixed points are `-arcsin(Δω/ε)`, classified as an unstable node, and `π + arcsin(Δω/ε)`, equal to
  `7π/6` at these values, classified as a stable node

#### Scenario: Substituted parameters
- **WHEN** a user analyses the same system with its parameters substituted before solving
- **THEN** the fixed points are `-π/6` and `7π/6`, with the same classifications

#### Scenario: Outside the locking range
- **WHEN** a user analyses `AdlerEquationSystem(detuning=2.0, epsilon=1.0)` without `points`
- **THEN** no fixed point is returned
