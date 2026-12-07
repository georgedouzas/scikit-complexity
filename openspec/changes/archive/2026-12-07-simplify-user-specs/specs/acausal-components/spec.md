## MODIFIED Requirements

### Requirement: Algebraic states are determined by equations
A value that a `ConstraintLaw` targets SHALL be an algebraic state that no law integrates and whose value at every time is a solution of
the equations it appears in. A law that integrates an algebraic state SHALL raise a named error, and the trajectory
SHALL record every algebraic state at every frame.

#### Scenario: Integrated algebraic state
- **WHEN** a rate law targets an algebraic state
- **THEN** compiling raises a named error that names the state and says that its equations determine it

#### Scenario: Recorded voltage
- **WHEN** a voltage divider of two resistors driven by a constant source runs
- **THEN** the trajectory holds the voltage of the middle node at every frame, equal to the divided source voltage
