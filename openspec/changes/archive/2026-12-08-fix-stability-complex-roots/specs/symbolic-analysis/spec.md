## ADDED Requirements

### Requirement: Found fixed points are real
The fixed points that the analysis finds SHALL be real at the parameter values: a root whose value has an imaginary
part above a relative tolerance of 1e-9 SHALL be dropped, and a real root written with complex numbers SHALL be kept.
Points given by the user MUST be analysed as given.

#### Scenario: Cusp outside the bistable region
- **WHEN** a user analyses `CuspFormSystem(beta1=0.5)` without `points`
- **THEN** one fixed point is returned, classified as a stable node

#### Scenario: Purely imaginary roots
- **WHEN** a user analyses `CuspFormSystem(beta1=0.0, beta2=-1.0)` without `points`
- **THEN** the one fixed point 0 is returned, classified as a stable node

#### Scenario: Three real roots in the irreducible case
- **WHEN** a user analyses `CuspFormSystem(beta1=0.1, beta2=1.0)` without `points`
- **THEN** three fixed points are returned, classified as a stable node, an unstable node, and a stable node
