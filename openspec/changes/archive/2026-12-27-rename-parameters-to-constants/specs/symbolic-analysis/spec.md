## RENAMED Requirements

- FROM: `### Requirement: Parameter signs reach the solver`
- TO: `### Requirement: Constant signs reach the solver`

- FROM: `### Requirement: Fixed points keep per-member interaction parameters`
- TO: `### Requirement: Fixed points keep per-member interaction constants`

## MODIFIED Requirements

### Requirement: Constant signs reach the solver
Constants SHALL give the symbolic solver their sign from their domain or, for real domains, from their current value.
A sign question that remains SHALL raise a named error that names the constants and suggests declaring their domain.

#### Scenario: Plain positive numbers
- **WHEN** a user solves the small-angle pendulum with `g` and `l` given as plain positive numbers
- **THEN** the solution is returned without a sign question

### Requirement: Fixed points keep per-member interaction constants
The fixed-point analysis SHALL give every member of a group its own value of each constant that an interaction bound
to the group declares with one value per member, in the equations, the Jacobian, the fixed points, and the
eigenvalues, as it does for the constants of the group's element. It MUST NOT replace the values of the members by
that of the first member.

#### Scenario: One species of generalized Lotka-Volterra
- **WHEN** a user analyses a generalized Lotka-Volterra system, built from a group of species and a rate law with
  per-member growth rates `b` and interactions `a`, with one species, `b = [1.0]` and `a = [[-0.5]]`
- **THEN** the Jacobian is `b + 2 a x`, the fixed points are 0 and 2, and the point 2 has the eigenvalue -1 and is
  classified as a stable node

#### Scenario: Species with different growth rates
- **WHEN** a user analyses the same generalized Lotka-Volterra system with `b = [1.0, 2.0]` and `a = [[-1, 0], [0, -1]]`
- **THEN** the fixed points are `(0, 0)`, `(0, 2)`, `(1, 0)`, and `(1, 2)`, and at `(1, 2)` the eigenvalues are -1
  and -2, those of `diag(b + A x) + diag(x) A`, classified as a stable node

#### Scenario: Interacting species with different growth rates
- **WHEN** a user analyses the stability of the same generalized Lotka-Volterra system with `b = [1.0, 2.0]` and
  `a = [[-1, -0.5], [-0.5, -1]]` at the point `(0, 2)`
- **THEN** the eigenvalues are 0 and -2, those of `diag(b + A x) + diag(x) A`

### Requirement: Fixed points of periodic states cover one period
For a state whose rates are all periodic in it, by its declared period or by being unchanged under a shift of `2π`,
the fixed-point analysis SHALL return every fixed point in one period, each with its classification, and SHALL report
points that differ by whole periods once.

#### Scenario: Both branches of the Adler equation
- **WHEN** a user analyses an Adler equation system, built from an angle element and the rate law
  `detuning + epsilon sin(theta)`, with `detuning=0.5` and `epsilon=1.0` without `points`
- **THEN** the fixed points are `-arcsin(Δω/ε)`, classified as an unstable node, and `π + arcsin(Δω/ε)`, equal to
  `7π/6` at these values, classified as a stable node

#### Scenario: Substituted parameters
- **WHEN** a user analyses the same system with its constants substituted before solving
- **THEN** the fixed points are `-π/6` and `7π/6`, with the same classifications

#### Scenario: Outside the locking range
- **WHEN** a user analyses the same system with `detuning=2.0` and `epsilon=1.0` without `points`
- **THEN** no fixed point is returned

### Requirement: Found fixed points are real
The fixed points that the analysis finds SHALL be real at the constant values: a root whose value has an imaginary
part above a relative tolerance of 1e-9 SHALL be dropped, and a real root written with complex numbers SHALL be kept.
Points given by the user MUST be analysed as given.

#### Scenario: Cusp outside the bistable region
- **WHEN** a user analyses a system of one element whose rate law is `beta1 + beta2 x - x^3`, with `beta1=0.5` and
  `beta2=1.0`, without `points`
- **THEN** one fixed point is returned, classified as a stable node

#### Scenario: Purely imaginary roots
- **WHEN** a user analyses the same system with `beta1=0.0` and `beta2=-1.0` without `points`
- **THEN** the one fixed point 0 is returned, classified as a stable node

#### Scenario: Three real roots in the irreducible case
- **WHEN** a user analyses the same system with `beta1=0.1` and `beta2=1.0` without `points`
- **THEN** three fixed points are returned, classified as a stable node, an unstable node, and a stable node
