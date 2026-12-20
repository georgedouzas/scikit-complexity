## MODIFIED Requirements

### Requirement: Poisson brackets decide conservation
`invariants` SHALL compute the Poisson brackets of expressions given as `Observable`s over the canonical
pairs of a system's `HamiltonianInteraction`s, and SHALL decide whether each expression is conserved, from its Poisson
bracket with the Hamiltonian for a Hamiltonian system and from its Lie derivative along the vector field otherwise. It
SHALL decide symbolically, or numerically at random states when simplification does not decide, and SHALL report which
method decided.

#### Scenario: Energy and angular momentum
- **WHEN** a user checks the energy, the angular momentum, and the first momentum component of the Kepler problem
- **THEN** the energy and the angular momentum are reported conserved, and the momentum component is reported not
  conserved with its rate of change

#### Scenario: Jacobi integral of a Lagrangian system
- **WHEN** a user checks the Jacobi integral of a restricted three-body problem written with
  `EulerLagrangeInteraction` of `shared.general.mechanics`
- **THEN** it is reported conserved from the Lie derivative along the vector field

#### Scenario: Brackets without canonical pairs
- **WHEN** a user asks for the Poisson brackets of a system with no `HamiltonianInteraction`
- **THEN** `AnalysisError` is raised that names `HamiltonianInteraction`

### Requirement: Fixed points keep per-member interaction parameters
The fixed-point analysis SHALL give every member of a group its own value of each parameter that an interaction bound
to the group declares with one value per member, in the equations, the Jacobian, the fixed points, and the
eigenvalues, as it does for the parameters of the group's element. It MUST NOT replace the values of the members by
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
- **WHEN** a user analyses the same system with its parameters substituted before solving
- **THEN** the fixed points are `-π/6` and `7π/6`, with the same classifications

#### Scenario: Outside the locking range
- **WHEN** a user analyses the same system with `detuning=2.0` and `epsilon=1.0` without `points`
- **THEN** no fixed point is returned

### Requirement: Found fixed points are real
The fixed points that the analysis finds SHALL be real at the parameter values: a root whose value has an imaginary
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

### Requirement: Fixed points include neighbour sums
The fixed-point analysis SHALL write every sum, mean, count, or normalized mean over the neighbours of a fixed graph
out for every member, so the Jacobian, the fixed points, and the eigenvalues include the coupling. A neighbour
reduction without an explicit symbolic form, or over neighbours that move, SHALL raise `AnalysisError` naming it, and
the analysis MUST NOT treat an unexpanded reduction as a constant.

#### Scenario: Tipping cascade near a fold
- **WHEN** a user analyses a tipping cascade network, built from a group on the path of four elements and a fold
  rate law with the shifts `c` and the coupling `d` to the sum over the neighbours, with `c = [1.2, 0, 0, 0]` and
  `d = 0.17` at the point `x = [1.199, -0.633, -0.967, -0.997]`
- **THEN** the Jacobian is `diag(1 - 3 x_i^2) + d A`, symmetric, its largest eigenvalue is about -0.175, and the point
  is classified as a stable node

#### Scenario: Fixed points of a network without points
- **WHEN** a user analyses the same tipping cascade network without `points`
- **THEN** fixed points are returned, each with a zero rate in every node's equation, and no `TypeError` is raised

#### Scenario: Neighbour maximum
- **WHEN** a user analyses a system whose rate law reads the maximum over the neighbours
- **THEN** `AnalysisError` is raised that names the maximum reduction

## REMOVED Requirements

### Requirement: Symmetries are checked by the analysis
**Reason**: `noether` is shared code of the physics systems in `skcomplex.systems.physics.common.mechanics`, which
leaves the package for the gallery.
**Migration**: Import `noether` in a gallery script from `shared.physics.mechanics`.
