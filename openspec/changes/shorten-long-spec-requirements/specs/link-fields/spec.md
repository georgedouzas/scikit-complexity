## REMOVED Requirements

### Requirement: Exterior operations check the degree
**Reason**: Its text was longer than strict validation allows, so it is split into "The pass compiler checks the degree of exterior operations", and "Reductions over a group add no degree", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Link states take values in a matrix group
**Reason**: Its text was longer than strict validation allows, so it is split into "Link states store matrix group components", and "Matrix groups convert, draw, and project matrices", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Monte Carlo samples matrix link states
**Reason**: Its text was longer than strict validation allows, so it is split into "Wilson sampling of matrix link states", and "Moves of matrix links", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: The pass compiler checks the degree of exterior operations
`PassCompiler` SHALL report, with the code `law-degree`, a codifferential of a site state, an exterior derivative of a
state of the highest degree of a complex, and a sampling of a hyperedge group, each with the path of the law and a fix
that names the operation of the right degree. It SHALL report a coface reduction outside a cell complex with the code
`law-space`.

#### Scenario: Several link issues at once
- **WHEN** a system applies `codifferential` to a site state and samples a hyperedge group
- **THEN** the report holds two issues with the code `law-degree`, each with its own path and fix

### Requirement: Link states store matrix group components
A state SHALL be declarable with a compact matrix group, `SU(n)` or `U(n)`, which stores the `2 n^2` real components of
the matrix of every member, the real and imaginary part of every entry in row order. A matrix group state SHALL be
neither a vector nor a tensor, of order 1 without lags.

#### Scenario: SU(3) links store their components
- **WHEN** a group of links of the complex of a periodic 4 × 4 lattice declares an SU(3) state with the identity as
  default
- **THEN** the state holds 18 components for each of the 32 links, which are the identity matrix of every link

### Requirement: Wilson sampling of matrix link states
`WilsonSamplingInteraction` SHALL sample a matrix group state on the edges of a cell complex with a holonomy score, a
class function of the holonomy of every face, whose local objective of an edge sums the score over the holonomies of
the faces around it started at the edge. Every sweep SHALL project links onto the group.

#### Scenario: Two-dimensional SU(2)
- **WHEN** the Wilson action `-(beta / 2) Re tr U_p` with `beta = 2` is sampled on a periodic 16 × 16 lattice for 300
  sweeps after 100 sweeps of transient
- **THEN** the mean of `Re tr U_p / 2` is within 0.01 of the exact value `I_2(2) / I_1(2)`

#### Scenario: Two-dimensional SU(3)
- **WHEN** the Wilson action `-(beta / 3) Re tr U_p` with `beta = 4` is sampled on a periodic 12 × 12 lattice
- **THEN** the mean of `Re tr U_p / 3` is within 0.01 of the one-plaquette integral over the Haar measure of SU(3)

### Requirement: Reductions over a group add no degree
A reduction over a whole group, such as a mean, SHALL add no degree to the value it appears in, while `PassCompiler`
SHALL still check the exterior operations inside its argument.

#### Scenario: Order parameter of another degree
- **WHEN** a rate on links is scaled by the mean over the faces of a function of the exterior derivative of the links
- **THEN** the report holds no issue with the code `law-degree`

#### Scenario: Misapplied operation inside a mean
- **WHEN** a rate on sites is scaled by the mean of the codifferential of a site state
- **THEN** the report holds an issue with the code `law-degree` for that law

### Requirement: Matrix groups convert, draw, and project matrices
A matrix group SHALL convert matrices to and from their components, draw matrices from the Haar measure of the group
and near its identity, and project matrices onto the group, the unitary factor of their polar decomposition, divided by
the principal root of its determinant for `SU(n)`.

#### Scenario: Draws stay in the group
- **WHEN** matrices of SU(2), SU(3), U(1), or U(2) are drawn from the Haar measure or near the identity
- **THEN** they are unitary, and of unit determinant for the special unitary groups, within 1e-12

#### Scenario: Projection undoes rounding
- **WHEN** matrices of a group are perturbed by 1e-6 and projected
- **THEN** the projected matrices lie in the group and within 1e-5 of the original matrices

### Requirement: Moves of matrix links
A move of `WilsonSamplingInteraction` SHALL multiply a link by a random matrix of the group near the identity, draw it
from the Haar measure, or be a function of the link matrices, accepted by the Metropolis or the Glauber rule, with a
colored or random-sequential schedule. A drive SHALL change a state of several components per member as a whole, with
components on a last axis.

#### Scenario: Links stay in the group
- **WHEN** SU(3) links are sampled for 20 sweeps with the colored or the random-sequential schedule
- **THEN** they are unitary of unit determinant within 1e-12

#### Scenario: Moves of scalars are refused
- **WHEN** a holonomy score is given the flip move, the heat-bath rule, or the checkerboard schedule
- **THEN** checking the interaction raises a `ValidationError` that names the moves, rules, or schedules it takes
