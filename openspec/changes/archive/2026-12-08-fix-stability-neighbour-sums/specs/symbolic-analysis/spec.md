## ADDED Requirements

### Requirement: Fixed points include neighbour sums
The fixed-point analysis SHALL write every sum, mean, count, or normalized mean over the neighbours of a fixed graph
out for every member, so the Jacobian, the fixed points, and the eigenvalues include the coupling. A neighbour
reduction without an explicit symbolic form, or over neighbours that move, SHALL raise `AnalysisError` naming it, and
the analysis MUST NOT treat an unexpanded reduction as a constant.

#### Scenario: Tipping cascade near a fold
- **WHEN** a user analyses `TippingCascadeNetworkSystem` on the path of four elements with `c = [1.2, 0, 0, 0]` and
  `d = 0.17` at the point `x = [1.199, -0.633, -0.967, -0.997]`
- **THEN** the Jacobian is `diag(1 - 3 x_i^2) + d A`, symmetric, its largest eigenvalue is about -0.175, and the point
  is classified as a stable node

#### Scenario: Fixed points of a network without points
- **WHEN** a user analyses `TippingCascadeNetworkSystem` without `points`
- **THEN** fixed points are returned, each with a zero rate in every node's equation, and no `TypeError` is raised

#### Scenario: Neighbour maximum
- **WHEN** a user analyses a system whose rate law reads the maximum over the neighbours
- **THEN** `AnalysisError` is raised that names the maximum reduction

### Requirement: Points give group states by name
A point given to the fixed-point analysis SHALL accept a group state by its name with one value per member, as well
as one value per component name, and SHALL raise `AnalysisError` that names the state when the number of values is
not the number of members.

#### Scenario: Group state as a list
- **WHEN** a user gives the point `{'elements.x': [1.199, -0.633, -0.967, -0.997]}` for the four tipping elements
- **THEN** the result is that of the point with the keys `elements.x[0]` to `elements.x[3]`

#### Scenario: Wrong number of values
- **WHEN** a user gives three values of `elements.x` for four elements
- **THEN** `AnalysisError` is raised that names `elements.x` and its four members
