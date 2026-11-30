## MODIFIED Requirements

### Requirement: Link and plaquette states are edge and hyperedge groups
A state on links SHALL be held by an `Element` with `on='edges'` on a `CellComplexSpace`, and a state on plaquettes by an
`Element` with `on='hyperedges'`, with one member per cell.

#### Scenario: Potential and field strength
- **WHEN** a user places a group with a potential on the edges and a group with a field strength on the hyperedges of
  the `CellComplexSpace` of a periodic 16 × 16 lattice
- **THEN** the groups hold 512 potential values and 256 field strength values

### Requirement: Monte Carlo samples link states
An `ObjectiveLaw` that `MetropolisSolver` samples SHALL sample a state of a group on the edges of a cell complex, with a local objective that reduces
over `Neighborhood('coface')`, one sweep of all links per unit of time. Its `'colored'` schedule SHALL
update together only links that share no face, and every draw SHALL come from the simulation's random stream.

#### Scenario: Two-dimensional U(1)
- **WHEN** the energy `-beta * neighbors(cos(exterior_derivative(s.theta)), over=Neighborhood('coface'))` with
  `beta = 2` is sampled with the `'rotate'` move on the complex of a periodic 32 × 32 lattice for 4000 sweeps after
  1000 sweeps of transient
- **THEN** the mean cosine of the plaquette sums is within 0.01 of the exact value `I_1(2) / I_0(2)`

#### Scenario: Reproducible sampling
- **WHEN** a Z_3 link system sampled with the `'random-value'` move and the `'heat-bath'` rule runs twice with the same
  seed
- **THEN** both runs give identical link values at every frame

#### Scenario: Colored schedule on an odd lattice
- **WHEN** the colored schedule colors the links of the complex of a periodic lattice with 15 sites along one axis
- **THEN** no two links of one class share a plaquette

### Requirement: Monte Carlo samples matrix link states
`WilsonSamplingInteraction` SHALL sample a matrix group state on the edges of a cell complex with a holonomy score, a class
function of the holonomy of every face, whose local objective of an edge sums the score over the holonomies of the faces
around it started at the edge. A move SHALL multiply a link by a random matrix of the group near the identity, draw it
from the Haar measure, or be a function of the link matrices, accepted by the Metropolis or the Glauber rule, with a
colored or random-sequential schedule. Every sweep SHALL project links onto the group. A drive SHALL change a state
of several components per member as a whole, with components on a last axis.

#### Scenario: Two-dimensional SU(2)
- **WHEN** the Wilson action `-(beta / 2) Re tr U_p` with `beta = 2` is sampled on a periodic 16 × 16 lattice for 300
  sweeps after 100 sweeps of transient
- **THEN** the mean of `Re tr U_p / 2` is within 0.01 of the exact value `I_2(2) / I_1(2)`

#### Scenario: Two-dimensional SU(3)
- **WHEN** the Wilson action `-(beta / 3) Re tr U_p` with `beta = 4` is sampled on a periodic 12 × 12 lattice
- **THEN** the mean of `Re tr U_p / 3` is within 0.01 of the one-plaquette integral over the Haar measure of SU(3)

#### Scenario: Links stay in the group
- **WHEN** SU(3) links are sampled for 20 sweeps with the colored or the random-sequential schedule
- **THEN** they are unitary of unit determinant within 1e-12

#### Scenario: Moves of scalars are refused
- **WHEN** a holonomy score is given the flip move, the heat-bath rule, or the checkerboard schedule
- **THEN** checking the interaction raises a `ValidationError` that names the moves, rules, or schedules it takes
