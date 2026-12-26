## MODIFIED Requirements

### Requirement: Monte Carlo samples link states
A `StaticLaw` objective that `MetropolisSolver` samples SHALL sample a state of a group on the edges of a cell complex,
with a local objective that reduces over `Neighborhood('coface')`, one sweep of all links per unit of time. The
`'colored'` schedule of the solver SHALL update together only links that share no face, and every draw SHALL come
from the simulation's random stream.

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
