## REMOVED Requirements

### Requirement: Lattices define sites and ordered neighbourhoods
**Reason**: Its text was longer than strict validation allows, so it is split into "Lattices and ball neighbourhoods", and "Ball offsets come in a fixed order", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Monte Carlo copies labels between neighbouring sites
**Reason**: Its text was longer than strict validation allows, so it is split into "Region sampling copies labels between neighbouring sites", "Region scores constrain volumes and surfaces", and "Region scores on networks weigh contacts and volumes", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Lattices and ball neighbourhoods
The modelling layer SHALL define lattices of any dimension with periodic, fixed, or reflecting edges, and neighbourhoods
as ordered offsets. One ball neighbourhood SHALL give the offsets within a radius under a named metric, Chebyshev,
Manhattan, or hexagonal, with the site itself left out, put first, or kept in its lexicographic place. A lattice space
SHALL name the metric of the neighbourhood agents query, and SHALL take no second name for it.

#### Scenario: Moore neighbourhood on a torus
- **WHEN** a user asks for the Chebyshev ball of radius 1 around the corner cell of a periodic 10 × 10 lattice
- **THEN** the result holds the eight cells around it, wrapping across both edges

#### Scenario: Former neighbourhoods are gone
- **WHEN** a user needs the Moore, von Neumann, box, or triangular neighbourhood, or imports `GeneratorNeighborhood`
  from `skcomplex.core.components.spaces`
- **THEN** the first are `Neighborhood('radius')` with the metric `'chebyshev'`, `'manhattan'`, or `'hexagonal'`, and the
  import fails with `ImportError`, since the project ships no alias for a removed class

### Requirement: Region sampling copies labels between neighbouring sites
`RegionSamplingInteraction` SHALL sample a state of integer labels on a `LatticeSpace` or a `NetworkSpace` with a region
score and the move `'copy'`, copying the label of a random neighbour into a random site, `hits` times per site and
sweep, accepted by the Metropolis or the Glauber rule. A region score SHALL refuse moves other than `'copy'` and the
heat-bath rule, and the move `'copy'` SHALL refuse other objectives.

#### Scenario: Zero temperature never raises the objective
- **WHEN** four regions are sampled at infinite intensity
- **THEN** the objective recomputed from the labels of every frame never grows

#### Scenario: Refused moves
- **WHEN** a region score is given the move `'flip'` or the heat-bath rule, or a row score the move `'copy'`
- **THEN** preparing the interaction raises a validation error

### Requirement: Ball offsets come in a fixed order
The Chebyshev and Manhattan offsets of a ball neighbourhood SHALL come in lexicographic order, and the hexagonal offsets
ring by ring, counterclockwise.

#### Scenario: Von Neumann neighbourhood
- **WHEN** a user asks for the Manhattan ball of radius 1 in two dimensions
- **THEN** the offsets are `(-1, 0)`, `(0, -1)`, `(0, 1)`, and `(1, 0)`, in that order

#### Scenario: Wolfram order
- **WHEN** a user asks for the Chebyshev ball of radius 1 in one dimension with the site kept in its place
- **THEN** the offsets are `(-1,)`, `(0,)`, and `(1,)`, the order of Wolfram's rule numbers

#### Scenario: Hexagonal ball
- **WHEN** a user asks for the hexagonal ball of radius 1
- **THEN** the offsets are the six triangular neighbours counterclockwise from the direction of the second axis, so
  the offset `k + 3` modulo 6 is opposite to the offset `k`

### Requirement: Region scores constrain volumes and surfaces
The region score of `RegionSamplingInteraction` SHALL be the weighted contact energy between different labels of
neighbouring sites plus elastic constraints `a_l (V_l - A_l)^2` and `b_l (S_l - B_l)^2` on the volume and the surface
of every region, whose strengths and targets are functions of the labels. The sampler SHALL keep the volume and the
surface of every label and update the two changed labels on each accepted copy.

#### Scenario: Volume constraint holds on average
- **WHEN** one region of 9 sites in a medium on a periodic 12 × 12 lattice is sampled with unit contacts and a volume
  constraint of target 30
- **THEN** its volume averages within 2 of 30 after 50 sweeps

### Requirement: Region scores on networks weigh contacts and volumes
On a network, `RegionSamplingInteraction` SHALL weigh contacts by the edge attribute `'weight'` and site volumes by the
node attribute `'volume'`.

#### Scenario: Weighted networks
- **WHEN** a periodic grid graph with node volumes 0.5 and edge weights 2 holds one region with a volume target of 30
- **THEN** the weighted volume of the region averages within 2 of 30
