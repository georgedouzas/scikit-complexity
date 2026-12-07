## MODIFIED Requirements

### Requirement: Lattice systems run fast and stream as images
Lattice rules SHALL run vectorised on the NumPy and Numba backends, and lattices SHALL stream to Rerun as images colored
by state, unless the lattice group or its element type declares another visual.

#### Scenario: Large Game of Life
- **WHEN** a 1000 × 1000 Game of Life runs on the Numba backend with real-time pacing
- **THEN** it sustains 30 steps per second, and the viewer shows the lattice as an image

#### Scenario: Visual of the element type
- **WHEN** an element type declares the visual `('heights', {})` and a lattice group of it is created without a
  visual argument
- **THEN** the group's visual is `heights`, not an image

#### Scenario: Element type without a visual
- **WHEN** an element type declares no visual and a lattice group of it is created without a visual argument
- **THEN** the group's visual is an image

### Requirement: Lattices define sites and ordered neighbourhoods
The modelling layer SHALL define lattices of any dimension with periodic, fixed, or reflecting edges, and neighbourhoods
as ordered offsets. One ball neighbourhood SHALL give the offsets within a radius under a named metric, Chebyshev,
Manhattan, or hexagonal, with the site itself left out, put first, or kept in its lexicographic place. The Chebyshev and
Manhattan offsets SHALL come in lexicographic order, and the hexagonal offsets ring by ring, counterclockwise. A lattice
space SHALL name the metric of the neighbourhood agents query, and SHALL take no second name for it.

#### Scenario: Moore neighbourhood on a torus
- **WHEN** a user asks for the Chebyshev ball of radius 1 around the corner cell of a periodic 10 × 10 lattice
- **THEN** the result holds the eight cells around it, wrapping across both edges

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

#### Scenario: Former neighbourhoods are gone
- **WHEN** a user needs the Moore, von Neumann, box, or triangular neighbourhood, or imports `GeneratorNeighborhood`
  from `skcomplex.core.components.spaces`
- **THEN** the first are `Neighborhood('radius')` with the metric `'chebyshev'`, `'manhattan'`, or `'hexagonal'`, and the
  import fails with `ImportError`, since the project ships no alias for a removed class

### Requirement: Monte Carlo copies labels between neighbouring sites
`RegionSamplingInteraction` SHALL sample a state of integer labels on a `LatticeSpace` or a `NetworkSpace` with a region
score and the move `'copy'`, copying the label of a random neighbour into a random site, `hits` times per site and
sweep, accepted by the Metropolis or the Glauber rule. The region score SHALL be the weighted contact energy between
different labels of neighbouring sites plus elastic constraints `a_l (V_l - A_l)^2` and `b_l (S_l - B_l)^2` on the
volume and the surface of every region, whose strengths and targets are functions of the labels. The sampler SHALL keep
the volume and the surface of every label and update the two changed labels on each accepted copy. A network SHALL
weigh contacts by the edge attribute `'weight'` and site volumes by the node attribute `'volume'`. A region score SHALL
refuse moves other than `'copy'` and the heat-bath rule, and the move `'copy'` SHALL refuse other objectives.

#### Scenario: Volume constraint holds on average
- **WHEN** one region of 9 sites in a medium on a periodic 12 × 12 lattice is sampled with unit contacts and a volume
  constraint of target 30
- **THEN** its volume averages within 2 of 30 after 50 sweeps

#### Scenario: Zero temperature never raises the objective
- **WHEN** four regions are sampled at infinite intensity
- **THEN** the objective recomputed from the labels of every frame never grows

#### Scenario: Weighted networks
- **WHEN** a periodic grid graph with node volumes 0.5 and edge weights 2 holds one region with a volume target of 30
- **THEN** the weighted volume of the region averages within 2 of 30

#### Scenario: Refused moves
- **WHEN** a region score is given the move `'flip'` or the heat-bath rule, or a row score the move `'copy'`
- **THEN** preparing the interaction raises a validation error

### Requirement: Groups on sites read values in the shape of their space
A group on the sites of a lattice or of a network SHALL be an `Element` given that `space`, one member per site, with no second element class
for it. It SHALL take a value in the shape of the lattice, or a mapping from node to value on a network, as one row per
site, and SHALL take the default visual of its space when its members declare none.

#### Scenario: Lattice-shaped values
- **WHEN** a user builds a group on the sites of a 3 × 4 lattice with a state given as a 3 × 4 array
- **THEN** the prepared group has 12 members and the state has one row per site, in row-major order

#### Scenario: Node mapping on a network
- **WHEN** a user builds a group on the sites of a network with a state given as a mapping from node to value
- **THEN** the state has one row per node, in the order of the nodes of the graph
