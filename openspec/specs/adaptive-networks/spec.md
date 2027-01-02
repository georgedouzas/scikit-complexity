# adaptive-networks Specification

## Purpose
Lets a user build networks whose structure and edge states evolve together with the states of their nodes, across
several relation layers, with neighbourhood reductions in any space.

## Requirements

### Requirement: Generators create reproducible networks
The space layer SHALL generate Erdős-Rényi, Watts-Strogatz, Barabási-Albert, configuration-system, stochastic block,
lattice, and complete network spaces from the simulation's random stream.

#### Scenario: Same seed, same network
- **WHEN** a Watts-Strogatz network is generated twice with the same seed
- **THEN** both networks have identical edges

### Requirement: Interactions read and change edge states
An interaction with the space `network.get_cells('edges')` SHALL read an edge group of the same network, run its laws
once per edge, and read and target the states of the edge member and of the members at its source and target.

#### Scenario: Hebbian weights
- **WHEN** an interaction grows the weights of an edge group with the product of the activities at both ends
- **THEN** edges between co-active nodes end with higher weights than edges between inactive ones

### Requirement: Layers separate relation types
A network space SHALL hold several named layers over the same nodes, and each interaction and edge group SHALL take the
edges of one layer as its space, `network.get_cells('edges', layer=name)`.

#### Scenario: Two relations
- **WHEN** a system has a contact layer for infection and a work layer for wages
- **THEN** infection spreads only along contact edges, and wages flow only along work edges

#### Scenario: Missing layer
- **WHEN** an interaction names a layer the network space does not have
- **THEN** validation reports an issue with the code `binding` that lists the layers of the space

### Requirement: Laws change the topology
Dynamic laws SHALL change the topology by changing counts: their jumps and updates add to and subtract from
`edge(a, b)` and `hyperedge(a, b, c)`, create members at the position `created`, and remove members by bringing
their counts to 0. These changes add and remove members of the variable groups on the edges and sites of the network,
so groups on network nodes resize with the nodes. A law SHALL read the member at a position as
`s.get_value('<group>', at='<position>')`, and the requirements below write `i`, `j`, `k`, `created`, `source`, and
`target` for the node at that position, as in `j = s.get_value('nodes', at='j')`, and `link` for
`s.get_value('links', at='edge')`.

#### Scenario: Preferential attachment
- **WHEN** a Barabási-Albert growth system adds 10,000 nodes through one jump that creates a node at every step and
  joins it to two nodes `j` with the weight `j.degree`
- **THEN** the degree distribution's tail exponent lies within 0.3 of 3

#### Scenario: Adaptive epidemic
- **WHEN** susceptible ends of edges to infected nodes rewire at a high rate along edges through a jump that subtracts 1
  from `edge(source, target)` and adds 1 to `edge(source, j)` with the weight `1 - j.i`
- **THEN** the epidemic threshold rises above its value without rewiring

#### Scenario: Request on a fixed group
- **WHEN** a jump changes `edge(i, j)` on a network whose edge group is not variable
- **THEN** validation reports an issue with the code `group-fixed` whose fix is `variable=True`

### Requirement: Variable groups run on compiled backends
The NumPy and Numba backends SHALL run variable groups with capacity layouts and active masks, and SHALL declare their
support for variable and edge groups, so validation accepts them with solvers that support variable groups.

#### Scenario: Growth outside Mesa
- **WHEN** a network that grows by a jump that creates nodes from 10 to 1,000 nodes runs under discrete time on the
  Numba backend
- **THEN** the run completes, every frame holds the active nodes only, and it agrees with the NumPy backend within 1e-12

### Requirement: Laws reduce over neighbourhoods
Laws SHALL use reductions of expressions over neighbours: network neighbours of a layer weighted by an edge state,
lattice neighbours, neighbours within a radius, the k nearest neighbours, or neighbours within a vision cone. Validation
SHALL report a neighbourhood that the system's space does not offer.

#### Scenario: Kuramoto synchronisation
- **WHEN** 1000 Kuramoto oscillators with Lorentzian frequencies of half-width γ run on a complete graph with coupling
  above and below `2 * γ`
- **THEN** the order parameter stays near 0 below the critical coupling and grows above it

#### Scenario: Flocking
- **WHEN** the Vicsek system runs at low noise and high density
- **THEN** the polar order parameter exceeds 0.9

#### Scenario: Metric neighbourhood on a network
- **WHEN** a law reduces over `Radius(1.0)` in a system on a network space
- **THEN** validation reports an issue with the code `law-space` that suggests a continuous space or a layer

### Requirement: Networks are recorded and drawn
Trajectories SHALL hold network snapshots whenever the topology changes, and Rerun SHALL draw them as graphs with
node and edge colors from states.

#### Scenario: Snapshot by frame
- **WHEN** a user asks a trajectory of a growing network for frame 10
- **THEN** it returns the nodes and edges present at frame 10

### Requirement: New nodes attach by weights that read them
The frequency or the probability of a change that joins a member created by a jump to another node SHALL read the start
values that the jump's `reset` sets as `created`, beside the symbols of the other node.

#### Scenario: Attachment by distance
- **WHEN** a network grows by a jump that creates nodes with a drawn angle and joins each to other nodes with frequency
  1 within an angular distance of 0.1 and with frequency 0 beyond it
- **THEN** every edge of a new node joins nodes whose angles differ by at most 0.1

### Requirement: Laws add and remove hyperedges
Jumps SHALL remove a hyperedge by bringing its count to 0 and form one by adding 1 to `hyperedge(i, j, size=k)`, which
joins `i` to `k - 1` nodes drawn by the `weight`, or `hyperedge(created, j, size=k)` for a new node. A variable group on
hyperedges SHALL take a `rank` and hold hyperedges of every size up to it, padded with -1, and laws per hyperedge on a
ranked group SHALL raise `RoleError`.

#### Scenario: Hyperedges of several sizes
- **WHEN** a jump creates a node at every step for 10 steps and adds hyperedges of two, three, and four members through
  `hyperedge(created, j, size=k)` in a group of rank 4
- **THEN** the group holds 10 hyperedges of each size, each with the new node as a member

#### Scenario: Forming and dissolving hyperedges
- **WHEN** three nodes form a triangle hyperedge with probability 0.2 per step and the count of every triangle falls to
  0 with probability 0.25 per step
- **THEN** the mean number of triangles over the last 100 of 200 steps is within 30 percent of 2.4

#### Scenario: Hyperedge beyond the rank
- **WHEN** a jump changes the count of a hyperedge with more members than the rank of the group
- **THEN** preparing the simulation raises `ValidationError`

### Requirement: New ends join independently and in a direction
A jump that adds edges with `draw: 'each'` SHALL join every candidate `j` on its own with the probability of its
`weight`, clipped to [0, 1], in place of a number of ends drawn by weight. On a directed layer `edge(a, b)` SHALL be the
edge from `a` to `b`, so `edge(i, j)` sends an edge out of `i`, `edge(j, i)` sends one into it, and both in
one change send one each way.

#### Scenario: Independent ends both ways
- **WHEN** a jump creates a node at every step for 60 steps and joins it to every earlier node with `draw: 'each'` and
  the weight 0.5 in each direction of a directed layer
- **THEN** the edges join a share of the ordered pairs within 0.05 of 0.5

### Requirement: Laws read shortest paths of the current network
`shortest_paths(active, over=None, reduce=...)` SHALL reduce over the shortest paths of the active links with the
reductions `'betweenness'` and `'closeness'` of NetworkX, on the network present at every evaluation, computed again
only when the active links change, and the Numba backend SHALL run its laws in Python with a `BackendWarning`.

#### Scenario: Agreement with NetworkX
- **WHEN** the drift of every node is the betweenness or the closeness of the open links of a random graph
- **THEN** it equals NetworkX's measure on the graph of the open links

#### Scenario: Removed nodes
- **WHEN** nodes are removed at random while a map reads their betweenness, on the NumPy and Numba backends
- **THEN** the load read at every step is the betweenness of the network present at its start

### Requirement: Neighbours read the member sets of nodes
`AgentView.neighbors` SHALL take a `group`, so an agent reads the agents of one group on the nodes around it, the
collection of every neighbouring node, apart from the agents of other groups.

#### Scenario: Tokens around a holder
- **WHEN** holders on a path of four nodes count the tokens of their neighbouring nodes
- **THEN** they count the tokens alone, and `neighbors()` counts the holders too

### Requirement: New edges are chosen among candidates
A jump that adds edges from `i` SHALL take the keys `candidates`, a number `k` of candidate ends, and `score`, an
expression of `j` and `i`. The jump SHALL draw `k` candidate ends by its weight and join the candidate of the
smallest score. A jump with `fire: 'one'` SHALL run once per step, and every candidate SHALL then be a whole pair of
two distinct nodes not yet joined, drawn uniformly.

#### Scenario: Product rule
- **WHEN** edges are added one per step to 2000 isolated nodes by a jump with `candidates: 2` and a `score` that is the
  product of the sizes of the components the pair joins
- **THEN** the largest component holds less than 10 percent of the nodes after 0.8 edges per node and more than half
  of them after 0.95 edges per node

#### Scenario: One candidate
- **WHEN** the same process runs with one candidate
- **THEN** the largest component after 0.8 edges per node is within 0.06 of the Erdős-Rényi value `S = 1 - exp(-1.6 S)`

### Requirement: Triangles close around a node
A jump on pairs that adds 1 to `edge(i, j)` with the weight `paths(i, j)` SHALL join `i` to a neighbour of
one of its neighbours, and one that adds 1 to `edge(j, k)` SHALL join two unjoined neighbours `j` and `k` of
`i`, drawn uniformly. Either closes a triangle, and the middle node SHALL keep its edges. A node without an open pair
SHALL apply the change in the jump key `otherwise`, such as `{edge(i, j): 1}`.

#### Scenario: Closure keeps the neighbours
- **WHEN** a leaf of a star of five leaves runs the triangle jump once
- **THEN** the network gains one edge between two leaves and the centre keeps its edges

#### Scenario: Closed neighbourhood
- **WHEN** a node of a complete graph on four nodes with one more isolated node runs the triangle jump and a second jump
  whose weight is 1 for nodes without edges and 0 for all others
- **THEN** it joins the isolated node

### Requirement: Edges contract
A jump on pairs SHALL contract an edge of `i` when its change holds `move_links(j, i)` and brings the count of
`j` to 0, with `j` drawn among the neighbours of `i` by its `weight`. The node `i` SHALL keep the union of their
links on every layer without self-loops or repeated links, and `j` SHALL leave the network.

#### Scenario: Union of links
- **WHEN** node 0 of the path 3-0-1-2 contracts its edge with node 1 through `move_links`
- **THEN** node 1 leaves and node 0 joins nodes 2 and 3

### Requirement: Nodes duplicate
A jump that creates a member SHALL duplicate a node when its change holds `copy_links(i, created, keep, parent)`,
which gives the copy the values of the node, each of its links with probability `keep`, and an edge to the node with
probability `parent`. The same change MAY add `edge(created, j): m` to join the copy to further nodes drawn by the
`weight`.

#### Scenario: Exact copy
- **WHEN** a node of a cycle duplicates with `copy_links(i, created, keep=1)` and no other edge
- **THEN** the copy has the neighbours of the node

#### Scenario: One copy joining each node
- **WHEN** a jump with `fire: 'one'` and `draw: 'each'` holds `copy_links(i, created, keep=0.5, parent=0.4)` and
  `edge(created, j): 1` with the weight 0.2
- **THEN** one node is copied at every step and the copy joins each other node with probability 0.2

### Requirement: Replacements remove and add together
A jump on pairs with the change `{node(i): -1, edge(created, j): m}` SHALL remove the node `i` and create a
new node that joins `m` nodes drawn by its `weight`, so a replacement fired with a probability removes and adds
together.

#### Scenario: Turnover keeps the size
- **WHEN** every node of a network of 50 nodes is replaced with probability 0.3 per step for 20 steps
- **THEN** the network holds 50 nodes at every step

### Requirement: Requests act on one drawn member
A jump with the key `fire: 'one'` SHALL fire at every step for one member drawn uniformly among the members present,
node, edge, or hyperedge, with the `probability` of the jump for that member. The key SHALL need discrete time, so a
jump with `fire: 'one'` and a `frequency` is an error, as are a `fire` other than `'one'`, a `draw` other than
`'each'`, and a `fire` or `draw` on a jump that changes no network.

#### Scenario: One removal per step
- **WHEN** a network of 30 nodes runs a jump with `fire: 'one'` that brings the count of the drawn node to 0 with
  probability one
- **THEN** it holds `30 - t` nodes after `t` steps

#### Scenario: Jump with one member
- **WHEN** a jump with `fire: 'one'` holds a `frequency`
- **THEN** preparing the simulation raises `ValidationError`

### Requirement: Members hold counts
Every member of a variable group on a network, a node, an edge, or a hyperedge, SHALL hold a count, 1 while it exists.
Laws SHALL read the count of an edge as `edge(a, b)`, which is 0 for a pair with no edge and the multiplicity on a
multigraph layer, and the count of a hyperedge as `hyperedge(a, b, c)`. On a layer that is not a multigraph a count
SHALL stay at most 1. A jump or an update that brings a count to 0 SHALL remove the member and every edge that ends on
it.

#### Scenario: Removing a node removes its edges
- **WHEN** a jump brings the count of the centre of a star of five leaves to 0
- **THEN** the network holds the five leaves and no edge

#### Scenario: Reading an edge
- **WHEN** a law reads `edge(i, j)` for a joined pair and for a pair with no edge
- **THEN** it reads 1 and 0

#### Scenario: Simple layer
- **WHEN** a jump adds 1 to the count of an edge that exists on a layer that is not a multigraph
- **THEN** the count stays 1 and the network keeps one edge between the pair

### Requirement: Laws read counts through helpers
`node`, `edge`, and `hyperedge` SHALL be helpers of `components/laws/utils` that read the count of a node `node(a)`, of
an edge `edge(a, b)`, and of a hyperedge `hyperedge(a, b, c)`, so the values `s.get_value(path, at='edge')` and
`s.get_value(path, at='hyperedge')` of an interaction on edges keep their meaning. A jump SHALL change a count by naming
the helper in its `change`, such as `{node(s.get_value('nodes')): -1}`. A member of a changing network SHALL read
`degree` as the number of its edges at that step.

#### Scenario: A node dies
- **WHEN** a law holds `jumps={'die': {'frequency': mu, 'change': {node(s.get_value('nodes')): -1}}}` on a group of
  nodes
- **THEN** each node is removed with its edges at its first firing

#### Scenario: Live degree
- **WHEN** a jump adds an edge to a node of degree 2 of a changing network
- **THEN** a law of that node reads `degree` 3 at the next step

### Requirement: Pair interactions add edges from every node
An interaction with the space `network.get_cells('pairs')` SHALL run its jumps once for every node `i` of the group its
laws name. A jump that adds `m` to `edge(i, j)` SHALL join `i` to `m` nodes `j`, drawn among the nodes not yet joined
to it with the probability of the jump's `weight`, an expression of `j` and `i` that reads the degree of a candidate as
`j.degree`. An interaction on pairs SHALL hold only jumps that change the network, and any other law SHALL be a
validation error.

#### Scenario: Edges drawn by weight
- **WHEN** four nodes aged 0, 1, 2, and 3 without edges each join one node with the weight `(j.age - i.age) ** 2`
- **THEN** the nodes aged 0 and 3 are joined

#### Scenario: A value law along pairs
- **WHEN** an interaction on pairs holds a `DynamicLaw` with a `rate`
- **THEN** validation reports that an interaction on pairs holds jumps that change the network

### Requirement: Weights draw the ends of new edges
The `weight` of a jump that adds an edge SHALL be evaluated for every candidate end, an expression of the values and the
degree of `j` and of the values of the node the edge leaves, and the end SHALL be drawn among the nodes not yet joined
to that node with the probability of its weight, so no pair is ever listed. The helper `paths(i, j)` SHALL be a
factor of a weight that weighs each candidate by the number of paths of length two from `i`.

#### Scenario: Preparing many nodes
- **WHEN** an interaction on pairs over 100,000 nodes is prepared
- **THEN** preparing takes no longer than preparing an interaction on the edges of the same network

#### Scenario: Paths close triangles
- **WHEN** every node of a path of eight nodes joins one node with probability 0.3 and the weight `paths(i, j)`
- **THEN** every new edge joins two nodes two steps apart on the path

### Requirement: A weight reads no count of an edge
A weight that reads the count of an edge SHALL be a validation error whose fix names the values of `j`, `paths`, and
interactions on edges, since it would draw over all pairs.

#### Scenario: A weight that reads a count
- **WHEN** a jump on pairs has the weight `edge(i, j)`
- **THEN** validation reports that the weight draws over all pairs and names the forms to use

### Requirement: Created nodes close triangles with further edges
A law that holds a jump creating a node by a weight and a second jump that adds `m` edges from `created` with the
weight `paths(created, j)` SHALL add `m` further edges, each closing a triangle with a first contact with the
probability of the second jump and otherwise drawn by the first weight, the growth of Holme and Kim.

#### Scenario: Growth of Holme and Kim
- **WHEN** a triangle grows by a node a step that joins one node by degree and two further nodes, each closing a
  triangle with probability 0.7
- **THEN** it runs as the growth of today with one first edge, two further edges, and the closing probability 0.7

### Requirement: Networks grow without bound
A variable group SHALL keep its capacity and its active mask, and a full group SHALL roll the run back, recompile with
the capacity doubled, and continue, so growth costs amortised constant time per member. Edges SHALL be kept as an edge
list and never as a dense matrix. A backend that runs no network, such as JAX, SHALL reject a law that changes a count
with the issue `backend-unsupported`.

#### Scenario: Growth past the capacity
- **WHEN** a network with a capacity of 16 nodes grows by a jump that creates nodes to 1,000 nodes
- **THEN** the run completes and agrees with a run that starts with a capacity of 1,024 nodes under the same seed

#### Scenario: Fixed sizes
- **WHEN** a law that changes `node(s.get_value('nodes'))` is validated on the JAX backend
- **THEN** validation reports an issue with the code `backend-unsupported`

### Requirement: Jumps create members at the position created
A read at the position `created` SHALL make the jumps of an interaction create one member of the group it reads at each
firing, and the position SHALL hold no existing member, so an interaction whose only position is `created` runs once a
step. The jump's `reset` SHALL set the start values of the new member, read as `created`, from numbers, draws, and the
values of the members the law reads. The new member SHALL exist from the firing on and join the next draw.

#### Scenario: Values from a parent
- **WHEN** a jump creates a node whose `reset` sets its trait to the trait of the node it reads plus a draw of zero
  spread
- **THEN** the new node holds the trait of that node

#### Scenario: New member in the next draw
- **WHEN** a network of one node grows by a jump that creates a node and joins it to a node drawn by degree
- **THEN** the third node can join the second, and every node joins a node that existed before it

### Requirement: Created members join nodes drawn by weight
A jump that creates a member SHALL join it to `m` nodes for the change `{edge(created, j): m}`, drawn by the jump's
`weight`, and SHALL create it without edges for the change `{node(created): 1}`.

#### Scenario: Growth by degree
- **WHEN** a triangle grows for 200 steps by a jump with
  `{'probability': 1, 'change': {edge(created, j): 2}, 'weight': j.degree}`
- **THEN** the network holds 203 nodes and 403 edges

#### Scenario: A node without edges
- **WHEN** a jump creates a node through `{node(created): 1}` with `reset={created.age: 3}`
- **THEN** the new node holds the age 3 and no edge

### Requirement: Edges rewire along edges
A jump of an interaction on the edges with the change `{edge(source, target): -1, edge(source, j): 1}` SHALL move the
target end of its edge to a node `j` drawn by its `weight`, and `edge(target, j)` SHALL keep the target end in place of
the source. The change `{edge(source, j): m}` alone SHALL add `m` edges from the source end, and `edge(target, j)` from
the target end.

#### Scenario: Adaptive rewiring
- **WHEN** every edge of a network rewires with probability 0.2 a step to a node drawn by degree
- **THEN** the network keeps its nodes and its number of edges, and its edges change

### Requirement: Jumps mark the members they fire for
A jump that changes a network SHALL set to 1 each value of a member it reads that its `reset` sets to 1, such as
`{link.added: 1}`, when it fires, so a law that reads the mark fires once, and SHALL set the start values of a new
edge read at the position `created` of the edge group. A `reset` that sets another value of a member it reads, or marks
two values, SHALL be a validation error.

#### Scenario: A shortcut per link
- **WHEN** every link of a ring adds a shortcut with the probability `0.3 * (1 - link.added)` and the reset
  `{s.get_value('links', at='created').added: 1, link.added: 1}`
- **THEN** every link adds at most one shortcut, and every shortcut starts marked

### Requirement: A created node joins a hyperedge and edges together
A change that creates a node in `hyperedge(created, j, size=k)` SHALL also accept `edge(created, j)`,
`edge(j, created)`, or both, so the new node forms a hyperedge with `k - 1` nodes drawn by the weight and joins
further nodes by edges of its own. A hyperedge together with edges that do not join the created node is an error.

#### Scenario: New good of a catalytic network
- **WHEN** a jump creates a node with `{hyperedge(created, j, size=3): 1, edge(created, j): 1}`, the weight
  0.3, and `draw: 'each'`
- **THEN** it runs as the node in a hyperedge that also joins each node with probability 0.3

### Requirement: Weights read the neighbours of the drawn end
The drawn end `j` SHALL hold `other`, the view of its neighbours, so a weight such as
`neighbors(j.other.age)` reads the values of the neighbours of every candidate.

#### Scenario: Weight by the neighbours
- **WHEN** a jump creates a node joined to one node with the weight `neighbors(j.other.age + 1)`
- **THEN** it draws every candidate with the weight of its number of neighbours

### Requirement: Simplices glue to edges
Without `draw: 'each'`, `edge(created, j): 1` beside a hyperedge of a created node SHALL join the new node to every
member of its hyperedge, the first two being the ends of an existing edge drawn uniformly. A created node in a hyperedge
without edges SHALL draw all its members by the weight and add no edge.

#### Scenario: Triangles glued to edges
- **WHEN** a jump creates a node at every step for 20 steps from one triangle with
  `{hyperedge(created, j, size=3): 1, edge(created, j): 1}`
- **THEN** the network holds 21 triangles and 43 edges

### Requirement: Jumps remove the hyperedge a law reads
A jump of an interaction whose law reads a group on the hyperedges SHALL remove the hyperedge of the member it reads
with `{hyperedge(s.get_value('groups')): -1}`, the count of one member of the group `groups`.

#### Scenario: Dissolving every hyperedge
- **WHEN** a network with two hyperedges runs `{hyperedge(s.get_value('groups')): -1}` with probability one
- **THEN** it holds no hyperedge after one step
