## ADDED Requirements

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
- **WHEN** a law reads `edge(s.i, s.j)` for a joined pair and for a pair with no edge
- **THEN** it reads 1 and 0

#### Scenario: Simple layer
- **WHEN** a jump adds 1 to the count of an edge that exists on a layer that is not a multigraph
- **THEN** the count stays 1 and the network keeps one edge between the pair

### Requirement: Laws read counts through helpers
`node`, `edge`, and `hyperedge` SHALL be helpers of `components/laws/utils` that read the count of a node `node(a)`,
of an edge `edge(a, b)`, and of a hyperedge `hyperedge(a, b, c)`, so the values `s.edge` and `s.hyperedge` of an
interaction along edges keep their meaning. A jump SHALL change a count by naming the helper in its `change`, such as
`{node(s.target): -1}`. A member of a changing network SHALL read `degree` as the number of its
edges at that step.

#### Scenario: A node dies
- **WHEN** a law holds `jumps={'die': {'frequency': mu, 'change': {node(s.target): -1}}}` on a group of nodes
- **THEN** each node is removed with its edges at its first firing

#### Scenario: Live degree
- **WHEN** a jump adds an edge to a node of degree 2 of a changing network
- **THEN** a law of that node reads `degree` 3 at the next step

### Requirement: Pair interactions add edges from every node
An interaction with `along='pairs'` SHALL run its jumps once for every node `s.i` of the group it names with `among`. A
jump that adds `m` to `edge(s.i, s.j)` SHALL join `s.i` to `m` nodes `s.j`, drawn among the nodes not yet joined to it
with the probability of the jump's `weight`, an expression of `s.j` and `s.i` that reads the degree of a candidate as
`s.j.degree`. An interaction along pairs SHALL hold only jumps that change the network, and any other law SHALL be a
validation error.

#### Scenario: Edges drawn by weight
- **WHEN** four nodes aged 0, 1, 2, and 3 without edges each join one node with the weight `(s.j.age - s.i.age) ** 2`
- **THEN** the nodes aged 0 and 3 are joined

#### Scenario: A value law along pairs
- **WHEN** an interaction along pairs holds a `DynamicLaw` with a `rate`
- **THEN** validation reports that an interaction along pairs holds jumps that change the network

### Requirement: Frequencies over pairs are drawn efficiently
The compiler SHALL classify the frequency of a jump over pairs. A factor `edge(i, j)` SHALL draw over the edge list in
`O(E)`. A product `f(i) * g(j)` SHALL draw each end from a sum tree of its weights in `O(log n)` a draw. A sum over `k`
of `edge(i, k) * edge(k, j)` SHALL draw over the paths of length two. Any other frequency over pairs SHALL be a
validation issue with the code `pairs-dense`, whose fix names the three forms.

#### Scenario: Edge factor
- **WHEN** a jump over the pairs of 100,000 nodes has the frequency `beta * edge(s.i, s.j)`
- **THEN** the run draws over the edge list and its memory grows with the edges, not with the pairs

#### Scenario: Product of weights
- **WHEN** a jump joins pairs with the frequency `s.i.degree * s.j.degree / reduction(s.i.degree) ** 2`
- **THEN** each end is drawn from a sum tree of degrees, and the share of draws of a node matches its degree share
  within 0.02 over 10,000 draws

#### Scenario: Dense frequency
- **WHEN** a jump over pairs has the frequency `exp(-abs(s.i.x - s.j.x))`
- **THEN** validation reports an issue with the code `pairs-dense` whose fix names the edge factor, the product, and the
  shared neighbours

### Requirement: Networks grow without bound
A variable group SHALL keep its capacity and its active mask, and a full group SHALL roll the run back, recompile with
the capacity doubled, and continue, so growth costs amortised constant time per member. Edges SHALL be kept as an edge
list and never as a dense matrix. A backend that cannot change sizes, such as JAX, SHALL reject a law that changes a
count with the issue `group-variable`.

#### Scenario: Growth past the capacity
- **WHEN** a network with a capacity of 16 nodes grows by a jump that creates nodes to 1,000 nodes
- **THEN** the run completes and agrees with a run that starts with a capacity of 1,024 nodes under the same seed

#### Scenario: Fixed sizes
- **WHEN** a law that changes `edge(s.i, s.j)` is validated on the JAX backend
- **THEN** validation reports an issue with the code `group-variable`

### Requirement: Jumps create members through the role created
A role named `created` SHALL make the jumps of an interaction create one member of the group it names at each firing,
and the role SHALL bind no member, so an interaction whose only role is `created` runs once a step. The jump's `reset`
SHALL set the start values of the new member, read as `s.created`, from numbers, draws, and the values of the bound
members. The new member SHALL exist from the firing on and join the next draw.

#### Scenario: Values from a parent
- **WHEN** a jump creates a node whose `reset` sets its trait to the trait of the bound node plus a draw of zero spread
- **THEN** the new node holds the trait of the bound node

#### Scenario: New member in the next draw
- **WHEN** a network of one node grows by a jump that creates a node and joins it to a node drawn by degree
- **THEN** the third node can join the second, and every node joins a node that existed before it

### Requirement: Created members join nodes drawn by weight
A jump that creates a member SHALL join it to `m` nodes for the change `{edge(s.created, s.j): m}`, drawn by the jump's
`weight`, and SHALL create it without edges for the change `{node(s.created): 1}`.

#### Scenario: Growth by degree
- **WHEN** a triangle grows for 200 steps by a jump with
  `{'probability': 1, 'change': {edge(s.created, s.j): 2}, 'weight': s.j.degree}`
- **THEN** the network holds 203 nodes and 403 edges

#### Scenario: A node without edges
- **WHEN** a jump creates a node through `{node(s.created): 1}` with `reset={s.created.age: 3}`
- **THEN** the new node holds the age 3 and no edge

## MODIFIED Requirements

### Requirement: Laws change the topology
Dynamic laws SHALL change the topology by changing counts: their jumps and updates add to and subtract from
`edge(a, b)` and `hyperedge(a, b, c)`, create members through the role `created`, and remove members by bringing
their counts to 0. These changes add and remove members of the variable groups on the edges and sites of the network,
so groups on network nodes resize with the nodes.

#### Scenario: Preferential attachment
- **WHEN** a Barabási-Albert growth system adds 10,000 nodes through one jump that creates a node at rate `lam` and
  joins it to two nodes `j` with frequency `lam * s.j.degree / reduction(s.j.degree)`
- **THEN** the degree distribution's tail exponent lies within 0.3 of 3

#### Scenario: Adaptive epidemic
- **WHEN** susceptible nodes rewire away from infected neighbours at a high rate through one jump that subtracts 1 from
  `edge(s.i, s.j)` and adds 1 to `edge(s.i, s.k)`
- **THEN** the epidemic threshold rises above its value without rewiring

#### Scenario: Request on a fixed group
- **WHEN** a jump changes `edge(s.i, s.j)` on a network whose edge group is not variable
- **THEN** validation reports an issue with the code `group-fixed` whose fix is `variable=True`

### Requirement: Variable groups run on compiled backends
The NumPy and Numba backends SHALL run variable groups with capacity layouts and active masks, and SHALL declare their
support for variable and edge groups, so validation accepts them with solvers that support variable groups.

#### Scenario: Growth outside Mesa
- **WHEN** a network that grows by a jump that creates nodes from 10 to 1,000 nodes runs under discrete time on the
  Numba backend
- **THEN** the run completes, every frame holds the active nodes only, and it agrees with the NumPy backend within 1e-12

### Requirement: New nodes attach by weights that read them
The frequency or the probability of a change that joins a member created by a jump to another node SHALL read the start
values that the jump's `reset` sets as `s.created`, beside the symbols of the other node.

#### Scenario: Attachment by distance
- **WHEN** a network grows by a jump that creates nodes with a drawn angle and joins each to other nodes with frequency
  1 within an angular distance of 0.1 and with frequency 0 beyond it
- **THEN** every edge of a new node joins nodes whose angles differ by at most 0.1

### Requirement: Laws add and remove hyperedges
Jumps and updates SHALL add a hyperedge by adding 1 to `hyperedge(a, b, c)` of the members it joins, and remove it by
bringing its count to 0. A variable group on hyperedges SHALL take a `rank` and hold hyperedges of every size up to it,
padded with -1, and laws per hyperedge on a ranked group SHALL raise `RoleError`.

#### Scenario: Hyperedges of several sizes
- **WHEN** a jump creates a node at every step for 10 steps and adds hyperedges of two, three, and four members, each
  with the new node as its last member, in a group of rank 4
- **THEN** the group holds 10 hyperedges of each size, each with the new node as its last member

#### Scenario: Forming and dissolving hyperedges
- **WHEN** three nodes form a triangle hyperedge with probability 0.2 per step and the count of every triangle falls to
  0 with probability 0.25 per step
- **THEN** the mean number of triangles over the last 100 of 200 steps is within 30 percent of 2.4

#### Scenario: Hyperedge beyond the rank
- **WHEN** a jump changes the count of a hyperedge with more members than the rank of the group
- **THEN** preparing the simulation raises `ValidationError`

### Requirement: New ends join independently and in a direction
A jump over pairs with a `probability` SHALL fire for every ordered pair on its own, so each pair becomes an edge with
its probability, independently of the other pairs. On a directed layer `edge(i, j)` SHALL be the edge from `i` to
`j`, so a change of `edge(s.i, s.j)` sends an edge out of `i` and a change of `edge(s.j, s.i)` sends one into it.

#### Scenario: Independent ends both ways
- **WHEN** a jump creates a node at every step for 60 steps and joins it to every earlier node with probability 0.5 in
  each direction of a directed layer
- **THEN** the edges join a share of the ordered pairs within 0.05 of 0.5

### Requirement: New edges are chosen among candidates
A jump SHALL take the keys `candidates`, a number `k` of candidate pairs, and `score`, an expression over the
candidate pair that reads both of its ends. The jump SHALL draw `k` candidate pairs by its frequency form and apply its
change to the candidate of the smallest score. A jump over pairs with `draw: 'one'` and a uniform frequency SHALL run
once per step, and every candidate SHALL join two distinct nodes not yet joined, drawn uniformly.

#### Scenario: Product rule
- **WHEN** edges are added one per step to 2000 isolated nodes by a jump with `candidates: 2` and a `score` that is the
  product of the sizes of the components the pair joins
- **THEN** the largest component holds less than 10 percent of the nodes after 0.8 edges per node and more than half
  of them after 0.95 edges per node

#### Scenario: One candidate
- **WHEN** the same process runs with one candidate
- **THEN** the largest component after 0.8 edges per node is within 0.06 of the Erdős-Rényi value `S = 1 - exp(-1.6 S)`

### Requirement: Triangles close around a node
A jump over pairs with the frequency `sum(edge(s.i, k) * edge(k, s.j))` over `k` SHALL draw the two ends of a
path of length two, and its change of `edge(s.i, s.j)` SHALL close the triangle, and the middle node keeps its edges.
A node without an open pair SHALL join other nodes through a second jump whose frequency is a weight of the node,
nonzero when it has no open pair, times a weight of the other end.

#### Scenario: Closure keeps the neighbours
- **WHEN** the triangle jump fires once on a star of five leaves
- **THEN** the network gains one edge between two leaves and the centre keeps its edges

#### Scenario: Closed neighbourhood
- **WHEN** a node of a complete graph on four nodes with one more isolated node runs the triangle jump and a second jump
  whose weight of the other end is 1 for nodes without edges and 0 for all others
- **THEN** it joins the isolated node

### Requirement: Edges contract
A jump over pairs with the factor `edge(s.i, s.j)` in its frequency SHALL contract the edge when its change holds
`move_links(s.j, s.i)` and brings the count of `s.j` to 0. The node `s.i` SHALL keep the union of their links on every
layer without self-loops or repeated links, and `s.j` SHALL leave the network.

#### Scenario: Union of links
- **WHEN** node 0 of the path 3-0-1-2 contracts its edge with node 1 through `move_links`
- **THEN** node 1 leaves and node 0 joins nodes 2 and 3

### Requirement: Nodes duplicate
A jump that creates a member SHALL duplicate a node when its `reset` copies the values of the node and its change holds
`copy_links(s.i, s.created, keep)`, which gives the copy each link of the node with probability `keep`. The same change
MAY join the copy to the node and to further nodes, as any created member joins them.

#### Scenario: Exact copy
- **WHEN** a node of a cycle duplicates with `copy_links(s.i, s.created, keep=1)` and no other edge
- **THEN** the copy has the neighbours of the node

### Requirement: Replacements remove and add together
One jump SHALL remove the node it binds, by bringing its count to 0, and create a new node through `created` that joins
new ends, so a replacement fired with a probability removes and adds together.

#### Scenario: Turnover keeps the size
- **WHEN** every node of a network of 50 nodes is replaced with probability 0.3 per step for 20 steps
- **THEN** the network holds 50 nodes at every step

### Requirement: Requests act on one drawn member
A jump with the key `draw: 'one'` SHALL fire at every step for one member drawn uniformly among the members present,
node, edge, or hyperedge, with the `probability` of the jump for that member. The key SHALL need discrete time, so a
jump with `draw: 'one'` and a `frequency` is an error.

#### Scenario: One removal per step
- **WHEN** a network of 30 nodes runs a jump with `draw: 'one'` that brings the count of the drawn node to 0 with
  probability one
- **THEN** it holds `30 - t` nodes after `t` steps

#### Scenario: Jump with one member
- **WHEN** a jump with `draw: 'one'` holds a `frequency`
- **THEN** preparing the simulation raises `ValidationError`
