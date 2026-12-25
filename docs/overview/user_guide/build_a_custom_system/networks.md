# Networks

This page builds systems on a graph, for models where who meets whom matters more than where each member stands. A
[`NetworkSpace`](../core_components/spaces.md#networkspace) holds a NetworkX graph. Its nodes carry the members of
groups on its sites, and its edges carry the members of groups on its edges. Here the space holds the karate club of
Zachary, a social network of 34 members, and returns the first five edges as their sources and targets.

```python
import networkx as nx

from skcomplex.components.spaces import NetworkSpace

space = NetworkSpace(nx.karate_club_graph()).prepare()
space.edges_[None][0][:5].tolist(), space.edges_[None][1][:5].tolist()
```

The first five edges join member 0 to the members 1 to 5, so the sources read `[0, 0, 0, 0, 0]` and the targets
`[1, 2, 3, 4, 5]`.

The states and the structure of a network can change together. Interactions read and change the states of edges, laws
reduce over the neighbours of a node and over its shortest paths, and topology requests add and remove nodes, edges,
and hyperedges. The sections below take these in turn.

## Generators and layers

This section builds a network with a NetworkX generator and adds a second relation over the same nodes as a layer. A
generator takes a seed, so a network drawn for an experiment is reproducible. Here two small-world graphs of
Watts and Strogatz drawn with the same seed are compared.

```python
import networkx as nx

from skcomplex.components.spaces import NetworkSpace

first = NetworkSpace(nx.watts_strogatz_graph(100, 6, 0.1, seed=7))
second = NetworkSpace(nx.watts_strogatz_graph(100, 6, 0.1, seed=7))
sorted(first.graph.edges) == sorted(second.graph.edges)
```

The two graphs have the same edges, so the block returns `True`.

A layer names a second relation over the same nodes, such as the
colleagues at work beside the contacts at home. Here four people form a path at home and all meet at work.

```python continuation
space = NetworkSpace(nx.path_graph(4), layers={'work': nx.complete_graph(4)}).prepare()
list(space.graphs_), [item.tolist() for item in space.edges_['work']]
```

The prepared space holds the graphs of the layers `None` and `'work'`. The work layer has all six edges of four nodes,
from `[0, 0, 0, 1, 1, 2]` to `[1, 2, 3, 2, 3, 3]`.

- A `NetworkSpace` takes any NetworkX graph, so the generators of NetworkX build it, such as `nx.erdos_renyi_graph`,
  `nx.watts_strogatz_graph`, or `nx.barabasi_albert_graph`.
- Node positions in the node attribute `pos`, as `nx.random_geometric_graph` sets them, become the fitted `positions_`.

Preparing a network turns every layer into arrays, keyed by its label, with `None` for the graph itself. `graphs_`
holds the graph of each layer, `edges_` the source and target of every edge, and `adjacency_` the neighbours of every
node in compressed sparse row form.

## Interactions over edges

This section gives every edge a value of its own, such as the weight of a synapse, and changes it from the values at
both ends. An [`Element`](../core_components/elements.md#element) with `on='edges'` holds one member per edge of the
network. An [`Interaction`](../core_components/interactions.md#interaction) with `among`, the group on the nodes, and
`along='edges'`, the edges of its network, runs its laws once per edge. In the Hebbian rule, the weight of a synapse
grows with the product of the activities at its two ends. Here the first three neurons of a ring of six are active.

```python
import networkx as nx
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Hebbian(Interaction):
    def __init__(self, label, *, among: Role = 'neurons', along='edges', eta=1.0):
        super().__init__(label, among=among, along=along)
        self.eta = eta

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.edge.w, rate=s.eta * s.source.a * s.target.a)]


space = NetworkSpace(nx.cycle_graph(6))
neurons = Element('neurons', values={'a': [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]}, space=space)
synapses = Element('synapses', values={'w': 0.1}, space=space, on='edges')
system = System(elements=[neurons, synapses], interactions=[Hebbian('hebb')]).prepare()
trajectory = system.simulate(horizon=np.arange(3) * 0.5)
np.round(trajectory.get_values('synapses.w')[-1], 3).tolist()
```

The two synapses that join active neurons, the first and the third edge, grow from 0.1 to 1.1 in one unit of time. The
other four stay at 0.1.

- The laws read `s.source` and `s.target`, the members at both ends, and `s.edge`, the member of the edge.
- Rate, noise, and jump laws may target any of the three, and update laws the edge member.
- `along` takes the name of a layer in place of `True`, such as `along='edges', along_params={'layer': 'work'}`, for the
  edges of that layer.

## Hypergraphs and laws per hyperedge

This section couples more than two nodes at once, such as three oscillators that pull on each other only as a triad.
A hyperedge is a set of nodes that interact together, and a hypergraph is a set of hyperedges.
`NetworkSpace(graph, hyperedges=...)` takes one of these forms.

- sequences of at least two nodes,
- an XGI `Hypergraph`,
- an XGI `SimplicialComplex`, whose faces of at least two nodes are its hyperedges.

An [`Interaction`](../core_components/interactions.md#interaction) with `among`, the group on the nodes, and
`along='hyperedges', along_params={'size': 3}` runs its laws once per hyperedge of three members, and
`along='hyperedges'` once per hyperedge of every size. Here five phase oscillators on a complete graph pull on each
other through the three-body term `K sin(theta_j + theta_k - 2 theta_i)` over all triangles. The `problem` of a
trajectory is the compiled system. Its `drift` gives the rates of every state at a time, a state, and parameters, and
`problem.states.read` picks the rates of one state.

```python
import itertools

import networkx as nx
import numpy as np
import xgi
from sage.all__sagemath_symbolics import sin

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Triads(Interaction):
    def __init__(self, label, *, among: Role = 'phases', along='hyperedges', along_params={'size': 3}, K=1.0):
        super().__init__(label, among=among, along=along, along_params=along_params)
        self.K = K

    def _prepare(self, s):
        super()._prepare(s)
        first, second = (other.theta for other in s.others)
        self.laws_ = [DynamicLaw(target=s.member.theta, rate=s.K * sin(first + second - 2 * s.member.theta))]


triangles = xgi.Hypergraph([list(nodes) for nodes in itertools.combinations(range(5), 3)])
space = NetworkSpace(nx.complete_graph(5), hyperedges=triangles)
phases = Element('phases', values={'theta': np.linspace(0, 1, 5)}, space=space)
system = System(elements=[phases], interactions=[Triads('triads')]).prepare()
problem = system.simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
len(space.prepare().hyperedges_), np.round(problem.states.read(drift, 'phases.theta'), 3).tolist()
```

The space holds 10 triangles, all sets of three of five nodes. The rates of the phases are `[5.403, 3.199, 0.0, -3.199,
-5.403]`, so the oscillators at the ends move toward the middle one and the phases draw together.

The members of an XGI hyperedge follow the order of the nodes of the graph. The prepared space holds `hyperedges_`, the
node indices of every hyperedge, `incidence_`, the sparse incidence matrix of nodes and hyperedges, and `memberships_`,
the hyperedges around every node. The laws of an interaction along hyperedges read three names.

- `s.member`, the focal member,
- `s.others`, the other members in hyperedge order,
- `s.members`, which `reduction` reduces with `over=s.members`.

A law of the focal member runs once per member of every hyperedge and adds into that member. The compiler builds one
gather table per size of hyperedge, so the laws run as gathers and scatter-adds on the NumPy and Numba backends. The
blocks below read rates through `drift` as this one does.

An element on the hyperedges is read as `s.hyperedge`, or else an element on the edges as `s.edge`, the edge that joins
the first two members of the hyperedge. A law that targets either runs once per hyperedge. Hyperedges that share an edge
would set it several times, so a link that several nodes act on lists them all in one hyperedge. The gallery script of
[spatial triadic percolation][triadic] lists the negative and then the positive regulators of every link, whose numbers
the link holds, and pads the hyperedges to one size with members its law leaves out.

Validation rejects two mistakes with the issue code `binding`, an interaction whose size no hyperedge of the network
has, and an element on the edges whose edge does not join the first two members of a hyperedge.

### Random groups and neighbourhoods

This section lets members meet in small groups that form anew at every step. An
[`Interaction`](../core_components/interactions.md#interaction) with `among`, a group, and
`along='partition', along_params={'size': k}` splits the group into random groups of `k` members at every step, and runs
its laws once for every member of every group. In the majority rule of Galam, voters talk in random groups of three, and
every group adopts the opinion of its majority. Here each of 30 voters starts with opinion 1 with a probability of 0.7.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def majority(s):
    return [
        DynamicLaw(target=s.member.s, update=where(reduction(s.members.s, kind='mean', over=s.members) > 1 / 2, 1, 0))
    ]


opinions = (np.random.default_rng(0).random(30) < 0.7).astype(float)
voters = Element('voters', values={'s': opinions}, n_members=30)
galam = Interaction('galam', among='voters', along='partition', along_params={'size': 3}, laws=majority)
run = System(elements=[voters], interactions=[galam], random_state=0).prepare().simulate(horizon=5)
run.get_values('voters.s').mean(axis=1).round(2).tolist()
```

The share of opinion 1 rises from 0.67 to 0.7, 0.8, 0.9, and then 1.0, where it stays. The majority takes over.

The groups can also be fixed by the space. In the public goods game, each player in a group pays 1 to cooperate, and
the group shares the total multiplied by a factor. With `along='neighborhoods'`, every player of a lattice forms a
group with its four neighbours, contributes its strategy `s`, and sums its payoffs over the groups it belongs to.

```python continuation
def goods(s):
    return [
        DynamicLaw(
            target=s.member.payoff, update=4.5 * reduction(s.members.s, kind='mean', over=s.members) - s.member.s
        )
    ]


strategies = (np.random.default_rng(1).random(100) < 0.5).astype(float)
lattice = LatticeSpace((10, 10), metric='manhattan')
players = Element('players', values={'s': strategies, 'payoff': 0.0}, space=lattice)
game = Interaction('goods', among='players', along='neighborhoods', laws=goods)
run = System(elements=[players], interactions=[game]).prepare().simulate(horizon=1)
run.get_values('players.payoff')[-1][:5].round(2).tolist()
```

The first five players earn `[6.3, 9.9, 8.5, 14.4, 11.2]` after one round, the sums of the shares of the five groups
that hold each of them.

The laws of a group run on the same path as the laws per hyperedge, and the groups of a step are its hyperedges.

- The laws read the namespace of one group: `s.member`, the member they change, `s.others`, and `s.members`.
- An update law gives the value of the member in the next step, so the system runs in discrete time.
- A member takes the sum of the values of the groups that hold it. A member in no group keeps its value.
- `along='partition'` draws the groups again at every step from the random stream of the simulation, and
  `along_params={'size': 2}` draws pairs. Two runs with one seed draw the same groups, on the NumPy and the Numba
  backends alike.
- `'neighborhoods'` takes every member and the members around it in the space, fixed for the run.

### Coupling over the hyperedges of a member

This section couples every member to the hyperedges around it with one reduction. The reduction
`hyperedges(expression, kind='sum', size=None, weights=None, neighborhood=None)` of `skcomplex.components.laws.utils`
reduces an expression written for one hyperedge over the hyperedges around every member of a group on the nodes of a
network with hyperedges, as `neighbors` does for one neighbour. Here it repeats the three-body coupling of the
oscillators above, as one rate of a member.

```python
import itertools

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import sin

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges, reduction
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def triads(s):
    theta, others = s.target.theta, s.target.others
    return [DynamicLaw(target=theta, rate=hyperedges(sin(others[0].theta + others[1].theta - 2 * theta), size=3))]


triangles = [list(nodes) for nodes in itertools.combinations(range(5), 3)]
space = NetworkSpace(nx.complete_graph(5), hyperedges=triangles)
oscillators = Element('oscillators', values={'theta': np.linspace(0, 1, 5)}, space=space)
coupling = Interaction('triads', roles={'target': 'oscillators'}, laws=triads)
problem = System(elements=[oscillators], interactions=[coupling]).prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
np.round(problem.states.read(drift, 'oscillators.theta'), 3).tolist()
```

The rates `[5.403, 3.199, 0.0, -3.199, -5.403]` equal those of the interaction along hyperedges above.

An update law with the same reduction sets the next value of a state. Here five players meet in three groups of
different sizes, and each earns three times the mean contribution of each group, less its own contribution, summed over
its groups.

```python continuation
def goods(s):
    members = s.target.members
    share = 3 * reduction(members.s, over=members) / reduction(1, kind='count', over=members) - s.target.s
    return [DynamicLaw(target=s.target.payoff, update=hyperedges(share))]


groups = NetworkSpace(nx.complete_graph(5), hyperedges=[[0, 1, 2], [1, 2, 3, 4], [0, 4]])
players = Element('players', values={'s': [1.0, 0.0, 1.0, 1.0, 0.0], 'payoff': 0.0}, space=groups)
game = Interaction('goods', roles={'target': 'players'}, laws=goods)
run = System(elements=[players], interactions=[game]).prepare().simulate(horizon=1)
run.get_values('players.payoff')[-1].round(2).tolist()
```

The payoffs are `[1.5, 3.5, 1.5, 0.5, 3.0]`. The second player, a defector in two groups with two cooperators each,
earns the most.

Inside the expression these names hold.

- `s.target.others` holds the other members of the hyperedge in its order,
- `s.target.members` holds all its members, which `reduction` reduces with
  `over=s.target.members`,
- `s.target` is the reading member.

The reductions are those of `neighbors`. Without a size the expression reads `s.target.members`, and only the sum, the
mean, and the count run over hyperedges of several sizes. A law that reads it outside a network with hyperedges gets
the issue code `law-space`, and a size the network lacks gets the code `binding`.

### Hyperedges of current neighbours

This section forms the hyperedges of a member from its neighbours in a continuous space, so they change as the members
move. With `over`, a neighbourhood of the space,
`hyperedges(expression, size=k, neighborhood=Neighborhood('radius', {'radius': r}))` reduces over the hyperedges that
every member forms with each set of `k - 1` of its current neighbours, the other members of a set in increasing member
order. The sets are found again from the positions at every evaluation, so a member that enters or leaves the
neighbourhood joins or leaves every set at once.
[`Neighborhood('nearest', {'k': k})`](../core_components/spaces.md#neighborhood) and
[`Neighborhood('radius', {'radius': r, 'angle': angle})`](../core_components/spaces.md#neighborhood) work too. Such sets
carry the many-body terms of flocks and schools, three-body potentials such as Axilrod-Teller and Stillinger-Weber, and
group interactions in crowds and social models.

Here four gliders move in a [`ContinuousSpace`](../core_components/spaces.md#continuousspace), and a three-body
alignment acts only on a member whose two neighbours flank it. The value `x` of a glider is its position, since it is
named after an axis of the space. The weight `(1 - cos) / 2` is 1 when the neighbours sit on opposite sides and 0 when
they sit on the same side.

```python
import numpy as np
from sage.all__sagemath_symbolics import sqrt

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def flank(s):
    member, others = s.target, s.target.others
    first, second = others[0].x - member.x, others[1].x - member.x
    cosine = first * second / sqrt((first * first) * (second * second))
    return (1 - cosine) / 2 * ((others[0].u - member.u) + (others[1].u - member.u)) / 2


def glide(s):
    alignment = hyperedges(flank(s), size=3, neighborhood=Neighborhood('radius', {'radius': 1.0}))
    return [DynamicLaw(target=s.target.x, rate=s.target.u), DynamicLaw(target=s.target.u, rate=alignment)]


plane = ContinuousSpace(extent=(10.0, 10.0))
x = np.array([[5.0, 5.0], [4.5, 5.0], [5.5, 5.0], [8.0, 8.0]])
u = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
gliders = Element('gliders', values={'x': x, 'u': u}, n_members=4, space=plane)
system = System(
    elements=[gliders], interactions=[Interaction('glide', roles={'target': 'gliders'}, laws=glide)])
problem = system.prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
problem.states.read(drift, 'gliders.u').round(3).tolist()
```

The first glider sits between the second and the third, so it gains `[1.0, 0.5]`, the mean of their relative
velocities. The second and the third have their neighbours on one side, and the last has none, so they gain nothing.

The number of sets is `C(d, k - 1)` for `d` neighbours, so the cost grows as `N d^(k - 1)` for `N` members. Hyperedges
of four members at ten neighbours are 84 sets per member, so a neighbourhood of a few neighbours keeps the cost low.
The size is required, between 2 and 5. The NumPy and Numba backends run these reductions, and the Numba backend reduces
every set as it visits it, without storing the sets. A neighbourhood outside a continuous space gets the issue code
`law-space`, and another backend the code `backend-unsupported`.

### Ordered phases of update laws

This section lets a later rule of a step read what an earlier rule of the same step wrote. By default every update law
of a step reads the states at the start of the step, so a payoff and an imitation that reads it would need two steps.
Phases order the laws within a step. Here the public goods game of a lattice plays in the phase `play`. In the phase
`imitate`, a player whose payoff is below the mean payoff of its neighbours adopts the strategy of their majority.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors, reduction, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def play(s):
    return [
        DynamicLaw(
            target=s.member.payoff,
            update=5.5 * reduction(s.members.s, kind='mean', over=s.members) - s.member.s,
            label='play',
        )
    ]


def imitate(s):
    player = s.target
    behind = player.payoff < neighbors(player.other.payoff, kind='mean')
    majority = where(neighbors(player.other.s, kind='mean') > 0.5, 1, 0)
    return [DynamicLaw(target=player.s, update=where(behind, majority, player.s), label='imitate')]


strategies = (np.random.default_rng(0).random(400) < 0.5).astype(float)
lattice = LatticeSpace((20, 20), metric='manhattan')
players = Element('players', values={'s': strategies, 'payoff': 0.0}, space=lattice)
interactions = [
    Interaction('play', among='players', along='neighborhoods', laws=play),
    Interaction('imitation', roles={'target': 'players'}, laws=imitate),
]
run = System(elements=[players], interactions=interactions, random_state=0).prepare().simulate(horizon=30)
round(float(run.get_values('players.s')[0].mean()), 2), round(float(run.get_values('players.s')[-1].mean()), 2)
```

The share of cooperators falls from 0.46 to 0.04 over 30 steps.

- [`UpdateLaw(state, value, phase=...)`](../core_components/laws.md#updatelaw) names a phase.
- The phases run one after the other within a step, on the NumPy and Numba backends. Each reads the states the phases
  before it set.
- Laws without a phase run in the default phase.
- The draws of a step are made once, before the first phase.
- The phases run in the order their laws first appear, so the order of the interactions of a system orders them.

## Reductions over neighbourhoods

This section sums, averages, or counts a quantity over the neighbours of every member, weighted by the state of the edge
between them. `neighbors(expression, kind=..., neighborhood=..., weights=...)` reduces an expression written for one
neighbour, through `s.other`, over the neighbours of every member. Here heat diffuses along a path of three nodes whose
second edge conducts ten times better than the first, and the interaction is a class of its own derived from
[`Interaction`](../core_components/interactions.md#interaction).

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System
from skcomplex.types import Role


class BondExchange(Interaction):
    def __init__(self, label, *, nodes: Role = 'nodes', links: Role = 'links'):
        super().__init__(label)
        self.nodes = nodes
        self.links = links

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.nodes.u, rate=neighbors(s.nodes.other.u - s.nodes.u, weights=s.links.w))]


space = NetworkSpace(nx.path_graph(3))
nodes = Element('nodes', values={'u': [0.0, 1.0, 4.0]}, space=space)
links = Element('links', values={'w': [1.0, 10.0]}, space=space, on='edges')
system = System(elements=[nodes, links], interactions=[BondExchange('diffusion')])
problem = system.prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
problem.states.read(drift, 'nodes.u').tolist()
```

The rates are `[1.0, 29.0, -30.0]`. The middle node gains 1 times its difference of minus 1 to the left and 10 times its
difference of 3 to the right, so 29.

The neighbours come from the space.

- the neighbours of a network, by default,
- a layer, with [`Neighborhood('adjacency', {'layer': label})`](../core_components/spaces.md#neighborhood),
- the neighbourhood of a lattice,
- in a continuous space, `Neighborhood('radius', {'radius': r})` with an optional `angle` for a cone,
  `Neighborhood('nearest', {'k': k})`, and [`Neighborhood('delaunay')`](../core_components/spaces.md#neighborhood), the
  members joined by an edge of the Delaunay triangulation of the positions, such as cells joined by springs, computed
  again every step and across periodic boundaries, on the NumPy backend.

The reductions are `'sum'`, `'mean'`, `'count'`, `'max'`, `'min'`, and `'normalized-mean'`. A weight may read the state
of the edge group of the layer through a role of an interaction, as the weight of the edge that joins the member to its
neighbour. The Kuramoto coupling on a network is
`RateLaw(s.theta, s.omega + s.K * neighbors(sin(s.other.theta - s.theta), kind='mean'))`.

`simulate` rejects a reduction whose neighbourhood the space does not offer, such as
`Neighborhood('radius', {'radius': 1.0})` on a network, with the code `law-space`, and a layer the network lacks with
the code `binding`.

### Connected components of a network

This section finds the clusters of connected members, for percolation or for the giant component of an epidemic. A
connected component is a set of members that links join, directly or through others. Here the six sites of a path are
occupied except the fourth, and every site reads the size of its cluster of occupied sites.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import components, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def clusters(s):
    site = s.target
    both = where(site.occupied > 0, 1, 0) * where(site.other.occupied > 0, 1, 0)
    return [DynamicLaw(target=site.occupied, rate=components(both, kind='size'))]


occupied = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
sites = Element('sites', values={'occupied': occupied}, space=NetworkSpace(nx.path_graph(6)))
system = System(
    elements=[sites], interactions=[Interaction('clusters', roles={'target': 'sites'}, laws=clusters)])
problem = system.prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
problem.states.read(drift, 'sites.occupied').tolist()
```

The sizes are `[3.0, 3.0, 3.0, 1.0, 2.0, 2.0]`. The first three sites form one cluster and the last two another, and
the empty site is a component of its own.

`components(active, kind='label', neighborhood=None)` reduces over the connected components of the active links between
the members of a group. The links are the pairs of neighbours of the neighbourhood, the graph of the network by default.
The expression `active` is written for one link, as in `neighbors`. It reads `s.other`, `s`, and the edge group of a
role, so a condition on both ends gives site percolation and an edge weight gives bond percolation. The reductions are
these.

- `'label'`, the smallest member of the component of every member,
- `'size'`, the size of that component,
- `'largest'`, the size of the largest component,
- `'giant'`, 1 for the members of the largest component.

The NumPy backend runs the `connected_components` of SciPy on the active links, and the Numba backend a union-find.

### Shortest paths of a network

This section reads a quantity of the shortest paths on the network as it is now, such as the load of a node, the number
of shortest paths through it. In the cascade of Motter and Lai (2002), every node has a capacity a little above its
initial load, and a node fails once its load exceeds it. An
[`UpdateLaw`](../core_components/laws.md#updatelaw) whose target is the kind of request `'remove-node'` removes such a
node with the probability its value gives, here 1 for an overloaded node and 0 for the others. Here
the node of the largest load on a scale-free graph of 100 nodes fails first, with a capacity of -1.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import UpdateLaw
from skcomplex.components.laws.utils import shortest_paths, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def overload(s):
    failure = where(shortest_paths(1) > s.target.capacity, 1, 0)
    return [UpdateLaw(None, failure, request='remove-node')]


graph = nx.barabasi_albert_graph(100, 2, seed=0)
loads = nx.betweenness_centrality(graph, normalized=False)
capacity = [1.2 * loads[node] for node in graph.nodes]
capacity[max(loads, key=loads.get)] = -1.0
space = NetworkSpace(graph)
nodes = Element('nodes', values={'capacity': capacity}, space=space)
links = Element('links', space=space, on='edges')
cascade = Interaction('overload', roles={'target': 'nodes'}, laws=overload)
trajectory = System(elements=[nodes, links], interactions=[cascade], space=space).prepare().simulate(horizon=10)
[len(trajectory.get_network(frame).nodes) for frame in range(4)]
```

The network keeps 100 nodes at the start, 99 after the first failure, and 36 after the cascade that follows, where it
stays.

`shortest_paths(active, kind='betweenness', neighborhood=None)` reduces over the shortest paths of the active links
between the members of a group, read without direction, with the links and the activity of `components`. The reductions
are these.

- `'betweenness'`, the number of shortest paths between other members through every member, as
  `networkx.betweenness_centrality(graph, normalized=False)` gives it,
- `'closeness'`, the closeness of every member, as `networkx.closeness_centrality(graph)` gives it.

NetworkX computes the reduction, again only when the active links changed since the last evaluation, so it follows a
network whose topology changes during a run. The Numba backend runs the laws that read it in Python, with a
`BackendWarning`. The gallery script of the [overload cascade of Motter and Lai][motter-lai] removes the node of the
largest load, of the largest degree, or a random node, and lets the cascade run.

## Counts of nodes and edges

Every node and edge of a network that changes has a count, 1 while it exists. A jump of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) changes a count by naming it in its `change` through the helpers
`node`, `edge`, and `hyperedge`, and a count brought to 0 removes the member and every edge that ends on it. Here the
centre of a star of six leaves dies at the first step, and its six edges go with it.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import node
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

nodes = Element('nodes', values={'a': [1.0, 0, 0, 0, 0, 0, 0]}, space=NetworkSpace(nx.star_graph(6)))
death = Interaction(
    'death',
    roles={'target': 'nodes'},
    laws=lambda s: [DynamicLaw(jumps={'die': {'probability': s.target.a, 'change': {node(s.target): -1}}})],
)
network = System(elements=[nodes], interactions=[death]).prepare().simulate(horizon=1).get_network(-1)
network.nodes.size, network.sources.size
```

The network keeps the six leaves and no edge. In an interaction along edges, `{edge(s.source, s.target): -1}` removes
the edge the law runs on, and `frequency` in place of `probability` fires the jump at a rate in continuous time.

### New nodes and edges

An interaction along pairs, `along='pairs'`, runs its jumps once for every node `s.i` of the group it names with
`among`, and each jump that adds 1 or more to `edge(s.i, s.j)` joins `s.i` to that many nodes `s.j`. The engine draws
each `s.j` among the nodes not yet joined to `s.i`, with the probability of its `weight`. A role named `created` makes
the jump create a node of the group it names, whose `reset` sets its start values, and `edge(s.created, s.j)` joins
the new node. Here a node arrives at every step and joins two nodes drawn by their degree, the growth of Barabási and
Albert.

```python
import networkx as nx
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def arrive(s):
    jump = {'probability': 1, 'change': {edge(s.created, s.j): 2}, 'weight': s.j.degree, 'reset': {s.created.age: 0}}
    return [DynamicLaw(jumps={'arrive': jump})]


space = NetworkSpace(nx.complete_graph(3))
nodes, links = Element('nodes', values={'age': 0.0}, space=space), Element('links', space=space, on='edges')
growth = Interaction('growth', roles={'created': 'nodes'}, along='pairs', laws=arrive)
system = System(elements=[nodes, links], interactions=[growth], space=space, random_state=1)
network = system.prepare().simulate(horizon=np.arange(5) * 50.0).get_network(-1)
network.nodes.size, network.sources.size
```

The network ends with 203 nodes and 403 edges. `s.j.degree` reads the degree of a candidate at the step it is drawn,
so a node created at one step is drawn by the next. Two helpers change every link of a node at once.
`{**move_links(s.j, s.i), node(s.j): -1}` contracts a neighbour `s.j` into `s.i`, which keeps the links of both, and
`copy_links(s.i, s.created, keep=0.5)` duplicates `s.i` into a new node that keeps each of its links with the
probability 0.5.

An interaction along edges rewires them. Its jump `{edge(s.source, s.target): -1, edge(s.source, s.j): 1}` moves the
target end of an edge to a node `s.j` drawn by its `weight`. `paths(s.i, s.j)` counts the paths of length two from
`s.i` to `s.j`, so the weight `paths(s.i, s.j)` along pairs joins friends of friends and closes triangles. A second
jump of a law that creates nodes, `{edge(s.created, s.j): 2}` with the weight `paths(s.created, s.j)` and the
probability 0.7, adds two further edges that close triangles with the first contacts with probability 0.7, the
growth of Holme and Kim.

Three jump keys change how the ends are drawn. `draw: 'each'` joins every candidate on its own with the probability of
the `weight`, as in a random graph, and `draw: 'one'` fires the jump for one member drawn uniformly at every step.
`candidates: k` with a `score` draws `k` ends by the weight and joins the one of the smallest score. On a directed
layer `edge(s.j, s.i)` adds an edge into `s.i`, and both orders in one change add one each way. The change
`{node(s.i): -1, edge(s.created, s.j): 2}` replaces `s.i` by a new node that joins two nodes, so the network keeps its
size.

`{edge(s.j, s.k): 1}` joins two unjoined neighbours `s.j` and `s.k` of `s.i`, as a node introduces two of its friends,
and its key `otherwise`, such as `{edge(s.i, s.j): 1}`, joins a node without such a pair to another node.
`{hyperedge(s.i, s.j, size=3): 1}` forms a hyperedge of `s.i` and two nodes drawn by the weight, and
`copy_links(s.i, s.created, keep=0.5, parent=0.2)` joins the copy to its original with the probability 0.2. A `reset`
that sets a value of a bound member to 1, such as `{s.edge.added: 1}`, marks the member when the jump fires, so a law
that reads the mark fires once, and the role `created` bound to the edges sets the start values of a new edge. The
start values of a created node may read the node the jump fires for and draws, such as
`{s.created.trait: s.i.trait + draw('mutation', 'norm', scale=0.1)}` for a child that inherits a mutated trait.

## Topology requests

This section grows, shrinks, and rewires a network while it runs. A change of structure is a kind of request, such as
`'add-node'`, with a dict of its settings, and an [`UpdateLaw`](../core_components/laws.md#updatelaw) whose target is
the kind fires it with a probability at every step, such as
`UpdateLaw(None, 1, request='add-node', request_params={'edges': 2})`. In the growth of Barabási and Albert, one node
joins with two edges at every step, and the new edges prefer nodes of high degree. Here the growth starts from a
triangle and runs 200 steps. The links carry no value, so their element on the edges takes no values. An interaction
without roles, such as `growth` below, runs its laws once per step for the whole network.

```python
import networkx as nx
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def degree(node):
    return neighbors(1)


space = NetworkSpace(nx.complete_graph(3))
nodes = Element('nodes', values={'age': 0.0}, space=space)
links = Element('links', space=space, on='edges')
ageing = Interaction(
    'ageing', roles={'target': 'nodes'}, laws=lambda s: [DynamicLaw(target=s.target.age, update=s.target.age + 1)]
)
growth = Interaction(
    'growth', laws=[UpdateLaw(None, 1, request='add-node', request_params={'edges': 2, 'toward': degree})]
)
system = System(elements=[nodes, links], interactions=[ageing, growth], space=space, random_state=1)
trajectory = system.prepare().simulate(horizon=np.arange(5) * 50.0)
snapshot = trajectory.get_network(-1)
degrees = np.bincount(np.concatenate([snapshot.sources, snapshot.targets]))
snapshot.nodes.size, snapshot.sources.size, int(degrees.max()) > 10
```

The network ends with 203 nodes and 403 edges, the triangle plus 200 nodes with two edges each, and its largest degree
exceeds 10, the hubs that preferential attachment grows.

A network that changes needs no setting to grow. When a law requests a change of the network, the elements on its
nodes and edges become variable, and the engine enlarges their arrays as a Python list grows. The NumPy and Numba
backends run them with fixed array shapes between enlargements, and mark the members present as active.

- laws leave the free rows unchanged,
- reductions read the members present,
- neighbourhoods and interactions over neighbours read the edges present.

A request has the kind `'add-node'`, `'remove-node'`, `'replace-node'`, `'add-edge'`, `'remove-edge'`, `'rewire'`,
`'add-hyperedge'`, `'remove-hyperedge'`, `'close-triangle'`, `'contract-edge'`, or `'duplicate-node'`, and its settings,
such as `edges`, `toward`, `keep`, `values`, `further`, `closing`, and `mark`, form a dict. `UpdateLaw` lists them all.

- `UpdateLaw(None, probability, request=kind, request_params=params)` fires the request with a probability at every
  step, for every member or edge its law runs for.
- [`JumpLaw(rate, request=kind, request_params=params)`](../core_components/laws.md#jumplaw) fires it at a rate.

The iteration and Gillespie steppers apply the requests between steps. A request that joins nodes draws the new ends
with weights from `toward`. This is a module-level function of the namespace of a candidate node, such as `degree`
above, which returns `neighbors(1)`.

Trajectories hold the values of absent members as NaN, and `trajectory.get_network(frame)` returns the nodes and edges
present at a frame. Rerun draws the nodes present, and the edges at every frame where they change.

New nodes can also attach by their distance to the others. Here every new node draws an angle and links to the nodes
whose angle lies within 0.1 of its own.

```python
import networkx as nx
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import UpdateLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

space = NetworkSpace(nx.empty_graph(80))
nodes = Element('nodes', values={'angle': np.linspace(0.0, 6.0, 80)}, space=space)
links = Element('links', space=space, on='edges')
request = {
    'values': (('angle', lambda rng: rng.uniform(0.0, 6.0)),),
    'toward': lambda node: where(abs(node.angle - node.source.angle) <= 0.1, 1, 0),
}
growth = Interaction('growth', laws=[UpdateLaw(None, 1, request='add-node', request_params=request)])
system = System(elements=[nodes, links], interactions=[growth], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=50)
network = trajectory.get_network(-1)
placed = trajectory.get_values('nodes.angle')[-1]
network.sources.size, bool((abs(placed[network.sources] - placed[network.targets]) <= 0.1).all())
```

After 50 steps the network holds 50 edges, and every one of them joins two nodes whose angles differ by at most 0.1.

- The weight `toward` reads the node a new edge starts from as `node.source`, beside the candidate. That node is the new
  node of `'add-node'`, with the values it drew, the adding node of `'add-edge'`, and the kept end of `'rewire'`.
- A weight written in the laws of an interaction reads the parameters of that interaction as `s.<name>`, such as
  `laws=lambda s: [UpdateLaw(None, 1, request='add-node', request_params={'toward': lambda node: neighbors(1) +
  s.offset})]` with `params={'offset': 1.0}`, so `set_params(growth__offset=2.0)` moves the weight.
- An `'add-edge'` request fired for an edge starts its new edge at the end `keep` names, as `'rewire'` keeps it, so a
  link of a ring adds a shortcut from its lattice end.
- `mark` names a variable of the member or edge a request fires for, which is set to 1 when it fires. A law that
  fires while the mark is 0 fires once, as each ring edge of the Newman-Watts graph in the gallery script of
  [random graph ensembles][ensembles] adds at most one shortcut.
- An interaction without roles fires its requests once per step, and an interaction with a role once for every member
  it binds, with the probability its law gives that member.
- Where fewer candidates have a positive weight than the edges to draw, the new ends are drawn uniformly.

The gallery networks of [popularity and similarity][popularity] and of [urban scaling][urban] grow by the hyperbolic
distance. The second adds internal links at a fixed rate per resident, and the exponent of its meetings rises with that
rate. It is near 1 without internal links, and near the 1.15 that Ribeiro and Netto (2024) review at the rate 0.002 over
sizes from 100 to 800.

A network can also grow by hyperedges. Here a network grows by triangles from one triangle, and every new node forms a
triangle with the two ends of an existing edge.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import UpdateLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

space = NetworkSpace(nx.complete_graph(3), hyperedges=[[0, 1, 2]])
elements = [
    Element('nodes', space=space),
    Element('links', space=space, on='edges'),
    Element('triangles', space=space, on='hyperedges'),
]
growth = Interaction('growth', laws=[UpdateLaw(None, 1, request='add-node', request_params={'hyperedge': 3})])
trajectory = (
    System(elements=elements, interactions=[growth], space=space, random_state=0).prepare().simulate(horizon=20)
)
trajectory.get_network(-1).hyperedges.shape, trajectory.get_network(-1).sources.size
```

After 20 steps the network holds 21 triangles of 3 members and 43 edges, the first triangle and its 3 edges plus 20
triangles with 2 new edges each.

`UpdateLaw(None, 1, request='add-node', request_params={'hyperedge': k})` makes every new node form a hyperedge of `k`
members with `k
- 1` existing nodes, and join each of them by an edge.

- The first two members are the ends of an edge drawn uniformly, the others are drawn by `toward`, and the new node is
  the last member. So an edge joins the first two members of every hyperedge.
- The hyperedges are the members of the element on the hyperedges, `Element(label, space=space, on='hyperedges')`.
  The initial hyperedges and the new ones have one size.
- Interactions along hyperedges read the hyperedges present at every step, and
  `trajectory.get_network(frame).hyperedges` holds the members of those present at a frame.

Hyperedges also come and go on their own, and hyperedges of several sizes share one group. Here nodes form random
triangles that dissolve, and new nodes join hyperedges of two to four members.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import UpdateLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

space = NetworkSpace(nx.empty_graph(10))
elements = [
    Element('nodes', space=space),
    Element('links', space=space, on='edges'),
    Element('groups', space=space, on='hyperedges'),
]
form = {'hyperedge': 3}
interactions = [
    Interaction(
        'form',
        roles={'target': 'nodes'},
        laws=lambda s: [UpdateLaw(None, 0.1, request='add-hyperedge', request_params=form)],
    ),
    Interaction(
        'dissolve', roles={'target': 'groups'}, laws=lambda s: [UpdateLaw(None, 0.2, request='remove-hyperedge')]
    ),
    *(
        Interaction(
            f'join_{size}',
            laws=[UpdateLaw(None, 1, request='add-node', request_params={'hyperedge': size, 'edges': 0})],
        )
        for size in (2, 3, 4)
    ),
]
system = System(elements=elements, interactions=interactions, space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=10)
trajectory.get_network(-1).hyperedges[:3].tolist()
```

The first three hyperedges at the end are `[[16, 28, -1, -1], [18, 19, -1, -1], [13, 37, -1, -1]]`, three pairs,
with -1 in the unused places.

- `'add-hyperedge'` runs for every node, which forms a hyperedge of
  size `hyperedge` with nodes drawn by `toward` and is its last member.
- `'remove-hyperedge'` runs for every hyperedge of the element on the hyperedges that the role binds.
- An element on the hyperedges holds hyperedges of every size. Its rows hold as many members as the largest
  hyperedge, and a smaller hyperedge fills its last ones with -1, as `trajectory.get_network(frame).hyperedges` shows.
- With `edges=0` or `independent=True`, a new node with a hyperedge draws every other member by `toward`, and joins
  them by no edge of its own.

A new node can also join a random number of nodes. With `independent=True`, every candidate becomes a new end on its own
with the probability `toward`, and on a directed layer `direction` sends the new edges `'out'` of the node, `'in'` to
it, or `'both'` ways, each way drawn apart. The gallery script of [catalysis among goods][tap] grows goods whose
production functions are hyperedges of every size up to the number of parents, with catalysis edges both ways, and
`autocatalytic_sets` finds the largest autocatalytic set of its production functions.

### Choices, closures, contractions, and copies

This section chooses a new edge among candidates and applies the other requests that run for a node. In explosive
percolation, each step draws two candidate edges and adds the one whose product of the sizes of the components it
joins is smaller, which delays the giant component. Here 400 edges join 500 nodes.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import components
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def product(node):
    return node.cluster_size * node.source.cluster_size


space = NetworkSpace(nx.empty_graph(500))
nodes = Element('nodes', values={'cluster_size': 1.0}, space=space)
links = Element('links', space=space, on='edges')
size = Interaction(
    'size',
    roles={'target': 'nodes'},
    laws=lambda s: [DynamicLaw(target=s.target.cluster_size, update=components(1, kind='size'))],
)
linking = Interaction(
    'linking', laws=[UpdateLaw(None, 1, request='add-edge', request_params={'candidates': 2, 'score': product})]
)
system = System(elements=[nodes, links], interactions=[size, linking], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=400)
largest = int(trajectory.get_values('nodes.cluster_size')[-1].max())
largest < 100
```

The largest cluster holds fewer than 100 nodes, 33 in this run. With 400 random edges the mean degree would be 1.6,
above the threshold of 1 where a giant component of random graphs appears.

- `candidates` draws that many candidate ends for every new edge of `'add-edge'`, and `score`, a function of the
  namespace of a candidate end that reads the other end as `node.source`, picks the candidate of the smallest score.
  A negated score picks the largest.
- Without a target, `'add-edge'` runs once per step, and every candidate joins two distinct nodes not yet joined,
  drawn uniformly. With one candidate the edges form an Erdős-Rényi graph.

Further requests run for a node.

- `'close-triangle'` joins two neighbours of the node that are not yet joined, drawn uniformly among such pairs. A node
  without such a pair joins `edges` nodes by `toward` instead, as `'add-edge'` does, and `edges=0` turns this off.
- `'contract-edge'` draws a neighbour by `toward` and merges it into the node, which keeps the union of their links on
  every layer, without loops or repeated links. The neighbour leaves with its hyperedges.
- `'duplicate-node'` adds a copy of the node with its values, overridden by `values`. The copy inherits each link with
  probability `inherit` and joins the node with probability `parent`, and joins further ends like a new node, among
  the nodes joined to neither.
- `'replace-node'` removes the node and adds a new one in one request, so a replacement fired with a probability
  removes and adds together.

With `one=True`, a request runs at every step for one member drawn uniformly among the members present, node, edge, or
hyperedge, and fires with the probability of its law there. The member is drawn when the request applies, after the
requests before it, so a deletion followed by a duplication never duplicates the deleted node. A jump law cannot take
it, since a jump channel already belongs to one member. Here a network of fixed size closes triangles and replaces
nodes.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import UpdateLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

one = {'one': True}
closure = lambda s: [UpdateLaw(None, 1, request='close-triangle', request_params=one)]
turnover = lambda s: [UpdateLaw(None, 0.2, request='replace-node', request_params=one)]
space = NetworkSpace(nx.gnm_random_graph(50, 50, seed=0))
interactions = [
    Interaction('closure', roles={'target': 'nodes'}, laws=closure),
    Interaction('turnover', roles={'target': 'nodes'}, laws=turnover),
]
elements = [Element('nodes', space=space), Element('links', space=space, on='edges')]
system = System(elements=elements, interactions=interactions, space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=500)
len(trajectory.get_network(-1).nodes)
```

After 500 steps the network still holds 50 nodes, because each replacement removes one node and adds one.

The gallery scripts of [explosive percolation][explosive], of the [acquaintance network of Davidsen, Ebel, and
Bornholdt][davidsen], of [node merging][merging], and of [duplication and deletion][duplication] build on these
requests.

## Sets of members on the nodes

This section gives every node a collection that grows during the run, such as the balls of an urn, and lets the
neighbours read it. The members of a variable agent group placed on the nodes are the collection of each node.

- `agent.get_agents_here(group)` reads the collection of the node of an agent,
- `agent.get_neighbors(group=group)` reads the collections of the nodes around it, without the agents of other groups,
- `agent.create(group)` adds a member to the collection of its node, and `remove` takes one out.

The gallery script of [interacting urns][urns] places an urn with triggering on every node of a network, with one
ball agent per colour and its multiplicity, and every urn draws from its own balls and from the colours of the urns
around it. [Agent-based systems](agent_based_systems.md) describes the rules and phases that act on such collections.

[triadic]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_spatial_triadic_percolation.py
[motter-lai]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_motter_lai_overload.py
[ensembles]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_random_graph_ensembles.py
[popularity]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_popularity_similarity_network.py
[urban]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/organizations/plot_urban_scaling_interactions.py
[tap]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/innovation/plot_tap_catalysis.py
[explosive]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_explosive_percolation.py
[davidsen]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_davidsen_ebel_bornholdt.py
[merging]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_node_merging.py
[duplication]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_duplication_deletion.py
[urns]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/innovation/plot_interacting_urns_network.py
