# Networks

A network suits a model where who meets whom matters more than where each member stands. A
[`NetworkSpace`](../core_components/spaces.md#networkspace) holds a NetworkX graph. Its nodes carry the members of
groups on its sites, and its edges carry the members of groups on its edges. The karate club of Zachary is a social
network of 34 members, and its prepared space lists the sources and targets of its edges.

```python
import networkx as nx

from skcomplex.components.spaces import NetworkSpace

space = NetworkSpace(nx.karate_club_graph()).prepare()
space.edges_[None][0][:5].tolist(), space.edges_[None][1][:5].tolist()
```

The first five edges join member 0 to the members 1 to 5, so the sources read `[0, 0, 0, 0, 0]` and the targets
`[1, 2, 3, 4, 5]`.

The states and the structure of a network can change together. Interactions read and change the states of edges, laws
reduce over the neighbours of a node and over its shortest paths, and jumps add and remove nodes, edges, and
hyperedges.

## Generators and layers

A `NetworkSpace` takes any NetworkX graph, so the generators of NetworkX build it, such as `nx.erdos_renyi_graph`,
`nx.watts_strogatz_graph`, or `nx.barabasi_albert_graph`. A generator takes a seed, so a network drawn for an
experiment is reproducible. Two small-world graphs of Watts and Strogatz drawn with the same seed are equal.

```python
import networkx as nx

from skcomplex.components.spaces import NetworkSpace

first = NetworkSpace(nx.watts_strogatz_graph(100, 6, 0.1, seed=7))
second = NetworkSpace(nx.watts_strogatz_graph(100, 6, 0.1, seed=7))
sorted(first.graph.edges) == sorted(second.graph.edges)
```

The two graphs have the same edges.

A layer names a second relation over the same nodes, such as the
colleagues at work beside the contacts at home. Here four people form a path at home and all meet at work.

```python continuation
space = NetworkSpace(nx.path_graph(4), layers={'work': nx.complete_graph(4)}).prepare()
list(space.graphs_), [item.tolist() for item in space.edges_['work']]
```

The prepared space holds the graphs of the layers `None` and `'work'`. The work layer has all six edges of four nodes,
from `[0, 0, 0, 1, 1, 2]` to `[1, 2, 3, 2, 3, 3]`.

Preparing a network turns every layer into arrays, keyed by its label, with `None` for the graph itself. The fitted
attribute `graphs_` holds the graph of each layer, `edges_` the source and target of every edge, and `adjacency_` the
neighbours of every node in compressed sparse row form. Node positions in the node attribute `pos`, as
`nx.random_geometric_graph` sets them, become `positions_`.

## Interactions over edges

An edge can hold values of its own, such as the weight of a synapse, and a law can change them from the values at both
ends. An [`Element`](../core_components/elements.md#element) whose space is `space.get_cells('edges')`, the view of
the edges of a network, holds one member per edge. An [`Interaction`](../core_components/interactions.md#interaction)
on the same view runs its laws once per edge. In the Hebbian rule, the weight of a synapse
grows with the product of the activities at its two ends. Here the first three neurons of a ring of six are active.

```python
import networkx as nx
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


class Hebbian(Interaction):
    def __init__(self, label, *, space=None, eta=1.0):
        super().__init__(label, space=space)
        self.eta = eta

    def _prepare(self, s):
        super()._prepare(s)
        source, target = s.get_value('neurons.a', at='source'), s.get_value('neurons.a', at='target')
        weight = s.get_value('synapses.w', at='edge')
        self.laws_ = [DynamicLaw(target=weight.diff(s.get_value('time')), rate=s.get_value('eta') * source * target)]


space = NetworkSpace(nx.cycle_graph(6))
neurons = Element('neurons', constants={'a': [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]}, space=space)
synapses = Element('synapses', states={'w': 0.1}, space=space.get_cells('edges'))
hebb = Hebbian('hebb', space=space.get_cells('edges'))
system = System(components=[neurons, synapses, hebb]).prepare()
trajectory = system.simulate(horizon=np.arange(3) * 0.5)
np.round(trajectory.get_values('synapses.w')[-1], 3).tolist()
```

The two synapses that join active neurons, the first and the third edge, grow from 0.1 to 1.1 in one unit of time. The
other four stay at 0.1.

- The laws read the members at both ends with `at='source'` and `at='target'`, and the member of the edge with
  `at='edge'`.
- Rate, noise, and jump laws may target any of the three, and update laws the edge member.
- To run over the edges of one layer, name it in the view, such as `space.get_cells('edges', layer='work')`.

## Hypergraphs and laws per hyperedge

Some interactions couple more than two nodes at once, such as three oscillators that pull on each other only as a
triad. A hyperedge is a set of nodes that interact together, and a hypergraph is a set of hyperedges.
`NetworkSpace(graph, hyperedges=...)` takes them as sequences of at least two nodes, as an XGI `Hypergraph`, or as an
XGI `SimplicialComplex`, whose faces of at least two nodes are its hyperedges.

An [`Interaction`](../core_components/interactions.md#interaction) on the view `space.get_cells('hyperedges', size=3)`
runs its laws once per hyperedge of three members, and on `space.get_cells('hyperedges')` once per hyperedge of every
size. Here five phase oscillators on a complete graph pull on each
other through the three-body term $K \sin(\theta_j + \theta_k - 2 \theta_i)$ over all triangles. The `problem` of a
trajectory is the compiled system. Its `drift` gives the rates of every state at a time, a state, and constants, and
`problem.states.read` picks the rates of one state.

```python
import itertools

import networkx as nx
import numpy as np
import xgi
from sage.all__sagemath_symbolics import sin

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


class Triads(Interaction):
    def __init__(self, label, *, space=None, K=1.0):
        super().__init__(label, space=space)
        self.K = K

    def _prepare(self, s):
        super()._prepare(s)
        theta = s.get_value('phases.theta', at='member')
        first, second = s.get_value('phases.theta', at='others')
        rate = s.get_value('K') * sin(first + second - 2 * theta)
        self.laws_ = [DynamicLaw(target=theta.diff(s.get_value('time')), rate=rate)]


triangles = xgi.Hypergraph([list(nodes) for nodes in itertools.combinations(range(5), 3)])
space = NetworkSpace(nx.complete_graph(5), hyperedges=triangles)
phases = Element('phases', states={'theta': np.linspace(0, 1, 5)}, space=space)
system = System(components=[phases, Triads('triads', space=space.get_cells('hyperedges', size=3))]).prepare()
problem = system.simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
len(space.prepare().hyperedges_), np.round(problem.states.read(drift, 'phases.theta'), 3).tolist()
```

The space holds 10 triangles, all sets of three of five nodes. The rates of the phases are `[5.403, 3.199, 0.0, -3.199,
-5.403]`, so the oscillators at the ends move toward the middle one and the phases draw together.

The members of an XGI hyperedge follow the order of the nodes of the graph. The prepared space holds `hyperedges_`, the
node indices of every hyperedge, `incidence_`, the sparse incidence matrix of nodes and hyperedges, and `memberships_`,
the hyperedges around every node. The laws of an interaction on hyperedges read the focal member with `at='member'`,
the other members in hyperedge order with `at='others'`, and all members with `at='members'`, which `reduction`
reduces with `over=s.get_value('phases', at='members')`.

A law of the focal member runs once per member of every hyperedge and adds into that member. The compiler builds one
gather table per size of hyperedge, so the laws run as gathers and scatter-adds on the NumPy and Numba backends. The
blocks below read rates through `drift` as this one does.

An element on the hyperedges is read with `at='hyperedge'`, or else an element on the edges with `at='edge'`, the edge that joins
the first two members of the hyperedge. A law that targets either runs once per hyperedge. Hyperedges that share an edge
would set it several times, so a link that several nodes act on lists them all in one hyperedge. The gallery script of
[spatial triadic percolation][triadic] lists the negative and then the positive regulators of every link, whose numbers
the link holds, and pads the hyperedges to one size with members its law leaves out.

### Random groups and neighbourhoods

Members can meet in small groups that form anew at every step. An
[`Interaction`](../core_components/interactions.md#interaction) on the view
`CellSpace(kind='partition', params={'size': k})` splits the group into random groups of `k` members at every step, and
runs its laws once for every member of every group. In the majority rule of Galam, voters talk in random groups of three, and
every group adopts the opinion of its majority. Here each of 30 voters starts with opinion 1 with a probability of 0.7.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction, where
from skcomplex.components.spaces import CellSpace
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def majority(s):
    members = s.get_value('voters', at='members')
    share = reduction(s.get_value('voters.s', at='members'), kind='mean', over=members)
    return [DynamicLaw(target=s.get_value('voters.s', at='member'), update=where(share > 1 / 2, 1, 0))]


opinions = (np.random.default_rng(0).random(30) < 0.7).astype(float)
voters = Element('voters', states={'s': opinions}, constants={'n_members': 30})
galam = Interaction('galam', space=CellSpace(kind='partition', params={'size': 3}), laws=majority)
run = System(components=[voters, galam], random_state=0).prepare().simulate(horizon=5)
run.get_values('voters.s').mean(axis=1).round(2).tolist()
```

The share of opinion 1 rises from 0.67 to 0.7, 0.8, 0.9, and then 1.0, where it stays. The majority takes over.

The groups can also be fixed by the space. In the public goods game, each player in a group pays 1 to cooperate, and
the group shares the total multiplied by a factor. On the view `lattice.get_cells('neighborhoods')`, every player of a lattice forms a
group with its four neighbours, contributes its strategy `s`, and sums its payoffs over the groups it belongs to.

```python continuation
def goods(s):
    members = s.get_value('players', at='members')
    share = 4.5 * reduction(s.get_value('players.s', at='members'), kind='mean', over=members)
    return [
        DynamicLaw(
            target=s.get_value('players.payoff', at='member'), update=share - s.get_value('players.s', at='member')
        )
    ]


strategies = (np.random.default_rng(1).random(100) < 0.5).astype(float)
lattice = LatticeSpace((10, 10), metric='manhattan')
players = Element('players', states={'payoff': 0.0}, constants={'s': strategies}, space=lattice)
game = Interaction('goods', space=lattice.get_cells('neighborhoods'), laws=goods)
run = System(components=[players, game]).prepare().simulate(horizon=1)
run.get_values('players.payoff')[-1][:5].round(2).tolist()
```

The first five players earn `[6.3, 9.9, 8.5, 14.4, 11.2]` after one round, the sums of the shares of the five groups
that hold each of them.

The laws of a group run on the same path as the laws per hyperedge, and the groups of a step are its hyperedges.

- The laws read one group at the positions `'member'`, the member they change, `'others'`, and `'members'`.
- An update law gives the value of the member in the next step, so the system runs in discrete time.
- A member takes the sum of the values of the groups that hold it. A member in no group keeps its value.
- The partition draws the groups again at every step from the random stream of the simulation, and
  `params={'size': 2}` draws pairs. Two runs with one seed draw the same groups, on the NumPy and the Numba
  backends alike.
- `'neighborhoods'` takes every member and the members around it in the space, fixed for the run.

### Coupling over the hyperedges of a member

One reduction can couple every member to the hyperedges around it. The reduction
`hyperedges(expression, kind='sum', size=None, weights=None, neighborhood=None)` of `skcomplex.components.laws.utils`
reduces an expression written for one hyperedge over the hyperedges around every member of a group on the nodes of a
network with hyperedges, as `neighbors` does for one neighbour. Here it repeats the three-body coupling of the
oscillators above, as one rate of a member.

```python
import itertools

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import sin

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges, reduction
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def triads(s):
    theta, others = s.get_value('oscillators.theta'), s.get_value('oscillators.others')
    return [
        DynamicLaw(
            target=theta.diff(s.get_value('time')),
            rate=hyperedges(sin(others[0].theta + others[1].theta - 2 * theta), size=3),
        )
    ]


triangles = [list(nodes) for nodes in itertools.combinations(range(5), 3)]
space = NetworkSpace(nx.complete_graph(5), hyperedges=triangles)
oscillators = Element('oscillators', states={'theta': np.linspace(0, 1, 5)}, space=space)
coupling = Interaction('triads', laws=triads)
problem = System(components=[oscillators, coupling]).prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
np.round(problem.states.read(drift, 'oscillators.theta'), 3).tolist()
```

The rates `[5.403, 3.199, 0.0, -3.199, -5.403]` equal those of the interaction along hyperedges above.

Inside the expression, the group read by path, `s.get_value('oscillators')`, is the reading member, its `others` hold
the other members of the hyperedge in its order, and its `members` hold all its members, which `reduction` reduces with
`over=s.get_value('oscillators.members')`.

An update law with the same reduction sets the next value of a state. In the SIS model an infected person infects
susceptible contacts and recovers to become susceptible again. Here five people meet in three groups of different
sizes, such as a household, a class, and a pair of friends, and `p` is the probability that a person is infected. At
every step a person catches the disease from each infected contact of each of its groups at the rate $\beta = 0.2$,
and recovers with the probability $\gamma = 0.1$.

$$p_i \leftarrow p_i + \beta (1 - p_i) \sum_{e \ni i} \sum_{j \in e, j \ne i} p_j - \gamma p_i$$

```python continuation
def sis(s):
    p, members = s.get_value('people.p'), s.get_value('people.members')
    contacts = hyperedges(reduction(members.p, over=members) - p)
    return [DynamicLaw(target=p, update=p + s.get_value('beta') * (1 - p) * contacts - s.get_value('gamma') * p)]


groups = NetworkSpace(nx.complete_graph(5), hyperedges=[[0, 1, 2], [1, 2, 3, 4], [0, 4]])
people = Element('people', states={'p': [1.0, 0.0, 0.0, 0.0, 0.0]}, space=groups)
spread = Interaction('sis', constants={'beta': 0.2, 'gamma': 0.1}, laws=sis)
run = System(components=[people, spread]).prepare().simulate(horizon=30)
run.get_values('people.p')[1].round(2).tolist(), run.get_values('people.p')[-1].round(2).tolist()
```

After one step the first person is still infected with probability 0.9, the three people who share a group with it
are infected with probability 0.2, and the fourth person, who shares none, is healthy. After 30 steps the disease is
endemic, and every person is infected with a probability between 0.84 and 0.9.

The reductions are those of `neighbors`. Without a size the expression reads the `members` of the group, and only the sum, the
mean, and the count run over hyperedges of several sizes.

### Hyperedges of current neighbours

In a continuous space the hyperedges of a member can come from its current neighbours, so they change as the members
move. With `neighborhood`, a neighbourhood of the space,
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
named after an axis of the space. The weight $(1 - \cos\phi) / 2$, where $\phi$ is the angle between the directions
to the two neighbours, is 1 when the neighbours sit on opposite sides and 0 when they sit on the same side.

```python
import numpy as np
from sage.all__sagemath_symbolics import sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def flank(s):
    member, others = s.get_value('gliders'), s.get_value('gliders.others')
    first, second = others[0].x - member.x, others[1].x - member.x
    cosine = first * second / sqrt((first * first) * (second * second))
    return (1 - cosine) / 2 * ((others[0].u - member.u) + (others[1].u - member.u)) / 2


def glide(s):
    alignment = hyperedges(flank(s), size=3, neighborhood=Neighborhood('radius', {'radius': 1.0}))
    return [
        DynamicLaw(target=s.get_value('gliders.x').diff(s.get_value('time')), rate=s.get_value('gliders.u')),
        DynamicLaw(target=s.get_value('gliders.u').diff(s.get_value('time')), rate=alignment),
    ]


plane = ContinuousSpace(extent=(10.0, 10.0))
x = np.array([[5.0, 5.0], [4.5, 5.0], [5.5, 5.0], [8.0, 8.0]])
u = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
gliders = Element('gliders', states={'x': x, 'u': u}, constants={'n_members': 4}, space=plane)
system = System(
    components=[gliders, Interaction('glide', laws=glide)])
problem = system.prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
problem.states.read(drift, 'gliders.u').round(3).tolist()
```

The first glider sits between the second and the third, so it gains `[1.0, 0.5]`, the mean of their relative
velocities. The second and the third have their neighbours on one side, and the last has none, so they gain nothing.

A member with $d$ neighbours forms $\binom{d}{k - 1}$ sets, so the cost grows as $N d^{k - 1}$ for $N$ members.
Hyperedges of four members at ten neighbours are 84 sets per member, so a neighbourhood of a few neighbours keeps the
cost low. The size is required, between 2 and 5. The NumPy and Numba backends run these reductions, and the Numba
backend reduces every set as it visits it, without storing the sets.

### Ordered phases of update laws

By default every update law of a step reads the states at the start of the step, so a payoff and an imitation that
reads it would need two steps. Phases order the laws within a step, so a later law reads what an earlier law of the
same step wrote. Here the public goods game of a lattice plays in the phase `play`. In the phase
`imitate`, a player whose payoff is below the mean payoff of its neighbours adopts the strategy of their majority.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors, reduction, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import IterationSolver
from skcomplex.systems import System


def play(s):
    return [
        DynamicLaw(
            target=s.get_value('players.payoff', at='member'),
            update=5.5
            * reduction(s.get_value('players.s', at='members'), kind='mean', over=s.get_value('players', at='members'))
            - s.get_value('players.s', at='member'),
            label='play',
        )
    ]


def imitate(s):
    player = s.get_value('players')
    behind = player.payoff < neighbors(player.other.payoff, kind='mean')
    majority = where(neighbors(player.other.s, kind='mean') > 0.5, 1, 0)
    return [DynamicLaw(target=player.s, update=where(behind, majority, player.s), label='imitate')]


strategies = (np.random.default_rng(0).random(400) < 0.5).astype(float)
lattice = LatticeSpace((20, 20), metric='manhattan')
players = Element('players', states={'s': strategies, 'payoff': 0.0}, space=lattice)
interactions = [
    Interaction('play', space=lattice.get_cells('neighborhoods'), laws=play),
    Interaction('imitation', laws=imitate),
]
solver = IterationSolver(phases={'play': {'laws': ['play']}, 'imitate': {'laws': ['imitate']}})
system = System(components=[players, *interactions], solver=solver, random_state=0)
run = system.prepare().simulate(horizon=30)
round(float(run.get_values('players.s')[0].mean()), 2), round(float(run.get_values('players.s')[-1].mean()), 2)
```

The share of cooperators falls from 0.46 to 0.04 over 30 steps.

- The `phases` of the solver name each phase and list the labels of its laws, such as `{'play': {'laws': ['play']}}`,
  and the [`label`](../core_components/laws.md#dynamiclaw) of a law is the name its phase lists.
- The phases run one after the other within a step, in the order the solver lists them, on the NumPy and Numba
  backends. Each reads the states the phases before it set.
- Laws no phase lists run in the default phase, before the others.
- The draws of a step are made once, before the first phase.

## Reductions over neighbourhoods

A law can sum, average, or count a quantity over the neighbours of every member, weighted by the state of the edge
between them. `neighbors(expression, kind=..., neighborhood=..., weights=...)` reduces an expression written for one
neighbour, through the path `<group>.other`, over the neighbours of every member. Here water seeps between three ponds
joined in a path, whose second channel lets it through ten times faster than the first, and the interaction is a class
of its own derived from [`Interaction`](../core_components/interactions.md#interaction).

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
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
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.nodes}.u').diff(s.get_value('time')),
                rate=neighbors(
                    s.get_value(f'{self.nodes}.other').u - s.get_value(f'{self.nodes}.u'),
                    weights=s.get_value(f'{self.links}.w'),
                ),
            )
        ]


space = NetworkSpace(nx.path_graph(3))
nodes = Element('nodes', states={'u': [0.0, 1.0, 4.0]}, space=space)
links = Element('links', constants={'w': [1.0, 10.0]}, space=space.get_cells('edges'))
system = System(components=[nodes, links, BondExchange('seepage')])
problem = system.prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
problem.states.read(drift, 'nodes.u').tolist()
```

The rates are `[1.0, 29.0, -30.0]`. The middle node gains 1 times its difference of minus 1 to the left and 10 times its
difference of 3 to the right, so 29.

The neighbours come from the space.

- On a network they are the neighbours of the graph by default, or those of a layer with
  [`Neighborhood('adjacency', {'layer': label})`](../core_components/spaces.md#neighborhood).
- On a lattice they are the neighbourhood of the lattice.
- In a continuous space they are `Neighborhood('radius', {'radius': r})` with an optional `angle` for a cone,
  `Neighborhood('nearest', {'k': k})`, or [`Neighborhood('delaunay')`](../core_components/spaces.md#neighborhood). The
  last joins the members that share an edge of the Delaunay triangulation of the positions, such as cells joined by
  springs. The NumPy backend computes it again every step and across periodic boundaries.

The reductions are `'sum'`, `'mean'`, `'count'`, `'max'`, `'min'`, and `'normalized-mean'`. A weight may read the state
of the edge group of the layer through a role of an interaction, as the weight of the edge that joins the member to its
neighbour. The Kuramoto coupling on a network is
`DynamicLaw(target=theta.diff(t), rate=omega + K * neighbors(sin(other.theta - theta), kind='mean'))`, with
`theta = s.get_value('nodes.theta')` and `other = s.get_value('nodes.other')`.

### Connected components of a network

A connected component is a set of members that links join, directly or through others, such as a cluster of percolation
or the giant component of an epidemic. Here the six sites of a path are occupied except the fourth, and every site reads
the size of its cluster of occupied sites.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import components, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def clusters(s):
    site = s.get_value('sites')
    both = where(site.occupied > 0, 1, 0) * where(site.other.occupied > 0, 1, 0)
    return [DynamicLaw(target=site.occupied, rate=components(both, kind='size'))]


occupied = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
sites = Element('sites', states={'occupied': occupied}, space=NetworkSpace(nx.path_graph(6)))
system = System(
    components=[sites, Interaction('clusters', laws=clusters)])
problem = system.prepare().simulate(horizon=0.0).problem
drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
problem.states.read(drift, 'sites.occupied').tolist()
```

The sizes are `[3.0, 3.0, 3.0, 1.0, 2.0, 2.0]`. The first three sites form one cluster and the last two another, and
the empty site is a component of its own.

`components(active, kind='label', neighborhood=None)` reduces over the connected components of the active links between
the members of a group. The links are the pairs of neighbours of the neighbourhood, the graph of the network by default.
The expression `active` is written for one link, as in `neighbors`. It reads `<group>.other`, `<group>`, and the edge
group of a role, so a condition on both ends gives site percolation and an edge weight gives bond percolation.

| Kind | What it gives every member |
| --- | --- |
| `'label'` | The smallest member of its component |
| `'size'` | The size of its component |
| `'largest'` | The size of the largest component |
| `'giant'` | 1 in the largest component, 0 elsewhere |

The NumPy backend runs the `connected_components` of SciPy on the active links, and the Numba backend a union-find.

### Contact clusters

Points that touch form clusters too, such as grains in a powder or discs in continuum percolation. The analysis
`clusters(points, kind=..., radius=...)` reads the positions of points, joins those closer than twice the radius, and
measures their clusters. A cluster spans along `axis` when it holds points within the radius of both faces of the
space.

```python
from skcomplex.analysis import clusters

clusters([[0, 0], [1, 0], [5, 5]], kind='sizes', radius=0.6).sizes.tolist()
```

The first two points lie one apart, less than twice the radius 0.6, so they form a cluster of size 2. The third point
stands alone.

### Shortest paths of a network

A law can read a quantity of the shortest paths on the network as it is now, such as the load of a node, the number of
shortest paths through it. In the cascade of Motter and Lai (2002), every node has a capacity a little above its
initial load, and a node fails once its load exceeds it. A jump of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) that brings `node(s.get_value('nodes'))` to 0 removes such a node with the
probability it gives, here 1 for an overloaded node and 0 for the others. Here the node of the largest load on a
scale-free graph of 100 nodes fails first, with a capacity of -1.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import node, shortest_paths, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def overload(s):
    failure = where(shortest_paths(1) > s.get_value('nodes.capacity'), 1, 0)
    return [DynamicLaw(jumps={'fail': {'probability': failure, 'change': {node(s.get_value('nodes')): -1}}})]


graph = nx.barabasi_albert_graph(100, 2, seed=0)
loads = nx.betweenness_centrality(graph, normalized=False)
capacity = [1.2 * loads[node] for node in graph.nodes]
capacity[max(loads, key=loads.get)] = -1.0
space = NetworkSpace(graph)
nodes = Element('nodes', states={'capacity': capacity}, space=space)
links = Element('links', space=space.get_cells('edges'))
cascade = Interaction('overload', laws=overload)
trajectory = System(components=[nodes, links, cascade], space=space).prepare().simulate(horizon=10)
[len(trajectory.get_network(frame).nodes) for frame in range(4)]
```

The network keeps 100 nodes at the start, 99 after the first failure, and 36 after the cascade that follows, where it
stays.

`shortest_paths(active, kind='betweenness', neighborhood=None)` reduces over the shortest paths of the active links
between the members of a group, read without direction, with the links and the activity of `components`. The kind
`'betweenness'` gives the number of shortest paths between other members through every member, as
`networkx.betweenness_centrality(graph, normalized=False)` does, and `'closeness'` the closeness of every member, as
`networkx.closeness_centrality(graph)` does.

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

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import node
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

nodes = Element('nodes', states={'a': [1.0, 0, 0, 0, 0, 0, 0]}, space=NetworkSpace(nx.star_graph(6)))
death = Interaction(
    'death',
    laws=lambda s: [
        DynamicLaw(jumps={'die': {'probability': s.get_value('nodes.a'), 'change': {node(s.get_value('nodes')): -1}}})
    ],
)
network = System(components=[nodes, death]).prepare().simulate(horizon=1).get_network(-1)
network.nodes.size, network.sources.size
```

The network keeps the six leaves and no edge. In an interaction along edges, `{edge(source, target): -1}` removes
the edge the law runs on, and `frequency` in place of `probability` fires the jump at a rate in continuous time.

### New nodes and edges

An interaction on the view `space.get_cells('pairs')` runs its jumps once for every node `i` of the group its laws
read at `at='i'`, and each jump that adds 1 or more to an edge from `i` to `j` joins `i` to that many nodes `j`. The
engine draws each `j` among the nodes not yet joined to `i`, with the probability of its `weight`. A law that reads a
group at `at='created'` makes the jump create a node of that group, whose `reset` sets its start values, and an edge
from `created` to `j` joins the new node. Below, `i`, `j`, `k`, `created`, `source`, and `target` stand for the node
read at that position, such as `s.get_value('nodes', at='j')`. Here a node arrives at every step and joins two nodes drawn by their degree, the growth of Barabási and
Albert.

```python
import networkx as nx
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def arrive(s):
    new, drawn = s.get_value('nodes', at='created'), s.get_value('nodes', at='j')
    jump = {'probability': 1, 'change': {edge(new, drawn): 2}, 'weight': drawn.degree, 'reset': {new.age: 0}}
    return [DynamicLaw(jumps={'arrive': jump})]


space = NetworkSpace(nx.complete_graph(3))
nodes, links = Element('nodes', states={'age': 0.0}, space=space), Element('links', space=space.get_cells('edges'))
growth = Interaction('growth', space=space.get_cells('pairs'), laws=arrive)
system = System(components=[nodes, links, growth], space=space, random_state=1)
network = system.prepare().simulate(horizon=np.arange(5) * 50.0).get_network(-1)
network.nodes.size, network.sources.size
```

The network ends with 203 nodes and 403 edges. `j.degree` reads the degree of a candidate at the step it is drawn,
so a node created at one step is drawn by the next.

### Rewiring edges

An interaction along edges rewires them. Its jump `{edge(source, target): -1, edge(source, j): 1}` moves the
target end of an edge to a node `j` drawn by its `weight`. Here every edge of a ring of 20 nodes, each joined to its
four nearest nodes, moves its far end to a random node with the probability 0.2, as in the small world of Watts and
Strogatz.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def rewire(s):
    jump = {
        'probability': 0.2,
        'change': {
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target')): -1,
            edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='j')): 1,
        },
        'weight': 1,
    }
    return [DynamicLaw(jumps={'rewire': jump})]


ring = nx.watts_strogatz_graph(20, 4, 0.0)
space = NetworkSpace(ring)
nodes, links = Element('nodes', space=space), Element('links', space=space.get_cells('edges'))
rewiring = Interaction('rewiring', space=space.get_cells('edges'), laws=rewire)
system = System(components=[nodes, links, rewiring], space=space, random_state=0)
network = system.prepare().simulate(horizon=1).get_network(-1)
moved = {tuple(sorted(pair)) for pair in zip(network.sources.tolist(), network.targets.tolist())}
network.sources.size, len(moved - {tuple(sorted(pair)) for pair in ring.edges})
```

The ring keeps its 40 edges, and 7 of them now join nodes that were not joined before.

### Closing triangles

`paths(i, j)` counts the paths of length two from `i` to `j`, so a weight `paths(i, j)` joins friends of
friends and closes triangles. In the growth of Holme and Kim, a new node joins one node drawn by its degree, and a
second jump joins it to a neighbour of that node.

```python continuation
from skcomplex.components.laws.utils import paths


def arrive(s):
    new, drawn = s.get_value('nodes', at='created'), s.get_value('nodes', at='j')
    first = {'probability': 1, 'change': {edge(new, drawn): 1}, 'weight': drawn.degree, 'reset': {new.age: 0}}
    close = {'probability': 1, 'change': {edge(new, drawn): 1}, 'weight': paths(new, drawn)}
    return [DynamicLaw(jumps={'arrive': first, 'close': close})]


space = NetworkSpace(nx.complete_graph(3))
nodes, links = Element('nodes', states={'age': 0.0}, space=space), Element('links', space=space.get_cells('edges'))
growth = Interaction('growth', space=space.get_cells('pairs'), laws=arrive)
system = System(components=[nodes, links, growth], space=space, random_state=0)
network = system.prepare().simulate(horizon=200).get_network(-1)
graph = nx.Graph(list(zip(network.sources.tolist(), network.targets.tolist())))
graph.number_of_nodes(), graph.number_of_edges(), round(nx.average_clustering(graph), 2)
```

The network grows to 203 nodes and 403 edges, as many as the growth of Barabási and Albert above, but its clustering
coefficient is 0.74, against 0.06 for that network.

### Start values of new members

The `reset` of a jump sets the start values of a member it creates, and it may read the node the jump fires for. Here
a population starts from one founder. At every step one node drawn uniformly, `fire: 'one'`, has a child that inherits
its trait with a mutation drawn from a normal distribution of scale 0.1, and the child joins a random node.

```python continuation
import numpy as np

from skcomplex.components.laws.utils import draw


def offspring(s):
    mutated = s.get_value('nodes.trait', at='i') + draw('mutation', 'norm', scale=0.1)
    jump = {
        'probability': 1,
        'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
        'weight': 1,
        'fire': 'one',
        'reset': {s.get_value('nodes.trait', at='created'): mutated},
    }
    return [DynamicLaw(jumps={'birth': jump})]


space = NetworkSpace(nx.empty_graph(1))
nodes, links = Element('nodes', states={'trait': 0.0}, space=space), Element('links', space=space.get_cells('edges'))
birth = Interaction('birth', space=space.get_cells('pairs'), laws=offspring)
system = System(components=[nodes, links, birth], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=30)
traits = trajectory.get_values('nodes.trait')[-1]
traits = traits[~np.isnan(traits)]
traits.size, trajectory.get_network(-1).sources.size, round(float(traits.std()), 3)
```

After 30 steps the population holds 31 nodes joined by 30 edges, and the traits have spread to a standard deviation of
0.191.

A `reset` that sets a value of a bound member to 1, such as `{edge.added: 1}`, marks the member when the jump fires,
so a law that reads the mark fires once. Each ring edge of the Newman-Watts graph in the gallery script of
[random graph ensembles][ensembles] adds at most one shortcut this way. The role `created` bound to the edges sets the
start values of a new edge.

## Networks that change

A network grows without any extra argument. When a jump changes a count of nodes or edges, the elements on the nodes
and edges become variable, and the engine enlarges their arrays as a Python list grows. The NumPy and Numba backends
run them with fixed array shapes between enlargements and mark the members present as active. Laws leave the free rows
unchanged, reductions read the members present, and neighbourhoods and interactions over neighbours read the edges
present.

The iteration and Gillespie steppers apply the jumps that change the network between steps. Trajectories hold the
values of absent members as NaN, and `trajectory.get_network(frame)` returns the nodes and edges present at a frame.
Rerun draws the nodes present, and the edges at every frame where they change.

New nodes can also attach by their distance to the others. Here every new node draws an angle and links to a node
whose angle lies within 0.1 of its own.

```python
import networkx as nx
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, edge, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def arrive(s):
    new, drawn = s.get_value('nodes', at='created'), s.get_value('nodes', at='j')
    near = where(abs(drawn.angle - new.angle) <= 0.1, 1, 0)
    reset = {new.angle: draw('angle', 'uniform', loc=0.0, scale=6.0)}
    jump = {'probability': 1, 'change': {edge(new, drawn): 1}, 'weight': near, 'reset': reset}
    return [DynamicLaw(jumps={'arrive': jump})]


space = NetworkSpace(nx.empty_graph(80))
nodes = Element('nodes', states={'angle': np.linspace(0.0, 6.0, 80)}, space=space)
links = Element('links', space=space.get_cells('edges'))
growth = Interaction('growth', space=space.get_cells('pairs'), laws=arrive)
system = System(components=[nodes, links, growth], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=50)
network = trajectory.get_network(-1)
placed = trajectory.get_values('nodes.angle')[-1]
network.sources.size, bool((abs(placed[network.sources] - placed[network.targets]) <= 0.1).all())
```

After 50 steps the network holds 50 edges, and every one of them joins two nodes whose angles differ by at most 0.1.

- The `weight` reads the candidate as `j` and the node a new edge starts from as `i`, or as `created` for a new
  node with the values its `reset` drew. With `j.other`, inside `neighbors`, it reads the neighbours of the
  candidate, such as `neighbors(j.other.age)`.
- A weight reads the constants of its interaction by path, such as `'weight': j.degree + s.get_value('offset')` with
  `constants={'offset': 1.0}`, so `set_params(growth__offset=2.0)` moves the weight.
- An interaction that binds only the role `created` fires its jumps once per step, an interaction along pairs once
  for every node `i`, and an interaction with a role once for every member it binds, with the probability its jump
  gives that member.
- Where fewer candidates have a positive weight than the edges to draw, the new ends are drawn uniformly.

The gallery networks of [popularity and similarity][popularity] and of [urban scaling][urban] grow by the hyperbolic
distance. The second adds internal links at a fixed rate per resident, and the exponent of its meetings rises with that
rate. It is near 1 without internal links, and near the 1.15 that Ribeiro and Netto (2024) review at the rate 0.002 over
sizes from 100 to 800.

A network can also grow by hyperedges. Here a network grows by triangles from one triangle, and every new node forms a
triangle with the two ends of an existing edge.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, hyperedge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

space = NetworkSpace(nx.complete_graph(3), hyperedges=[[0, 1, 2]])
elements = [
    Element('nodes', space=space),
    Element('links', space=space.get_cells('edges')),
    Element('triangles', space=space.get_cells('hyperedges')),
]
ends = lambda s: (s.get_value('nodes', at='created'), s.get_value('nodes', at='j'))
glue = lambda s: {hyperedge(*ends(s), size=3): 1, edge(*ends(s)): 1}
arrive = lambda s: [DynamicLaw(jumps={'arrive': {'probability': 1, 'change': glue(s)}})]
growth = Interaction('growth', space=space.get_cells('pairs'), laws=arrive)
trajectory = (
    System(components=[*elements, growth], space=space, random_state=0).prepare().simulate(horizon=20)
)
trajectory.get_network(-1).hyperedges.shape, trajectory.get_network(-1).sources.size
```

After 20 steps the network holds 21 triangles of 3 members and 43 edges, the first triangle and its 3 edges plus 20
triangles with 2 new edges each.

`{hyperedge(created, j, size=k): 1, edge(created, j): 1}` makes every new node form a hyperedge of `k` members
with `k - 1` existing nodes, and join each of them by an edge. Without the edge, the new node forms the hyperedge
alone, with `k - 1` members all drawn by the `weight`, and adds no edge.

- With the edge, the first two members are the ends of an edge drawn uniformly, the others are drawn by the `weight`,
  and the new node is the last member. So an edge joins the first two members of every hyperedge.
- The hyperedges are the members of the element on the hyperedges, `Element(label, space=space.get_cells('hyperedges'))`.
- Interactions along hyperedges read the hyperedges present at every step, and
  `trajectory.get_network(frame).hyperedges` holds the members of those present at a frame.
- A node created into a hyperedge may join other nodes by edges of its own in the same change, and a weight may read
  the neighbours of the drawn end, such as `neighbors(j.other.age)`.

Hyperedges of several sizes share one group. Here nodes form random triangles, which dissolve with probability 0.2 at
every step, and new nodes join hyperedges of two to four members.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def form(s):
    return [
        DynamicLaw(
            jumps={
                'form': {
                    'probability': 0.1,
                    'change': {hyperedge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j'), size=3): 1},
                }
            }
        )
    ]


def join(size):
    change = lambda s: {hyperedge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j'), size=size): 1}
    return lambda s: [DynamicLaw(jumps={'join': {'probability': 1, 'change': change(s)}})]


space = NetworkSpace(nx.empty_graph(10))
elements = [
    Element('nodes', space=space),
    Element('links', space=space.get_cells('edges')),
    Element('groups', space=space.get_cells('hyperedges')),
]
dissolve = lambda s: [
    DynamicLaw(jumps={'dissolve': {'probability': 0.2, 'change': {hyperedge(s.get_value('groups')): -1}}})
]
interactions = [
    Interaction('form', space=space.get_cells('pairs'), laws=form),
    Interaction('dissolve', laws=dissolve),
    *(Interaction(f'join_{size}', space=space.get_cells('pairs'), laws=join(size)) for size in (2, 3, 4)),
]
system = System(components=[*elements, *interactions], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=10)
trajectory.get_network(-1).hyperedges[:3].tolist()
```

The first three hyperedges at the end are `[[16, 28, -1, -1], [18, 19, -1, -1], [13, 37, -1, -1]]`, three pairs, with
-1 in the unused places.

- `{hyperedge(i, j, size=3): 1}` along pairs runs for every node `i`, which forms a hyperedge of size 3 with
  nodes drawn by the `weight` and is its last member.
- `{hyperedge(target): -1}` runs for every hyperedge of the element on the hyperedges that the role binds, and
  removes it.
- An element on the hyperedges holds hyperedges of every size. Its rows hold as many members as the largest
  hyperedge, and a smaller hyperedge fills its last ones with -1, as `trajectory.get_network(frame).hyperedges` shows.

With `draw: 'each'`, a new node joins a random number of nodes, every candidate on its own with the probability of the
`weight`, as in a random graph. On a directed layer `edge(created, j)` sends a new edge out of the node, `edge(j,
created)` into it, and both together one each way, drawn apart. So `{hyperedge(created, j, size=3): 1,
edge(created, j): 1, edge(j, created): 1}` with `draw: 'each'` puts a new node into a hyperedge and joins it
both ways to nodes drawn on their own. The gallery script of [catalysis among goods][tap] grows goods whose production
functions are hyperedges of every size up to the number of parents, with catalysis edges both ways, and
`autocatalytic_sets` finds the largest autocatalytic set of its production functions.

### Choices, closures, contractions, and copies

A jump can choose a new edge among candidates. In explosive percolation, each step draws two candidate edges and adds
the one whose product of the sizes of the components it joins is smaller, which delays the giant component. Here 400
edges join 500 nodes.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import components, edge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def link(s):
    score = s.get_value('nodes.cluster_size', at='i') * s.get_value('nodes.cluster_size', at='j')
    jump = {
        'probability': 1,
        'change': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
        'fire': 'one',
        'candidates': 2,
        'score': score,
    }
    return [DynamicLaw(jumps={'link': jump})]


space = NetworkSpace(nx.empty_graph(500))
nodes = Element('nodes', states={'cluster_size': 1.0}, space=space)
links = Element('links', space=space.get_cells('edges'))
size = Interaction(
    'size',
    laws=lambda s: [DynamicLaw(target=s.get_value('nodes.cluster_size'), update=components(1, kind='size'))],
)
linking = Interaction('linking', space=space.get_cells('pairs'), laws=link)
system = System(components=[nodes, links, size, linking], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=400)
largest = int(trajectory.get_values('nodes.cluster_size')[-1].max())
largest < 100
```

The largest cluster holds fewer than 100 nodes, 46 in this run. With 400 random edges the mean degree would be 1.6,
above the threshold of 1 where a giant component of random graphs appears.

- `candidates` draws that many candidate ends for every new edge, and `score`, an expression of `i` and `j`, picks
  the candidate of the smallest score. A negated score picks the largest.
- With `fire: 'one'`, every candidate is a whole pair of distinct nodes not yet joined, drawn uniformly. With one
  candidate the edges form an Erdős-Rényi graph.

Further changes run for a node.

- `{edge(j, k): 1}` joins two neighbours of the node that are not yet joined, drawn uniformly among such pairs. A
  node without such a pair joins nodes by its `otherwise` instead, and without `otherwise` it joins none.
- `{**move_links(j, i), node(j): -1}` merges a neighbour drawn by the `weight` into the node, which keeps the
  union of their links on every layer, without loops or repeated links. The neighbour leaves with its hyperedges.
- `copy_links(i, created, keep=k, parent=q)` adds a copy of the node with its values, overridden by the `reset`.
  The copy inherits each link with probability `k` and joins the node with probability `q`, and its further edges,
  such as `edge(created, j)`, join it like a new node, among the nodes joined to neither.
- `{node(i): -1, edge(created, j): 1}` removes the node and adds a new one in one change, so a replacement fired
  with a probability removes and adds together, and the network keeps its size.

With `fire: 'one'`, a jump runs at every step for one member drawn uniformly among the members present, node, edge, or
hyperedge, and fires with the probability it gives there. The member is drawn when the jump applies, after the jumps
before it, so a deletion followed by a duplication never duplicates the deleted node. It needs a `probability`, since a
jump at a `frequency` already belongs to one member. Here a network of fixed size closes triangles and replaces nodes.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, node
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def closure(s):
    jump = {
        'probability': 1,
        'change': {edge(s.get_value('nodes', at='j'), s.get_value('nodes', at='k')): 1},
        'otherwise': {edge(s.get_value('nodes', at='i'), s.get_value('nodes', at='j')): 1},
        'fire': 'one',
    }
    return [DynamicLaw(jumps={'close': jump})]


def turnover(s):
    jump = {
        'probability': 0.2,
        'change': {
            node(s.get_value('nodes', at='i')): -1,
            edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1,
        },
        'fire': 'one',
    }
    return [DynamicLaw(jumps={'replace': jump})]


space = NetworkSpace(nx.gnm_random_graph(50, 50, seed=0))
interactions = [
    Interaction('closure', space=space.get_cells('pairs'), laws=closure),
    Interaction('turnover', space=space.get_cells('pairs'), laws=turnover),
]
elements = [Element('nodes', space=space), Element('links', space=space.get_cells('edges'))]
system = System(components=[*elements, *interactions], space=space, random_state=0)
trajectory = system.prepare().simulate(horizon=500)
len(trajectory.get_network(-1).nodes)
```

After 500 steps the network still holds 50 nodes, because each replacement removes one node and adds one.

The gallery scripts of [explosive percolation][explosive], of the [acquaintance network of Davidsen, Ebel, and
Bornholdt][davidsen], of [node merging][merging], and of [duplication and deletion][duplication] build on these
jumps.

## Sets of members on the nodes

A node can hold a collection that grows during the run, such as the balls of an urn. The members of an agent group
placed on the nodes, through their value `node`, are the collection of each node, and the update functions of
[agent-based systems](agent_based_systems.md) read and change it. `agent.get_agents_here(group)` reads the collection
of the node of an agent, and `agent.get_neighbors(group=group)` the collections of the nodes around it.
`agent.create(group, **values)` adds a member to the collection of its node, and `remove` takes one out.

Here five villages lie along a road, and two stories start at its two ends. At every step each village hears the
stories of its neighbours and keeps a copy of each story it does not know yet. The neighbours are copied into a list
first, since the collections grow while the village listens.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Gossip(Interaction):
    def __init__(self, label, *, target: Role = 'villages', stories: Role = 'stories'):
        super().__init__(label)
        self.target = target
        self.stories = stories

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.get_value(self.target), update=self.listen)]

    def listen(self, agent, system):
        known = {story.topic for story in agent.get_agents_here('stories')}
        for story in list(agent.get_neighbors(group='stories')):
            if story.topic not in known:
                agent.create('stories', topic=story.topic)
                known.add(story.topic)


space = NetworkSpace(nx.path_graph(5))
villages = Element('villages', states={'node': list(range(5))}, constants={'n_members': 5}, space=space)
stories = Element('stories', states={'node': [0, 4], 'topic': [1.0, 2.0], 'n_members': 2}, space=space)
system = System(components=[villages, stories, Gossip('gossip')], space=space, random_state=0)
system.prepare().simulate(horizon=3).get_values('stories.n_members').tolist()
```

The road holds 2 stories at the start, then 6, 9, and 10, when every village knows both. The villages listen one after
the other, so a story can travel more than one village in a step.

The gallery script of [interacting urns][urns] places an urn with triggering on every node of a network, with one
ball agent per colour and its multiplicity, and every urn draws from its own balls and from the colours of the urns
around it.

## Mistakes that prepare rejects

`prepare` raises a `ValidationError` for a law that does not fit its network, with one of these codes.

| Code | Cause |
| --- | --- |
| `binding` | An interaction along hyperedges of a size that no hyperedge has, an element on the edges whose edge does not join the first two members of a hyperedge, or a layer the network lacks |
| `law-space` | A reduction over hyperedges outside a network with hyperedges, or over a neighbourhood the space does not offer, such as `Neighborhood('radius', {'radius': 1.0})` on a network |
| `backend-unsupported` | Hyperedges of current neighbours on a backend other than NumPy and Numba |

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
