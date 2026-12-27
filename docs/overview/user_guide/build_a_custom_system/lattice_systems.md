# Lattice systems

Cellular automata, sandpiles and spin systems live on a grid of cells. You write the laws of one cell, and the
library runs them on every site of the grid.

## The lattice

A [`LatticeSpace`](../core_components/spaces.md#latticespace) is a box of the integer grid $\mathbb{Z}^d$. Each of
its edges is `'periodic'`, `'fixed'`, or `'reflecting'`. A periodic edge wraps around to the opposite side, a fixed edge
reads a constant value beyond the box, and a reflecting edge mirrors the cells inside. Here a periodic box has 4 rows
and 3 columns.

```python
from skcomplex.components.spaces import LatticeSpace

space = LatticeSpace((4, 3)).prepare()
space.size_, space.shape_, space.periodic_, space.positions_[4].tolist()
```

The lattice has 12 sites in an array of shape `(4, 3)`, it wraps, and its fifth site, the second of the second row,
sits at the position `[1.0, 1.0]`.

A space is a component of its system, so `prepare()` checks its arguments and sets its fitted attributes, whose names
end in an underscore. `size_` is the number of sites and `n_dim_` the dimension, `shape_` is the shape of the arrays of
the sites and `positions_` the position of every site, `periodic_` says whether the lattice wraps, and
`default_visual_` is how the viewer shows it. Preparing a system prepares its spaces, so you call `prepare()` on a
space only to read these attributes before that. An [`Element`](../core_components/elements.md#element) with `space=`
puts one member on every site and takes its start values as arrays of the shape of the lattice.

## Local rules

A cellular automaton computes the next value of a cell from the values of its neighbours. In Conway's Game of Life a
dead cell with three live neighbours comes alive, and a live cell with two or three live neighbours stays alive. A
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) with an `update` and a `neighborhood` in its `update_params`
writes such a law. The update is the table of the automaton, and the
[`Neighborhood`](../core_components/spaces.md#neighborhood) of the kind `'radius'` holds the eight surrounding cells.
The rule `'outer-totalistic'` reads the table by the value of the cell and the sum of its neighbours. A glider of five
live cells starts in the corner of a periodic grid of 20 by 20.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.types import Role
from skcomplex.systems import System

MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
LIFE = {(0, 3): 1, (1, 2): 1, (1, 3): 1}


class LifeInteraction(Interaction):
    def __init__(self, label, *, target: Role = 'cells'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target=s.target.alive,
                update=LIFE,
                update_params={'neighborhood': MOORE, 'rule': 'outer-totalistic'},
            )
        ]


glider = np.zeros((20, 20))
glider[1, 2] = glider[2, 3] = glider[3, 1] = glider[3, 2] = glider[3, 3] = 1
cells = Element('cells', values={'alive': glider.ravel()}, space=LatticeSpace((20, 20)))
system = System(elements=[cells], interactions=[LifeInteraction('life')]).prepare()
trajectory = system.simulate(horizon=np.arange(5.0))
np.array_equal(trajectory.get_lattice('cells.alive')[-1], np.roll(glider, (1, 1), axis=(0, 1)))
```

After four steps the cells equal the glider moved one cell down and one cell right. The equations name the law by its
interaction and the neighbours it reads.

```python continuation
system.equations_
```

The equation of every cell is `"life(neighbors(cells.alive, kind='each'))"`.

The key `'rule'` of the `update_params` says how the update reads the neighbours.

| `'rule'` | The update |
| --- | --- |
| `'table'` | A mapping from each pattern of the neighbourhood to the next value |
| `'totalistic'` | A mapping or a function of the sum of the neighbours |
| `'outer-totalistic'` | A mapping or a function of the value of the cell and the sum of its neighbours |
| `'linear'` | The coefficients of the neighbours |
| None | A rule code whose `get_table()` returns a table, or a function of NumPy arrays, one per neighbour |

The key `rule_params` holds the arguments of the rule, such as `{'default': 0, 'states': 3}` or `{'field': 'GF(3)'}`.
`Neighborhood('radius', {'radius': radius, 'metric': ...})` is the Euclidean, Chebyshev, Manhattan, or hexagonal ball
around a site, and `Neighborhood('lattice', {'offsets': offsets})` lists the offsets in an order of its own, such as the
left neighbour, the cell, and the right neighbour of the rule numbers of Wolfram. `center=True` puts the site first.

A function receives the constants of the cells, `time`, `space`, `degree`, the number of neighbours of each cell, and
`random`, one uniform number per cell when its `update_params` say `'stochastic': True`. It takes `**kwargs` for the
keywords it ignores. A tuple of states as the target, such as `(s.target.color, s.target.ant)` for Langton's ant, sets
them together from one function that returns one array per state, and the key `reads` names other states whose
neighbours the function reads. Tables and totalistic rules run as lookups, fused into one compiled loop on the Numba
backend, which a system picks for lattices of 1000 cells or more.

Every cell updates at once from the previous step by default. The `schedules` of a `LatticeSolver` map the label of a
law to `'random-sequential'`, `'random-site'`, `'checkerboard'`, or `'colored'`, such as
`LatticeSolver(schedules={'move': 'random-sequential'})`, to update one cell or one class of cells at a time. Several
laws of one state run one after the other in every step, as the acceleration and the movement of the cars of the
[Nagel-Schreckenberg traffic][nagel-schreckenberg] of the gallery do. One unit of time is one application of every law,
and `trajectory.get_lattice(name)` returns the states in the shape of the lattice. A law of the whole system,
`DynamicLaw(target=s, update=function)` with `def function(system): ...`, runs once per step and changes a whole
lattice at once, such as dropping a grain on a random site.

## Cascades

A sandpile is driven slowly and relaxes fast, in avalanches. Such systems reach self-organised criticality, a state
where avalanches of every size occur. In the sandpile of Bak, Tang, and Wiesenfeld a grain falls on a random site, and a
site with four grains or more topples and gives one grain to each neighbour. The update function `drop` adds the grain,
`topple` relaxes every site once, and the run records the size of every avalanche.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import relax
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

CROSS = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


def drop(heights, *, random, **kwargs):
    following = heights.copy()
    following[tuple(random.integers(size) for size in heights.shape)] += 1
    return following


def topple(height, *around, **kwargs):
    return height - 4.0 * (height >= 4) + sum((item >= 4).astype(float) for item in around)


def is_stable(heights):
    return bool((heights < 4).all())


def is_active(heights):
    return heights >= 4


def avalanche(s):
    height = s.target.height
    rules = [DynamicLaw(target=height, update=topple, update_params={'neighborhood': CROSS})]
    drive = [DynamicLaw(target=height, update=drop, update_params={'arrays': True, 'stochastic': True})]
    return [
        DynamicLaw(
            target=height, update=relax(height, rules, is_stable, drive=drive, activity=is_active), label='avalanche'
        )
    ]


heights = np.random.default_rng(0).integers(0, 4, size=(20, 20)).astype(float)
pile = Element('pile', values={'height': heights.ravel()}, space=LatticeSpace((20, 20), boundary='fixed'))
toppling = Interaction('toppling', roles={'target': 'pile'}, laws=avalanche)
sandpile = System(elements=[pile], interactions=[toppling], random_state=0)
trajectory = sandpile.prepare().simulate(horizon=np.arange(21) * 100.0)
max(event.size for event in trajectory.events)
```

Over 2000 steps of the drive on a grid of 20 by 20, the largest avalanche has the size 613.

An `update` whose value is [`relax(state, rules, stable, drive=...)`](../core_components/laws.md#relax) separates
the slow drive from the fast cascade. Every step applies the drive laws once, and the laws in `rules` until `stable`
holds. Each
cascade is recorded among the events of the [trajectory](../glossary.md#trajectory) with its size, duration, area, and
profile, the number of active sites of every round, which sums to the size. `activity` marks the sites that count as
updates, such as the toppling sites of a sandpile.

The profiles give the shapes of the avalanches and the activity in fast time. `events(trajectory.events,
kind='excursions')` returns the profiles as the shapes, which `crackling_noise` collapses, and
`events(trajectory.events, kind='activity')` returns the activity of every round of every cascade, each cascade after
one quiet round for the grain that starts it. A grain that starts no avalanche leaves no record, so it adds no round.

```python continuation
from skcomplex.analysis import events, spectrum

activity = events(trajectory.events, kind='activity')
power = spectrum(activity.activity, kind_params={'segment_length': 256})
len(activity.activity) == sum(event.duration + 1 for event in trajectory.events)
```

The series holds one entry per toppling round and one per avalanche, and its power spectrum falls with the
frequency.

## Bursts of activity

Some bursts of activity last many steps, such as the fires of a forest or the jams of a road. An `update` with an
`activity` in its `update_params`, an expression such as `where(cover == 2, 1, 0)` for a burning site, records every
burst connected in space and time as an event under the label of the law. Active sites that are nearest neighbours at
one step, or the same site or nearest neighbours at consecutive steps, belong to one event, which closes once none of
its sites is active. Its size sums the activity, its duration counts the steps, its area counts the distinct sites, and
its profile holds the activity of every step. An event still active when the run ends is left out. Here a site is empty
at 0, a tree at 1, and burning at 2. A fire from the corner of a full forest burns in diamonds.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

CROSS = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


def burn(cover, *around, **kwargs):
    ignites = (cover == 1) & np.any(np.stack(around) == 2, axis=0)
    return np.where(cover == 2, 0.0, np.where(ignites, 2.0, cover))


def burning(s):
    cover = s.target.cover
    return [
        DynamicLaw(
            target=cover,
            update=burn,
            update_params={'neighborhood': CROSS, 'activity': where(cover == 2, 1, 0)},
            label='fire',
        )
    ]


cover = np.ones(100)
cover[0] = 2
trees = Element('forest', values={'cover': cover}, space=LatticeSpace((10, 10), boundary='fixed'))
forest = System(elements=[trees], interactions=[Interaction('fire', roles={'target': 'forest'}, laws=burning)])
(fire,) = forest.prepare().simulate(horizon=np.arange(31.0)).events
fire.size, fire.duration, fire.profile[:4]
```

The fire burns 100 trees in 19 steps, with the profile `1, 2, 3, 4, ...`. The [forest fire][forest-fire] of the
gallery adds the growth of trees and lightning. A member of no lattice or network connects
only to itself, so its events are its runs of positive activity, such as the avalanches of the self-organised branching
process.

## Monte Carlo

The [magnet of the README](../../../index.md#a-magnet) samples the spins of an Ising
lattice with a `MetropolisSolver`. Its `moves` propose changes of the states they name, and its `rule` accepts them.

| Argument | Choices |
| --- | --- |
| `moves` | `'flip'`, `'random-value'`, `'rotate'`, `'gaussian'`, `'cluster'` |
| `rule` | `'metropolis'`, `'glauber'`, `'heat-bath'` |
| `schedule` | `'checkerboard'`, `'colored'` |

The local objective of a site is every term of the objective that involves it, read through `neighbors` over the
`neighborhood` of the solver. The solver derives the change of the objective from the laws, and a sweep updates the
classes of the schedule in turn. A move is accepted with probability $\min(1, e^{-\Delta})$, where $\Delta$ is the
change of the objective, so an energy over a temperature samples the Boltzmann weight at that temperature. The
temperature is a constant of the interaction, so data can change it during a run, as the
[lockdown](../../../index.md#record-a-run-and-change-it-as-it-runs) of the README changes `beta`.

The cellular Potts model of biology copies labels between sites, and the sites of one label form a region whose volume
and surface enter the energy,

$$E = \sum_{\langle i,j \rangle} w_{ij} [l_i \neq l_j] + \sum_l a_l (V_l - A_l)^2 + b_l (S_l - B_l)^2$$

The change of this energy after a copy depends on two whole regions, so the script of the [cellular Potts
model][cellular-potts] of the gallery writes its own sweep of label copies. It keeps the volume and the surface of every
region up to date on every accepted copy, and it sorts cells of two kinds by their adhesion.

## Triangular lattices

A triangular lattice gives every site six neighbours, as hexagonal cells and lattice gases need. Here water freezes
around a seed of ice, and every step the ice spreads to the six neighbours of every frozen site. The update function
`freeze` takes the largest value of the neighbourhood.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.types import Role
from skcomplex.systems import System

HEXAGONAL = Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal', 'center': True})


def freeze(*values, **kwargs):
    return np.max(values, axis=0)


class Freezing(Interaction):
    def __init__(self, label, *, target: Role = 'water'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target.ice, update=freeze, update_params={'neighborhood': HEXAGONAL})]


ice = np.zeros((40, 40))
ice[20, 20] = 1
water = Element('water', values={'ice': ice.ravel()}, space=LatticeSpace((40, 40), geometry='triangular'))
crystal = System(elements=[water], interactions=[Freezing('freezing')]).prepare()
frozen = crystal.simulate(horizon=np.arange(4.0)).get_lattice('water.ice')
[int(item.sum()) for item in frozen]
```

The frozen sites number 1, 7, 19, and 37 after zero to three steps, the hexagonal numbers $3k(k + 1) + 1$.

`LatticeSpace(shape, geometry='triangular')` keeps integer coordinates on a skewed grid, so every boundary works as on a
square lattice. It places the site $(i, j)$ at $(j + i / 2, i \sqrt{3} / 2)$ in the plane, and its cells are the
hexagons of a hexagonal tiling. The hexagonal neighbourhood holds the six neighbours counterclockwise from 0 degrees, so
the direction $k + 3$ modulo 6 is opposite to the direction $k$, as lattice gases need.

## Lattices on graphs

The nodes of a network can be the sites. An element takes a
[`NetworkSpace`](../core_components/spaces.md#networkspace), with one member per node in the order of `graph.nodes`, and
its start values are arrays in node order. In the voter model every person copies the opinion of a neighbour picked at
random. So a person holds the opinion 1 at the next step with the probability that a neighbour holds it, the share
`neighbors(s.target.other.opinion, kind='mean')` of the neighbours along the edges of the graph. Here 200 people, each
with four friends on a random regular graph, start split in half.

```python
import networkx as nx
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, neighbors, where
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def vote(s):
    opinion = s.target.opinion
    share = neighbors(s.target.other.opinion, kind='mean')
    return [DynamicLaw(target=opinion, update=where(draw('opinion', 'uniform') < share, 1, 0), label='vote')]


graph = nx.random_regular_graph(4, 200, seed=0)
voters = Element('voters', values={'opinion': (np.arange(200) < 100).astype(float)}, space=NetworkSpace(graph))
copying = Interaction('copying', roles={'target': 'voters'}, laws=vote)
election = System(elements=[voters], interactions=[copying], random_state=0).prepare()
opinions = election.simulate(horizon=np.arange(0, 201, 40.0)).get_values('voters.opinion')
ends = np.array(graph.edges)
opinions.mean(axis=1).round(2).tolist(), [int((row[ends[:, 0]] != row[ends[:, 1]]).sum()) for row in opinions]
```

The share of the opinion 1 drifts from 0.5 through 0.44, 0.21, and 0.1 to 0 by step 160, when everyone agrees. The
friendships across the divide fall from 186 of the 400 to none.

`neighbors(expression, kind=...)` reduces an expression of a site and one neighbour, read through `s.other`, over the
real neighbours of the site, so a sum or a mean is exact on sites of any degree and beside fixed edges. Local rules,
drives, relaxations, and Monte Carlo laws run on graphs as on lattices. `Neighborhood('adjacency')` pads the neighbours
of every node to the largest degree with the `fill` value of the network, and a function rule receives the number of
real neighbours of every site as the keyword `degree`. Lookup rules on graphs take the totalistic forms. The padded
table grows with the largest degree, so a scale-free graph of more than about $10^5$ nodes uses much memory.

The schedule `'colored'` updates the classes of a proper coloring of the neighbour graph in turn, so the sites of one
class, which are never neighbours, update independently. NetworkX computes the coloring once per law, and the
checkerboard schedule is the case of two colors on a square lattice.

## Reads that follow the state, and series in the cells

The reads of a cell can depend on its own value. In the map $\tau(x)(g) = x(g \cdot x(g))$ the alphabet is a group
itself. Each cell holds an element of the group as the number of its site, and it reads the cell at the product of its
site and its own value. The law is an `update` with `'arrays': True`, a function of the values of all the cells at once,
which looks the products up in a table. Here it runs once on the symmetric group of three letters, whose six elements
are the sites, numbered by word length, the smallest number of generators whose product gives the element.

```python fixture:extra_algebra
from typing import Annotated

import numpy as np
from sage.all__sagemath_gap import SymmetricGroup

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.types import PowerSeries
from skcomplex.systems import System

group = SymmetricGroup(3)
letters = [letter for generator in group.gens() for letter in (generator, generator.inverse())]
sites = [group.one()]
for site in sites:
    for letter in letters:
        if site * letter not in sites:
            sites.append(site * letter)
products = np.array([[sites.index(site * other) for other in sites] for site in sites])


def translate(values, **kwargs):
    return values[products[np.arange(6), values.astype(int)]]


def move(s):
    return [DynamicLaw(target=s.target.value, update=translate, update_params={'arrays': True})]


cells = Element('cells', values={'value': [1, 2, 3, 4, 5, 0]}, space=LatticeSpace(6))
system = System(elements=[cells], interactions=[Interaction('shift', roles={'target': 'cells'}, laws=move)])
system.prepare().simulate(horizon=1).get_values('cells.value')[-1].tolist()
```

The map sends the values `[1, 2, 3, 4, 5, 0]` to `[2.0, 1.0, 0.0, 3.0, 3.0, 0.0]`.

On a finite group every product is a site. An infinite group needs a ball of words, and a product outside the ball
reads a fill value, so a run truncates a map of unbounded memory to a stated boundary. The products of every pair of
sites are tabulated once, so groups of a few thousand sites fit. The [self-indexed shift][self-indexed-shift] of the
gallery runs the map on the free group, and the [shared code of the group automata][cayley] holds a space whose sites
are the elements of a group. [Cellular automata on groups](cellular_automata_on_groups.md) covers these automata.

A `PowerSeries` in `Annotated` puts the entries of a value in a ring of formal power series, truncated at an order.
Here the automaton $x(n) - t\, x(n + 1)$ over $K[[t]]$ runs three steps on a line of six cells whose fourth cell
holds the series 1.

```python continuation fixture:extra_algebra
RING = PowerSeries(order=4, field='QQ')


class Series(Element):
    def __init__(self, label, value: Annotated[object, RING] = 0, space=None):
        super().__init__(label, space=space)
        self.value = value


def difference(here, right, **kwargs):
    return here - RING.multiply(RING.get_coefficients_of('t'), right)


def shift_laws(s):
    here_and_right = Neighborhood('lattice', {'offsets': ((0,), (1,))})
    return [DynamicLaw(target=s.target.value, update=difference, update_params={'neighborhood': here_and_right})]


start = np.zeros((6, 4))
start[3, 0] = 1
cells = Series('cells', value=start, space=LatticeSpace(6))
series = System(
    elements=[cells], interactions=[Interaction('difference', roles={'target': 'cells'}, laws=shift_laws)])
final = series.prepare().simulate(horizon=3).get_values('cells.value')[-1]
RING.get_series_of(final[2])
```

The third cell holds `-3*t + O(t^4)`, the coefficient of one shift in $(1 - t S)^3$, where $S$ reads the cell to the
right.

A value annotated with a `PowerSeries` holds `order` coefficients per cell. A function rule receives one row of
coefficients per cell for every neighbour and returns rows. The `PowerSeries` multiplies series by the truncated Cauchy
product, reduces coefficients over a prime field `'GF(p)'`, and converts them to the power series ring of Sage with
`get_series_of` and `get_coefficients_of`. Function rules can read and set vector-valued states this way, while tables
and totalistic rules stay scalar.

## Extremal updates

Some laws act at each step on the site with the worst or best value. In the Bak-Sneppen model of evolution the least
fit species of a ring dies out together with its two neighbours, and each is replaced by a species of random fitness.
An `update` writes it with two reductions. A species renews when the smallest fitness of the ring is its own or that of
a neighbour, and keeps its fitness otherwise. Every step is one extinction.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, minimum, neighbors, reduction, where
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

BESIDE = Neighborhood('lattice', {'offsets': ((-1,), (1,))})


def extinction(s):
    fitness = s.target.fitness
    around = neighbors(s.target.other.fitness, kind='min', neighborhood=BESIDE)
    renewed = minimum(fitness, around) == reduction(fitness, kind='min')
    return [DynamicLaw(target=fitness, update=where(renewed, draw('fitness', 'uniform'), fitness), label='extinction')]


fitness = np.random.default_rng(0).random(100)
ring = Element('ring', values={'fitness': fitness}, space=LatticeSpace(100))
system = System(
    elements=[ring],
    interactions=[Interaction('evolution', roles={'target': 'ring'}, laws=extinction)],
    random_state=0,
)
trajectory = system.prepare().simulate(horizon=np.arange(2.0))
changed = np.flatnonzero(trajectory.states[1] != trajectory.states[0])
changed.tolist(), int(np.argmin(fitness))
```

The first step changes three sites, the least fit species, at the site the second value names, and its two
neighbours.

`reduction(fitness, kind='min')` reduces over the whole group, and `neighbors(s.target.other.fitness, kind='min',
neighborhood=BESIDE)` over the neighbours of every member. Comparing the two finds the members whose neighbourhood holds
the smallest fitness, so the update needs no index of that site. A largest value takes `kind='max'` in both. On a
network an isolated node renews only when it holds the smallest value itself. Ties renew every tied member with its
neighbours, and uniform draws make them vanishingly rare. Time counts the extinctions, so the frame times of the
horizon set how many of them lie between two recorded frames. The [Bak-Sneppen script][bak-sneppen] of the gallery runs
the model on a ring or a graph.

## Viewing lattices and lattice systems of the gallery

Square lattices stream to Rerun as images colored by value. Triangular lattices and graphs stream as sites with
`SiteVisual`, hexagonal cells at the site positions or nodes colored by state with their edges logged once. A prepared
space names the visual of its groups.

```python
from skcomplex.components.spaces import LatticeSpace

square, triangular = LatticeSpace((4, 3)), LatticeSpace((4, 3), geometry='triangular')
[space.prepare().default_visual_ for space in (square, triangular)]
```

The square lattice shows as an `'image'` and the triangular one as `'sites'`.

These scripts of the [gallery][gallery] build lattice systems, among others.

- Criticality, the [sandpile][sandpile] of Bak, Tang, and Wiesenfeld, those of [Manna][manna-sandpile] and
  [Zhang][zhang-sandpile], the [sandpile of fixed energy][fixed-energy-sandpile], and the forest fire on
  [square][forest-fire] and [hexagonal][hexagonal-forest-fire] cells.
- Automata, the [elementary automaton][elementary-automaton], the [Game of Life][game-of-life], and [Langton's
  ant][langtons-ant].
- Statistical mechanics, the [Ising][ising], [Potts][potts], and [XY][xy] magnets.
- Physics of the earth and of fluids, [earthquakes][earthquakes] and the [FHP lattice gas][fhp-lattice-gas].
- Other fields, the [majority rule][majority-rule] of opinions, the [Nagel-Schreckenberg
  traffic][nagel-schreckenberg], the [hodgepodge machine][hodgepodge] of chemistry, and the [Bak-Sneppen
  model][bak-sneppen] of evolution.

[bak-sneppen]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/evolution/plot_bak_sneppen.py
[cayley]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/computer_science/automata/_cayley.py
[cellular-potts]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/physiology/plot_cellular_potts.py
[earthquakes]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/seismology/plot_earthquakes.py
[elementary-automaton]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_elementary_automaton.py
[fhp-lattice-gas]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_fhp_lattice_gas.py
[fixed-energy-sandpile]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_fixed_energy_sandpile.py
[forest-fire]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_forest_fire.py
[gallery]: https://georgedouzas.github.io/scikit-complexity
[game-of-life]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_game_of_life.py
[hexagonal-forest-fire]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_hexagonal_forest_fire.py
[hodgepodge]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/kinetics/plot_hodgepodge.py
[ising]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_ising.py
[langtons-ant]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_langtons_ant.py
[majority-rule]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/opinion_dynamics/plot_majority_rule.py
[manna-sandpile]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_manna_sandpile.py
[nagel-schreckenberg]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/traffic/plot_nagel_schreckenberg.py
[potts]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_potts.py
[sandpile]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_sandpile.py
[self-indexed-shift]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_self_indexed_shift.py
[xy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_xy.py
[zhang-sandpile]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_zhang_sandpile.py
