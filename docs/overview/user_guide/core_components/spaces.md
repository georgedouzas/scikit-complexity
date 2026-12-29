# Spaces and neighbourhoods

A space places the members of an element and says who neighbours whom, and a neighbourhood picks, around one member, the
members that a law reads. The [spaces page](../../../components/spaces.md) compares every class below and holds its fact
sheet. All of them live in `skcomplex.components.spaces`.

## LatticeSpace

A `LatticeSpace` is a box of a regular grid, such as a row of cells or a square of sites, with a boundary. A ring of
five cells conducts heat. An `Element` with `space=` holds one member per site, here the temperature `u` of each cell.
The first cell starts at 10 degrees, and on every edge of the lattice, the view `ring.get_cells('edges')`, heat flows
from the warmer end to the cooler one at the rate of their difference. The laws read the two ends of an edge with
`at='source'` and `at='target'`.

```python
import numpy as np

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.systems import System

ring = LatticeSpace(5, boundary='periodic')
rod = Element('rod', states={'u': [10.0, 0.0, 0.0, 0.0, 0.0]}, space=ring)


def conduct(s):
    source, target, time = s.get_value('rod.u', at='source'), s.get_value('rod.u', at='target'), s.get_value('time')
    flow = source - target
    return [DynamicLaw(target=target.diff(time), rate=flow), DynamicLaw(target=source.diff(time), rate=-flow)]


conduction = Interaction('conduction', space=ring.get_cells('edges'), laws=conduct)
system = System(components=[rod, conduction]).prepare()
system.simulate(horizon=np.arange(3) * 2.0).get_values('rod.u').round(2).tolist()
```

The heat spreads around the ring. After four time units every cell is within 0.02 of the mean, 2 degrees.

The same lattice holds the cells of a cellular automaton in computer science. In rule 90 of Wolfram a cell becomes live
when exactly one of its two neighbours is live, and a single live cell grows into the Sierpinski triangle. An `update`
with a `neighborhood` is a local law. It reads the neighbours of every cell, and an update makes the system step in
discrete time.

```python continuation
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import Neighborhood

cells = Element('cells', states={'c': [0, 0, 0, 1, 0, 0, 0]}, space=LatticeSpace(7))
pair = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})
rule90 = Interaction(
    'rule90',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('cells.c'), update={1: 1}, update_params={'neighborhood': pair, 'rule': 'totalistic'}
        )
    ],
)
automaton = System(components=[cells, rule90]).prepare()
automaton.simulate(horizon=2).get_values('cells.c').astype(int).tolist()
```

The live cell at the centre splits into two cells that move one site apart at every step.

`prepare` numbers the sites in row-major order, so site `(i, j)` of a lattice of shape `(n, m)` is member $i m + j$, and
it derives the position of every site. The compiler turns a neighbourhood into a table of the neighbour of every site in
every slot. A periodic boundary wraps the table around, a fixed one reads the value `fill`, and a reflecting one reads
the mirror image of the box.

```python continuation
grid = LatticeSpace((2, 3), boundary='fixed').prepare()
grid.size_, grid.shape_, grid.positions_[:3].tolist()
```

The grid has 6 sites in the shape `(2, 3)`, and the first row sits at `(0, 0)`, `(0, 1)`, and `(0, 2)`.

An `Element` with `space=` holds one member per site, and its laws may read the operators of space, such as the
Laplacian. The lattice says how a field on it becomes numbers: `discretization` is `'finite-difference'`, `'spectral'`,
or `'finite-volume'`, `scheme` is the numerical flux of a finite-volume field, with its options in `scheme_params`,
`symmetry` keeps a state odd or even along an axis, and `boundary` may give the edge of each state, such as
`LatticeSpace(64, discretization='spectral', boundary={'T': ('fixed', 0.0)})`. A local law reads a `Neighborhood` of the
kind `'radius'` or `'lattice'` around each site, an interaction on `get_cells('edges')` reads the two ends of every edge,
and the `neighbors` reduction reads the nearest neighbours. `CellComplexSpace` and `PhaseSpace` build on a lattice.

### Errors

Every site has the same pattern of neighbours, so an irregular pattern of links needs a `NetworkSpace`, and an irregular
domain needs a `CellComplexSpace` of the points and cells of a mesh. The boundary is one of three names, and `prepare`
raises a `ValidationError` for any other.

```python continuation
from skcomplex.errors import ValidationError

try:
    LatticeSpace((4, 4), boundary='open').prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The boundary of LatticeSpace 'space' is 'open'. Use one of periodic, fixed, reflecting, or the edge
of each state, such as {'T': ('fixed', 0.0)}." The fix is `boundary='fixed'` for edges that read the value `fill`.

### In other fields

A field fixes the shape and the boundary of its lattice, such as the grid of a forest fire whose edges do not burn.

```python continuation
class ForestSpace(LatticeSpace):
    def __init__(self, rows=10, columns=10, *, label='forest'):
        super().__init__((rows, columns), boundary='fixed', label=label)


ForestSpace(4, 5).prepare().size_
```

See its [fact sheet](../../../components/spaces.md#latticespace) and its [API
entry][skcomplex.components.spaces.LatticeSpace].

## NetworkSpace

A `NetworkSpace` places the members on the nodes of a graph, so each member has the neighbours its edges give. An
epidemic spreads on a contact network shaped as a star. The person at the hub is infected, and each person is infected
at a rate of 0.5 times their own susceptibility and the infection of each contact. The interaction runs on the view
`contacts.get_cells('edges')`, once for every edge of the network, and its laws read the two ends of the edge with
`at='source'` and `at='target'`.

```python
import numpy as np
import networkx as nx

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.systems import System


def infect(s):
    return [
        DynamicLaw(
            target=s.get_value('people.x', at='target').diff(s.get_value('time')),
            rate=0.5 * (1 - s.get_value('people.x', at='target')) * s.get_value('people.x', at='source'),
        ),
        DynamicLaw(
            target=s.get_value('people.x', at='source').diff(s.get_value('time')),
            rate=0.5 * (1 - s.get_value('people.x', at='source')) * s.get_value('people.x', at='target'),
        ),
    ]


contacts = NetworkSpace(nx.star_graph(3))
people = Element('people', states={'x': [1.0, 0.0, 0.0, 0.0]}, space=contacts)
infection = Interaction('infection', space=contacts.get_cells('edges'), laws=infect)
system = System(components=[people, infection]).prepare()
system.simulate(horizon=np.arange(3) * 2.0).get_values('people.x').round(2).tolist()
```

The three leaves catch the infection from the hub, and their share of infection reaches 0.63 after two days and 0.86
after four, which is $1 - e^{-0.5 t}$.

The same class holds a power grid of four generators wired in a ring. Each generator pulls its phase toward those of the
generators it is wired to by the sine of their difference, as in the model of Kuramoto.

```python continuation
from sage.all__sagemath_symbolics import sin


def pull(s):
    gap = sin(s.get_value('generators.theta', at='source') - s.get_value('generators.theta', at='target'))
    return [
        DynamicLaw(target=s.get_value('generators.theta', at='target').diff(s.get_value('time')), rate=gap),
        DynamicLaw(target=s.get_value('generators.theta', at='source').diff(s.get_value('time')), rate=-gap),
    ]


grid = NetworkSpace(nx.cycle_graph(4))
generators = Element('generators', states={'theta': [0.0, 0.4, 0.8, 1.2]}, space=grid)
sync = Interaction('sync', space=grid.get_cells('edges'), laws=pull)
system = System(components=[generators, sync]).prepare()
system.simulate(horizon=np.arange(3) * 3.0).get_values('generators.theta').round(2).tolist()
```

The generators lock to the common phase 0.6, the mean of their initial phases.

`prepare` numbers the nodes in the order of `graph.nodes` and stores the neighbours of every node in compressed sparse
row form, the attribute `adjacency_`. An interaction on the edges writes its laws once per edge, and each law reads
the states of both ends. A local law reads the neighbours of every node padded to the largest degree, the largest number
of edges at a node.

An element whose space is the network sits on its nodes, one whose space is `network.get_cells('edges')` on its edges,
and one on `network.get_cells('hyperedges')` on its hyperedges, links of more than two nodes. The dict `layers` adds
named relations over the same nodes, such as the colleagues of each person at work, which
`Neighborhood('adjacency', {'layer': 'work'})` reads by its label and an interaction runs on with
`network.get_cells('work')`. A jump that changes a count, such as
`{edge(s.get_value('people', at='i'), s.get_value('people', at='j')): 1}`, adds and removes edges during a run.

### Errors

The nodes are fixed for a run, and a node has no position of its own beyond the layout of the graph. Every layer holds
the nodes of the graph, and `prepare` raises a `ValidationError` for a layer with other nodes.

```python continuation
from skcomplex.errors import ValidationError

try:
    NetworkSpace(nx.path_graph(3), layers={'work': nx.path_graph(4)}).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The layer 'work' has other nodes than the graph. Give it the nodes of the graph." The fix is a layer
graph built on the same nodes, such as `nx.empty_graph(3)` with the edges of work added to it.

### In other fields

A field builds the graph from its own arguments, such as a random contact network of a given size and density.

```python continuation
class ContactNetworkSpace(NetworkSpace):
    def __init__(self, people=100, density=0.05, *, seed=0, label='contacts'):
        super().__init__(nx.erdos_renyi_graph(people, density, seed=seed), label=label)


ContactNetworkSpace(people=20, density=0.2).prepare().size_
```

See its [fact sheet](../../../components/spaces.md#networkspace) and its [API
entry][skcomplex.components.spaces.NetworkSpace].

## ContinuousSpace

A `ContinuousSpace` is a box of real positions, or the whole of $\mathbb{R}^d$, through which members move. The
positions are states of the members, so the space has no sites. A value named after an axis of the space, here `x`, is a
position, and a vector `x` of two entries is a position in the plane. Two atoms of a gas coast in a periodic unit box,
one toward the right wall and one upward.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import System

moving = {'x': [[0.9, 0.5], [0.2, 0.5]], "x'": [[1.0, 0.0], [0.0, 1.0]]}
coast = Interaction(
    'coast', laws=lambda s: [DynamicLaw(target=s.get_value('atoms.x').diff(s.get_value('time'), 2), rate=0.0)]
)
box = ContinuousSpace(extent=(1.0, 1.0), boundary='periodic')
atoms = Element('atoms', states=moving, constants={'n_members': 2}, space=box)
gas = System(components=[atoms, coast]).prepare()
gas.simulate(horizon=np.arange(2) * 0.2).get_values('atoms.x')[-1].round(2).tolist()
```

The law $x'' = 0$ makes the position a state of order 2, so it has a velocity `"x'"`, given with the starting values.
The first atom leaves through the right wall at 1.1 and enters again at 0.1, and the second moves from 0.5 to 0.7.

In geography the same space holds the districts of a city as polygons, called regions, which agents ask about.

```python continuation
from shapely import Point
from shapely import box as rectangle

districts = [rectangle(0.0, 0.0, 2.0, 2.0), rectangle(2.0, 0.0, 4.0, 2.0)]
city = ContinuousSpace(extent=(4.0, 2.0), regions={'districts': districts}).prepare()
city.regions_['districts'].query(Point(3.0, 1.0), predicate='intersects').tolist()
```

The point `(3, 1)` lies in district 1, the eastern one.

### Starts in a region

A region may also be one named polygon, such as `regions={'west': polygon}`. Agents whose value `region` names a region
start at a point the run draws inside it from its own random stream, so a census tract can place its residents. Ten
residents live in the western district and twenty in the eastern one, and each counts the steps it has lived there.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def settle(agent, system):
    agent.steps = agent.steps + 1


town = ContinuousSpace(extent=(4.0, 2.0), regions={'west': districts[0], 'east': districts[1]})
residents = Element(
    'residents', states={'steps': 0.0}, constants={'region': ['west'] * 10 + ['east'] * 20, 'n_members': 30}, space=town
)
living = Interaction(
    'living', laws=lambda s: [DynamicLaw(target=s.get_value('residents'), update=settle)]
)
start = System(components=[residents, living], random_state=0).prepare().simulate(horizon=1)
x = start.get_agents('residents', 0).locations[:, 0]
bool((x[:10] <= 2.0).all() and (x[10:] >= 2.0).all())
```

Every resident starts inside the district its value names. The same seed draws the same points again.

The space returns no laws. After every step the solver applies the boundary to every position state: a periodic box
wraps it, and a reflecting box mirrors it and reverses the velocity across the wall. Pair distances in a periodic box
use the nearest periodic image.

```python continuation
walls = ContinuousSpace(extent=(1.0, 1.0), boundary='reflecting')
atoms = Element('atoms', states=moving, constants={'n_members': 2}, space=walls)
trajectory = System(components=[atoms, coast]).prepare().simulate(horizon=np.arange(2) * 0.2)
trajectory.get_values('atoms.x')[-1].round(2).tolist(), trajectory.get_values("atoms.x'")[-1].round(2).tolist()
```

In the reflecting box the first atom bounces back to 0.9, and its velocity turns from 1 to -1.

The members are agents or particles whose positions are states. An interaction whose space is
`Neighborhood('radius', {'radius': r})` reads every pair within a cutoff, and the `neighbors` reduction reads a
`Neighborhood` of the kind `'radius'`, `'nearest'`, or `'delaunay'`.

### Errors

The space has no sites, so it holds no field of one member per site, and regions need two dimensions. A space needs the
sides of its box or a number of dimensions, and `prepare` raises a `ValidationError` otherwise.

```python continuation
from skcomplex.errors import ValidationError

try:
    ContinuousSpace().prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "ContinuousSpace 'space' needs the sides of its box in `extent` or a number of dimensions in `n_dim`."
The fix is `ContinuousSpace(extent=(10.0, 10.0))` for a box, or `ContinuousSpace(n_dim=2)` for the whole plane.

### In other fields

A field fixes the box, such as the periodic box of a molecular simulation.

```python continuation
class PeriodicBoxSpace(ContinuousSpace):
    def __init__(self, side=10.0, *, label='box'):
        super().__init__(extent=(side, side, side), boundary='periodic', label=label)


PeriodicBoxSpace(5.0).prepare().extent_
```

See its [fact sheet](../../../components/spaces.md#continuousspace) and its [API
entry][skcomplex.components.spaces.ContinuousSpace].

## CellComplexSpace

A `CellComplexSpace` adds the links between the sites of a lattice, a network, or a mesh and the faces that the links
bound, each with an orientation. Cells of degree 0 are sites, of degree 1 links, and of degree 2 faces. In a lattice
gauge theory of physics the states live on the links of a lattice.

```python
import numpy as np

from skcomplex.components.spaces import CellComplexSpace, LatticeSpace

links = CellComplexSpace(LatticeSpace((3, 3))).prepare()
[matrix.shape for matrix in links.incidences_], int((links.incidences_[1] @ links.incidences_[0]).count_nonzero())
```

The periodic lattice of 9 sites has 18 links and 9 faces, called plaquettes. The first incidence matrix gives the sites
at the ends of each link, the second the links around each face, and their product is zero, since the boundary of a
boundary is empty.

The same class holds the flows of a network, which the Hodge decomposition splits into gradient and cyclic parts. A ring
of four nodes with a chord bounds two triangles.

```python continuation
import networkx as nx

from skcomplex.components.spaces import NetworkSpace

ring = nx.cycle_graph(4)
ring.add_edge(0, 2)
CellComplexSpace(NetworkSpace(ring)).prepare().hyperedges_
```

Without given faces, the space takes a minimum cycle basis, here the triangles `(0, 1, 2)` and `(0, 2, 3)`.

A mesh of triangles or tetrahedra is a cell complex too, built from the points and cells of a scikit-fem mesh. Its nodes
hold the members of a field, its edges are the sides of the cells, and its faces their triangles. Heat leaves an
L-shaped machine part whose walls are held at zero.

```python continuation fixture:extra_finite_elements
import skfem

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.systems import System
from skcomplex.types import Role


class Conduction(Interaction):
    def __init__(self, label, *, target: Role = 'bracket', D=1.0):
        super().__init__(label)
        self.target = target
        self.D = D

    def _prepare(self, s):
        super()._prepare(s)
        u = s.get_value(f'{self.target}.u')
        self.laws_ = [DynamicLaw(target=u.diff(s.get_value('time')), rate=s.get_value('D') * laplacian(u))]


shape = skfem.MeshTri.init_lshaped().refined(1)
mesh = CellComplexSpace(points=shape.p, cells=shape.t, boundary={'u': ('fixed', 0.0)})
bracket = Element('bracket', states={'u': 1.0}, space=mesh)
system = System(components=[bracket, Conduction('conduction')]).prepare()
system.simulate(horizon=np.arange(3) * 0.5).get_values('bracket.u').max(axis=1).round(3).tolist()
```

The hottest node falls from 1 to 0.013 after half a time unit, and after one unit it rounds to 0.

In hydrology the same class holds a block of an aquifer cut into tetrahedra, through which groundwater seeps.

```python continuation fixture:extra_finite_elements
import numpy as np

block = skfem.MeshTet.init_tensor(*[np.linspace(0.0, 1.0, 3)] * 3)
aquifer = CellComplexSpace(points=block.p, cells=block.t).prepare()
aquifer.size_, aquifer.n_dim_
```

The block has 27 nodes in three dimensions.

The space is a network whose edges are the oriented links and whose hyperedges are the oriented faces. The law utilities
`exterior_derivative`, `codifferential`, and `hodge_star` read its incidence matrices and its Hodge stars, the ratios of
dual to primal cell volumes, so the laws of discrete exterior calculus compile to sparse products. A field on a mesh
takes the finite-element discretization. Its stiffness and mass matrices come from scikit-fem, so `laplacian(u)` becomes
a sparse product, and the fixed values of the argument `boundary` hold at the nodes of `boundary_nodes_`. A state
without a fixed value has zero flux through the edge.

An `Element` on `complex.get_cells('edges')` holds a value per link, and one on `complex.get_cells('hyperedges')` a
value per face.
`Neighborhood('coface')` reads the faces around each link, as the action of a gauge field on its links does. An
`Element` with `space=` a mesh holds a field on its nodes, with the same laws as on a lattice.

### Errors

It takes exactly one source, a square lattice, a network, or the points and cells of a mesh, and it has no layers. Cells
of degree 3 take part in incidence only, since a group lives on sites, edges, or hyperedges. A mesh does not change
during a run, and a field on it is solved by finite elements. A triangular lattice raises a `SpaceError` in `prepare`.

```python continuation fixture:extra_finite_elements
from skcomplex.errors import SpaceError

try:
    CellComplexSpace(LatticeSpace((3, 3), geometry='triangular')).prepare()
except SpaceError as error:
    message = str(error)
message
```

The message reads "The space of CellComplexSpace 'space' is a lattice, so it must be square and take no faces, which the
lattice gives." The fix is a square lattice, or a `NetworkSpace` of the triangular graph with its faces given as node
cycles.

### In other fields

A field names the complex after its use, such as the links of a gauge theory on a square lattice of a given side.

```python continuation fixture:extra_finite_elements
class GaugeLatticeSpace(CellComplexSpace):
    def __init__(self, side=8, *, label='links'):
        super().__init__(LatticeSpace((side, side)), label=label)


len(GaugeLatticeSpace(4).prepare().hyperedges_)
```

Another builds the mesh of its domain, such as an L-shaped plate refined a given number of times.

```python continuation fixture:extra_finite_elements
class PlateSpace(CellComplexSpace):
    def __init__(self, refinements=2, *, label='plate'):
        plate = skfem.MeshTri.init_lshaped().refined(refinements)
        super().__init__(points=plate.p, cells=plate.t, label=label)


PlateSpace(1).prepare().size_
```

See its [fact sheet](../../../components/spaces.md#cellcomplexspace) and its [API
entry][skcomplex.components.spaces.CellComplexSpace].

## PhaseSpace

A `PhaseSpace` pairs every position of a lattice with a value on one or more extra axes, called class axes, such as
velocity. A class axis is a range cut into equal cells. In the kinetic theory of gases a density varies over the
position and the velocity of the molecules.

```python
from skcomplex.components.spaces import LatticeSpace, PhaseSpace

gas = PhaseSpace(LatticeSpace((16,), spacing=0.5), [('v', 32, -4.0, 4.0, False)]).prepare()
gas.size_, gas.shape_, gas.coordinates_['v'][:2].round(3).tolist()
```

The space has 512 sites, 16 positions times 32 velocities, and the first velocity cells are centred at -3.875 and
-3.625.

In biology bacteria are counted over position and swimming direction. A direction is an angle, so its axis is periodic.

```python continuation
import math

direction = ('angle', 8, 0.0, 2 * math.pi, True)
bacteria = PhaseSpace(LatticeSpace((10,)), [direction]).prepare()
bacteria.size_, bacteria.axes_periodic_
```

The 80 sites have a periodic position axis, from the ring of the lattice, and a periodic angle axis.

The position axes come first, so the sites of one position come one after the other. An `Element` on the space holds one
density per site, and its laws read `coordinate('v')`, the velocity of the site, for streaming. Moments such as the
density at each position, `moment(u, 0, axes=('v',))`, reduce over the class axes.

The usual partners are an `Element` on the space with the finite-volume discretization, a rate of a divergence,
`DynamicLaw(target=u, rate=-divergence(flux))`, for streaming and forces, and a rate for collisions. A phase space whose
class axes are frequencies that sum to at most one, as in the [trimorphic multilevel
selection](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/cooperation/plot_trimorphic_multilevel_selection.py)
of the gallery, cuts the cells along its slanted face.

### Errors

The number of sites is the product of the sizes of all axes, so it grows fast. The argument `limit` guards memory, and
`prepare` raises a `PhaseSpaceTooLargeError` above it.

```python continuation
from skcomplex.errors import PhaseSpaceTooLargeError

try:
    PhaseSpace(LatticeSpace((100, 100)), [('v', 64, -4.0, 4.0, False)], limit=100_000).prepare()
except PhaseSpaceTooLargeError as error:
    message = str(error)
message
```

The message reads "PhaseSpace 'space' would take 640000 sites, above its limit of 100000." The fix is fewer cells per
axis, or a higher `limit` when the memory allows.

### In other fields

A field names the class axis, such as the velocity of the molecules of a gas in one dimension.

```python continuation
class VelocitySpace(PhaseSpace):
    def __init__(self, positions=32, velocities=64, *, speed=6.0, label='gas'):
        super().__init__(LatticeSpace((positions,)), [('v', velocities, -speed, speed, False)], label=label)


VelocitySpace(8, 16).prepare().shape_
```

See its [fact sheet](../../../components/spaces.md#phasespace) and its [API
entry][skcomplex.components.spaces.PhaseSpace].

## CellSpace

A `CellSpace` is the space of the cells of another space, such as the edges of a network. A space gives its cells with
`get_cells`, and a component takes them as its `space`. An element on cells holds one member per cell, and an interaction
on cells runs its laws once per cell and reads the members at the positions of the cell with `get_value(path, at=...)`.
A flow of heat runs along the four edges of a ring of four rooms, from the warm room to its neighbours.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def conduct(system):
    source, target = system.get_value('rooms.u', at='source'), system.get_value('rooms.u', at='target')
    return [
        DynamicLaw(target=system.get_value('rooms.u', at='source', order=1), rate=target - source),
        DynamicLaw(target=system.get_value('rooms.u', at='target', order=1), rate=source - target),
    ]


ring = NetworkSpace(nx.cycle_graph(4))
rooms = Element('rooms', states={'u': [20.0, 10.0, 10.0, 10.0]}, constants={'n_members': 4})
heat = Interaction('heat', space=ring.get_cells('edges'), laws=conduct)
system = System(components=[rooms, heat], space=ring).prepare()
system.simulate(horizon=5.0).get_values('rooms.u')[-1].round(2).tolist()
```

The four rooms end at 12.5 degrees, the mean of their start. The kinds of cells are `'sites'`, `'edges'`,
`'hyperedges'`, the name of a layer, `'neighborhoods'`, `'partition'`, and `'pairs'`.

### Errors

Edges, hyperedges, and layers need a network space, and `prepare` raises a `SpaceError` for the edges of a lattice.

```python continuation
from skcomplex.components.spaces import LatticeSpace
from skcomplex.errors import SpaceError

links = Element('links', constants={'w': 1.0}, space=LatticeSpace((3, 3)).get_cells('edges'))
try:
    System(components=[links]).prepare()
except SpaceError as error:
    message = str(error)
message
```

The message reads "The cells 'edges' of a LatticeSpace need a network space, which has edges." The fix is a
`NetworkSpace` built on the graph of the lattice, such as `NetworkSpace(nx.grid_2d_graph(3, 3)).get_cells('edges')`.

## BaseSpace

`BaseSpace` is the base of every space. A new kind of structure that members sit on, beyond lattices, networks,
continuous boxes, and meshes, derives from it and answers the hooks the engine reads, such as the neighbours of a site.
A space with sites says so with `_has_sites`, and the solvers, local laws, and reductions over neighbours then read it
as they read a lattice. The Cayley graph of a group is such a space, written outside the package as the
[`CayleySpace`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/computer_science/automata/_cayley.py)
of the gallery.

```python
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, LatticeSpace

issubclass(LatticeSpace, BaseSpace), issubclass(ContinuousSpace, BaseSpace)
```

See its [fact sheet](../../../components/spaces.md#basespace) and its [API
entry][skcomplex.components.spaces.BaseSpace].

## Neighborhood

A `Neighborhood` picks the members a law reads around a member. Its `kind` says who counts as a neighbour, and its
`kind_params` hold the arguments of that kind, as `metric_params` hold those of `metric` in scikit-learn. An argument
left out takes its default, and `label` names the neighbourhood. The kinds are `'lattice'`, `'adjacency'`, `'coface'`,
`'radius'`, `'nearest'`, and `'delaunay'`, and the subsections below take them in turn.

```python
from skcomplex.components.spaces import Neighborhood

Neighborhood('radius', {'radius': 1.0})
```

The repr shows the kind and its arguments, `Neighborhood(kind='radius', kind_params={'radius': 1.0})`. A field names its
neighbourhood with a kind, arguments, and a label, such as the seven nearest birds that a starling follows,
`Neighborhood('nearest', {'k': 7}, label='starlings')`, rather than with a new class.

### Errors

The kind is one of the names above, and every argument belongs to the kind. `prepare` raises a `ValidationError`
otherwise.

```python continuation
from skcomplex.errors import ValidationError

try:
    Neighborhood('ring').prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The kind of Neighborhood 'neighborhood' is 'ring'. Use one of radius, nearest, delaunay, adjacency,
coface, lattice." An argument of another kind, such as `Neighborhood('nearest', {'radius': 1})`, raises an error that
names the arguments the kind takes, here `k` and `center`.

### Lattice

The kind `'lattice'` takes any list of lattice offsets, in the order a law receives their values. Rule 90 of an
elementary cellular automaton reads the left and the right neighbour of each cell and returns their sum modulo 2.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

cells = Element('cells', states={'c': [0, 0, 0, 1, 0, 0, 0]}, space=LatticeSpace(7))
sides = Neighborhood('lattice', {'offsets': [(-1,), (1,)]})
parity = lambda left, right, **kwargs: (left + right) % 2
rule90 = Interaction(
    'rule90',
    laws=lambda s: [DynamicLaw(target=s.get_value('cells.c'), update=parity, update_params={'neighborhood': sides})],
)
system = System(components=[cells, rule90]).prepare()
system.simulate(horizon=2).get_values('cells.c').astype(int).tolist()
```

The rows are those of rule 90 in the `LatticeSpace` section, written here with the two offsets in a chosen order.

In a model of advection a pulse of pollutant moves one cell downstream at every step. The law reads only the upwind
cell, the cell at offset -1.

```python continuation
river = Element('river', states={'c': [0, 1, 1, 0, 0, 0]}, space=LatticeSpace(6))
upwind = Neighborhood('lattice', {'offsets': [(-1,)]})
flow = Interaction(
    'flow',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('river.c'),
            update=lambda upstream, **kwargs: upstream,
            update_params={'neighborhood': upwind},
        )
    ],
)
system = System(components=[river, flow]).prepare()
system.simulate(horizon=2).get_values('river.c').astype(int).tolist()
```

The pulse of two cells moves one cell to the right at each step.

`prepare` stores the offsets as tuples of integers in `offsets_`. The space builds the table of the neighbour of every
site at every offset, following its boundary, and the law receives one array per offset.

It fills the same places as the kind `'radius'` on a lattice, a local law
`DynamicLaw(update=..., update_params={'neighborhood': ...})` and the `neighbors` reduction on a `LatticeSpace`.

#### Errors

Every offset has the number of dimensions of the lattice, and `prepare` raises a `ValidationError` for offsets of
different lengths.

```python continuation
from skcomplex.errors import ValidationError

try:
    Neighborhood('lattice', {'offsets': [(-1,), (1, 0)]}).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The offsets of Neighborhood 'neighborhood' have different numbers of dimensions. Give every offset
the same number." The fix is `[(-1,), (1,)]` on a line, or `[(-1, 0), (1, 0)]` on a grid.

### Adjacency

The kind `'adjacency'` takes the nodes joined to a node by the edges of a network, so each node may have a different
number of neighbours. People in a line of contacts catch a disease when any contact is infected.

```python
import networkx as nx
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.systems import System


def catch(infected, *contacts, **kwargs):
    return np.maximum(infected, sum(contacts) > 0)


def spread_over(neighborhood):
    return lambda s: [
        DynamicLaw(target=s.get_value('people.x'), update=catch, update_params={'neighborhood': neighborhood}),
    ]


people = Element('people', states={'x': [1, 0, 0, 0, 0]}, space=NetworkSpace(nx.path_graph(5)))
spread = Interaction('spread', laws=spread_over(Neighborhood('adjacency', {'center': True})))
system = System(components=[people, spread]).prepare()
system.simulate(horizon=2).get_values('people.x').astype(int).tolist()
```

With `center=True` the law receives the node itself first. The infection moves one person along the line at every step.

At work the same people have other contacts. A layer adds the network of colleagues over the same nodes, and the
neighbourhood reads it by its label.

```python continuation
office = nx.empty_graph(5)
office.add_edges_from([(0, 4), (4, 3)])
town = NetworkSpace(nx.path_graph(5), layers={'work': office})
colleagues = Element('people', states={'x': [1, 0, 0, 0, 0]}, space=town)
at_work = Neighborhood('adjacency', {'center': True, 'layer': 'work'})
spread = Interaction('spread', laws=spread_over(at_work))
system = System(components=[colleagues, spread]).prepare()
system.simulate(horizon=2).get_values('people.x').astype(int).tolist()
```

At work the infection goes from person 0 to person 4 and then to person 3, along the edges of the layer.

The space gives the neighbours of every node from its adjacency in compressed sparse row form. A local law receives
their values padded to the largest degree with the value `fill` of the network. The default fill is 0, so a sum is not
changed by the padding.

It is the neighbourhood of a local law on a `NetworkSpace`, and the default of the `neighbors` reduction on a network.

#### Errors

It reads a network, not a lattice, and a local law on a lattice raises a `ValidationError` when it is given one.

```python continuation
from skcomplex.errors import ValidationError

row = Element('people', states={'x': [1, 0, 0, 0, 0]}, space=LatticeSpace(5))
spread = Interaction('spread', laws=spread_over(Neighborhood('adjacency')))
try:
    System(components=[row, spread]).prepare().simulate(horizon=1)
except ValidationError as error:
    message = str(error)
message
```

The message says that a lattice reads a lattice neighbourhood of offsets, but was given an adjacency neighbourhood. The
fix is the kind `'radius'` on a lattice, or a `NetworkSpace` for the adjacency.

### Coface

The kind `'coface'` takes the cells of the next degree that contain a cell: the faces around a link, or the links at a
site. A state on the links of a network sums the circulation around the faces that contain each link. The circulation of
a face is the oriented sum of the link values around it, which `exterior_derivative` gives.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import exterior_derivative, neighbors
from skcomplex.components.spaces import CellComplexSpace, Neighborhood, NetworkSpace
from skcomplex.systems import System

ring = nx.cycle_graph(4)
ring.add_edge(0, 2)
links = CellComplexSpace(NetworkSpace(ring)).get_cells('edges')
flows = Element('flows', states={'n': 0.0}, constants={'a': [1, 0, 0, 0, 0]}, space=links)
cofaces = Neighborhood('coface')
circulation = lambda s: neighbors(exterior_derivative(s.get_value('flows.a')), kind='sum', neighborhood=cofaces)
around = Interaction('around', laws=lambda s: [DynamicLaw(target=s.get_value('flows.n'), update=circulation(s))])
system = System(components=[flows, around]).prepare()
system.simulate(horizon=1).get_values('flows.n')[-1].tolist()
```

A unit of flow runs on the first edge, from node 0 to node 1, so only the triangle `(0, 1, 2)` circulates. Its three
edges, the first, third, and fourth, read 1, and the two edges of the other triangle read 0.

On a periodic square lattice of a gauge theory every link lies on two plaquettes. A sum of 1 over the cofaces counts
them.

```python continuation
from skcomplex.components.spaces import LatticeSpace

def counting_cofaces(group):
    return lambda s: [
        DynamicLaw(target=s.get_value(f'{group}.n'), update=neighbors(1.0, kind='sum', neighborhood=cofaces)),
    ]


links = Element('links', states={'n': 0.0}, space=CellComplexSpace(LatticeSpace((3, 3))).get_cells('edges'))
count = Interaction('count', laws=counting_cofaces('links'))
counts = System(components=[links, count]).prepare().simulate(horizon=1)
set(counts.get_values('links.n')[-1].tolist())
```

Every one of the 18 links reads 2.

The cell complex stores `cofaces_`, the cofaces of every cell with their orientations. The reduction runs over them, and
inside it `exterior_derivative` is the oriented sum around the one coface. Every coface counts with weight one.

It needs a `CellComplexSpace`, and an element on its edges or sites. The Wilson action of a lattice gauge field reads
it, and so may an update or a rate law of any value on the links.

#### Errors

It reads the cells of the next degree only, so the cells of the same degree need the kind `'adjacency'`. Outside a cell
complex the run raises a `ValidationError`.

```python continuation
from skcomplex.errors import ValidationError

nodes = Element('nodes', states={'n': 0.0}, space=NetworkSpace(ring))
count = Interaction('count', laws=counting_cofaces('nodes'))
try:
    System(components=[nodes, count]).prepare().simulate(horizon=1)
except ValidationError as error:
    message = str(error)
message
```

The message says that the reduction over `Neighborhood('coface')` needs a `CellComplexSpace`, but the group lives on a
`NetworkSpace`. The fix is to wrap the network in a `CellComplexSpace`.

### Radius

The kind `'radius'` takes the members within a distance `radius` of each member under a `metric`. In a continuous space
they are the members whose positions lie within the radius, so the number of neighbours varies. In the Vicsek model
birds align with the flockmates they see within a range. Each bird counts the birds within one unit.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def counting(neighborhood):
    return lambda s: [DynamicLaw(target=s.get_value('flock.seen'), update=neighbors(1.0, neighborhood=neighborhood))]


birds = {'x': [1.0, 1.5, 2.0, 6.0, 9.8], 'y': [1.0, 1.0, 1.2, 6.0, 1.0], 'seen': 0.0}
sky = ContinuousSpace(extent=(10.0, 10.0))
flock = Element('flock', states=birds, constants={'n_members': 5}, space=sky)
sight = Interaction('sight', laws=counting(Neighborhood('radius', {'radius': 1.0})))
system = System(components=[flock, sight]).prepare()
system.simulate(horizon=1).get_values('flock.seen')[-1].tolist()
```

The middle bird of the three on the left sees both others, the outer two see only the middle one, and the last two birds
see nobody.

In physics atoms interact with every atom within a cutoff, and in a periodic box the distance is that of the nearest
periodic image. With a cutoff of 1.5 the atom at `x = 9.8` reaches the atom at `x = 1.0` across the wall.

```python continuation
crystal = ContinuousSpace(extent=(10.0, 10.0), boundary='periodic')
atoms = Element('flock', states=birds, constants={'n_members': 5}, space=crystal)
cutoff = Interaction('cutoff', laws=counting(Neighborhood('radius', {'radius': 1.5})))
system = System(components=[atoms, cutoff]).prepare()
system.simulate(horizon=1).get_values('flock.seen')[-1].tolist()
```

The first atom now reaches three others, the atom at `x = 9.8` among them, and that atom reaches the first.

On a lattice it takes the offsets within the radius under the metric, in as many dimensions as the lattice has. The
Manhattan metric of radius 1 gives the four sites of the von Neumann neighbourhood, and the Chebyshev metric the eight
of the Moore neighbourhood. In a sandpile a site with four grains or more topples, sends one grain to each of its four
neighbours, and grains that leave the grid are lost.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System


def topple(height, *neighbours, **kwargs):
    return height - 4 * (height >= 4) + sum(neighbour >= 4 for neighbour in neighbours)


board = LatticeSpace((3, 3), boundary='fixed')
pile = Element('pile', states={'h': [0, 0, 0, 0, 4, 0, 0, 0, 0]}, space=board)
cross = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
toppling = Interaction(
    'toppling',
    laws=lambda s: [DynamicLaw(target=s.get_value('pile.h'), update=topple, update_params={'neighborhood': cross})],
)
sandpile = System(components=[pile, toppling]).prepare()
sandpile.simulate(horizon=1).get_values('pile.h')[-1].reshape(3, 3).tolist()
```

With `center=True` the law receives the site itself before its four neighbours. The centre topples, and each of its four
neighbours gains one grain.

In a model of opinions each person reads the eight people around them on a grid, as in the voter model. Under a majority
rule a person takes the opinion of more than half of them, and keeps their own on a tie.

```python continuation
import numpy as np


def majority(opinion, *neighbours, **kwargs):
    votes = sum(neighbours)
    return np.where(votes > 4, 1.0, np.where(votes < 4, 0.0, opinion))


camps = [1, 1, 0, 0] * 4
camps[5] = 0
people = Element('people', states={'o': camps}, space=LatticeSpace((4, 4)))
moore = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev', 'center': True})
vote = Interaction(
    'vote',
    laws=lambda s: [DynamicLaw(target=s.get_value('people.o'), update=majority, update_params={'neighborhood': moore})],
)
opinions = System(components=[people, vote]).prepare().simulate(horizon=1)
opinions.get_values('people.o')[-1].reshape(4, 4).astype(int).tolist()
```

The person at site 5, alone in their camp, joins the camp of the left half after one step.


In a continuous space, at every evaluation the engine finds the pairs of members within the radius from their current
position states, so the neighbours follow the members as they move. An `angle` below $\pi$ keeps only the neighbours
inside a cone around the direction of each member, a field of view. On a lattice the engine asks for the offsets in the
dimensions of the lattice, in lexicographic order for the Euclidean, Manhattan, and Chebyshev metrics and ring by ring
for the hexagonal one, with the site first when `center` is set. The lattice turns them into a table of the neighbour of
every site in every slot, and a law receives the values in that order. The sandpile law above receives the site first,
at `(0, 0)`, and its four neighbours in lexicographic order.

It is the neighbourhood of local laws, of the `neighbors` reduction, of the pairs of an interaction whose space it is, and
of the hyperedges of a continuous space. Its partners are groups with positions on a `ContinuousSpace`, or elements on
the sites of a `LatticeSpace`. A neighbourhood of one direction, or of an order of its own, such as a cell and its two
neighbours from left to right, needs the kind `'lattice'`.

#### Errors

The radius is positive, and `prepare` raises a `ValidationError` otherwise.

```python continuation
from skcomplex.errors import ValidationError

try:
    Neighborhood('radius', {'radius': 0.0}).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The radius of Neighborhood 'neighborhood' is 0.0. Give a positive radius." The fix is a radius above
zero, such as `1.0`. The half-angle `angle` lies in $(0, \pi]$, so the sight of a bird that sees all but a cone behind
it is `Neighborhood('radius', {'radius': 1.0, 'angle': 3 * math.pi / 4})`.

### Nearest

The kind `'nearest'` takes the `k` members of a continuous space closest to each member, whatever their distance.
Starlings in a flock follow a fixed number of nearest birds. Each bird takes the mean heading of its nearest bird.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def following(k):
    nearest = Neighborhood('nearest', {'k': k})
    heading = lambda s: s.get_value('flock.other').heading
    return lambda s: [
        DynamicLaw(target=s.get_value('flock.heading'), update=neighbors(heading(s), kind='mean', neighborhood=nearest)),
    ]


starlings = {'x': [1.0, 1.5, 2.0, 6.0, 9.8], 'y': [1.0, 1.0, 1.2, 6.0, 1.0], 'heading': [0.0, 0.5, 1.0, 2.0, 3.0]}
sky = ContinuousSpace(extent=(10.0, 10.0))
flock = Element('flock', states=starlings, constants={'n_members': 5}, space=sky)
follow = Interaction('follow', laws=following(1))
system = System(components=[flock, follow]).prepare()
system.simulate(horizon=1).get_values('flock.heading')[-1].tolist()
```

Unlike a radius, the nearest bird always exists, so the lone birds on the right also follow one: the bird at `(6, 6)`
follows the bird at `(2, 1.2)`, and the bird at `(9.8, 1)` follows the bird at `(6, 6)`.

Robots of a swarm align with their two nearest robots, which here means the mean heading of two neighbours.

```python continuation
swarm = Interaction('swarm', laws=following(2))
system = System(components=[flock, swarm]).prepare()
system.simulate(horizon=1).get_values('flock.heading')[-1].tolist()
```

The headings become 0.75, 0.5, 0.25, 2.0, and 1.5. Each of the two lone birds takes the mean of the other lone bird and
the bird at `(2, 1.2)`.

At every evaluation the engine sorts the other members of each member by distance from their current position states, by
the nearest periodic image in a periodic box, and keeps the first `k`. A group of at most `k` other members gives each
member all the others.

It is the neighbourhood of the `neighbors` reduction, on a group with positions in a `ContinuousSpace`.

#### Errors

The number of neighbours is a whole number of at least 1, and `prepare` raises a `ValidationError` otherwise.

```python continuation
from skcomplex.errors import ValidationError

try:
    Neighborhood('nearest', {'k': 2.5}).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The k of Neighborhood 'neighborhood' is 2.5. Give a whole number of neighbours of at least 1." The
fix is `Neighborhood('nearest', {'k': 2})`.

### Delaunay

The kind `'delaunay'` joins two members when their Voronoi cells touch, the regions of the plane closer to each of them
than to any other member. In a tissue each cell pushes on the cells that touch it. Four cells sit at the corners of a
square and one at its centre.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, LatticeSpace, Neighborhood
from skcomplex.systems import System


def touching(group, neighborhood):
    count = neighbors(1.0, neighborhood=neighborhood)
    return lambda s: [DynamicLaw(target=s.get_value(f'{group}.touching'), update=count)]


cells = {'x': [0.5, 1.5, 1.5, 0.5, 1.0], 'y': [0.5, 0.5, 1.5, 1.5, 1.0], 'touching': 0.0}
dish = ContinuousSpace(extent=(2.0, 2.0))
tissue = Element('tissue', states=cells, constants={'n_members': 5}, space=dish)
touch = Interaction('touch', laws=touching('tissue', Neighborhood('delaunay')))
system = System(components=[tissue, touch]).prepare()
system.simulate(horizon=1).get_values('tissue.touching')[-1].tolist()
```

Each corner touches its two neighbouring corners and the centre, and the centre touches all four corners.

Bubbles of a foam share walls in the same way. With `center=True` each bubble also counts itself, as a mean over a
bubble and its neighbours needs.

```python continuation
foam = Interaction('foam', laws=touching('tissue', Neighborhood('delaunay', {'center': True})))
system = System(components=[tissue, foam]).prepare()
system.simulate(horizon=1).get_values('tissue.touching')[-1].tolist()
```

Each count grows by one: 4 for every corner and 5 for the centre.

At every evaluation the engine triangulates the current positions with SciPy, so the neighbours follow moving members.
In a periodic box the triangulation covers the periodic images. The neighbourhood runs on the NumPy backend only.

It is the neighbourhood of the `neighbors` reduction, on a group with positions in a `ContinuousSpace`.

#### Errors

A group with too few members to triangulate gives each member all the others. On a lattice or a network the run raises a
`ValidationError`, since members there have no positions to triangulate.

```python continuation
from skcomplex.errors import ValidationError

row = Element('row', states={'touching': 0.0}, space=LatticeSpace(4))
touch = Interaction('touch', laws=touching('row', Neighborhood('delaunay')))
try:
    System(components=[row, touch]).prepare().simulate(horizon=1)
except ValidationError as error:
    message = str(error)
message
```

The message says that the reduction over `Neighborhood('delaunay')` needs a `ContinuousSpace`, but the group lives on a
`LatticeSpace`. The fix is a continuous space, or `neighborhood=None` for the neighbours of the lattice.

See its [fact sheet](../../../components/spaces.md#neighborhood) and its [API
entry][skcomplex.components.spaces.Neighborhood].

## BaseNeighborhood

`BaseNeighborhood` is the base of every neighbourhood. A new way of choosing the members around a member derives from
it, and the space that reads it decides which kinds it accepts. A neighbourhood of fixed slots, such as the words of the
memory set of the gallery's
[`MemoryNeighborhood`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/computer_science/automata/_cayley.py),
gives them with `_get_slots` and names the spaces it is read on with `_get_spaces`.

```python
from skcomplex.components.spaces import BaseNeighborhood, Neighborhood

issubclass(Neighborhood, BaseNeighborhood)
```

See its [fact sheet](../../../components/spaces.md#baseneighborhood) and its [API
entry][skcomplex.components.spaces.BaseNeighborhood].
