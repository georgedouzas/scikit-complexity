# Groups of many elements

Many systems are made of many identical elements, such as the molecules of a gas, the cars on a road, or the neurons
of a network. A group holds them in one [`Element`](../core_components/elements.md#element) with `n_members`, and its
laws, written once for one member, run over all members with array operations.

The 1000 atoms of a gas coast in a unit box, a [`ContinuousSpace`](../core_components/spaces.md#continuousspace) with
reflecting walls. Each atom has a position `x` in the plane, and the law $x'' = 0$ gives it the velocity `x'` as a
state too, which starts at random like the position.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import System

rng = np.random.default_rng(0)
values = {'x': rng.uniform(0, 1, (1_000, 2)), "x'": rng.normal(0, 1, (1_000, 2))}
box = ContinuousSpace(extent=(1.0, 1.0), boundary='reflecting')
coast = Interaction(
    'coast', laws=lambda s: [DynamicLaw(target=s.get_value('gas.x').diff(s.get_value('time'), 2), rate=0.0)]
)
gas = System(components=[Element('gas', states=values, constants={'n_members': 1_000}, space=box), coast]).prepare()
trajectory = gas.simulate(horizon=0.5)
trajectory.get_values('gas.x').shape
```

The positions hold 51 frames of 1000 atoms in two dimensions. Every value of a group is an array with one row per
member, or one value that every member shares, and the group compiles once whatever its size. Its values go by the
path of the group, such as `gas.x` with the shape `(1000, 2)`. An interaction whose [role](../glossary.md#role) binds a
group applies its laws to every member. A group constant takes one value that every member shares, or one value per
member, and drive data of `simulate` set it in the same way. The gallery script of the [ideal gas][ideal-gas] runs
such a gas at a given temperature.

## Reductions over a group

A reduction is a quantity of the whole group that the law of a member reads, such as its total, its mean, or the
number of members above a threshold. Each of 50 units relaxes toward the hyperbolic tangent of the group total.

```python
import numpy as np
from sage.all__sagemath_symbolics import tanh

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System


def relax(s):
    x = s.get_value('units.x')
    return [DynamicLaw(target=x.diff(s.get_value('time')), rate=-x + tanh(reduction(x)))]


units = Element('units', states={'x': np.linspace(-1, 1, 50)}, constants={'n_members': 50})
system = System(components=[units, Interaction('relax', laws=relax)]).prepare()
system.simulate(horizon=np.arange(5) * 0.5).get_values('units.x')[-1, :3].round(3).tolist()
```

The first three units end at -0.861, -0.855, and -0.85 at time 2. The initial values sum to zero up to a rounding
error of about `4e-15`, but this balance is unstable. Each unit feeds the total back to all 50, so the error grows, the
total turns strongly negative, and every unit is pulled toward -1.

`reduction` of `skcomplex.components.laws.utils`, with the kinds `'sum'`, `'mean'`, `'max'`, `'min'`, `'var'`, and
`'count'`, reduces an expression over the members of a group inside any law. Inside the reduction, the symbols of a
member stand for the reduced member. Outside it, they stand for the reading member. So
`rate=-x + tanh(reduction(x))` reads the group total in the law of every member, and `system.equations_` shows it as
`{'units.x[i]': '-units.x[i] + tanh(sum(units.x))'}`. A reduction is computed once each time the laws are evaluated,
before the laws of the members, at a cost linear in the size of the group.

Reductions also take weights and nest. Replicator dynamics, where the share of each strategy grows by how much its
payoff beats the mean payoff, needs both. A population plays two strategies, with a payoff matrix in which each strategy
does better against the other.

```python continuation
from skcomplex.types import Role

payoff = np.array([[-0.5, 2.0], [0.0, 1.0]])


class Replication(Interaction):
    def __init__(self, label, *, population: Role = 'population'):
        super().__init__(label)
        self.population = population

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.population}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=x * (reduction(x, weights=payoff) - reduction(x * reduction(x, weights=payoff))),
            )
        ]


population = Element('population', states={'x': [0.1, 0.9]}, constants={'n_members': 2})
game = System(components=[population, Replication('replication')]).prepare()
game.simulate(horizon=np.arange(41.0)).get_values('population.x')[-1].round(3).tolist()
```

The shares settle at 0.667 and 0.333, where the two payoffs $-0.5 x_1 + 2 x_2$ and $x_2$ are equal. The mean payoff
nests one reduction in another, and the inner one is computed first.

`weights` gives the kinds `'sum'` and `'mean'` a constant matrix, a NumPy array or a SciPy sparse matrix, with one row
per reading member and one column per reduced member, so member $i$ reads $\sum_j W_{ij} x_j$. A vector with one weight
per reduced member is a row that every reading member shares. A constant of matrix shape, such as `weights=s.get_value('W')`, gives
weights that drive data, experiments, or training change, as [Shaped constants](#shaped-constants) shows. A condition in
`where` keeps only the members that meet it, such as `reduction(1, kind='count', where=x > 0.5)`, and a reduction that
keeps no member is 0. `over` names the group read whole, such as `over=s.get_value('neurons')`, when the expression reads no
symbol of it.

A reduction reads one group, and an expression that reads two groups raises an error. Outside reductions an
interaction reads its groups member by member, which needs groups of one size, so it reads a group of another size
only through reductions. A single element bound next to a group receives the sum over the members, unless its law
reads the group only through reductions. A law that sets a single element from reductions alone runs once, not once
per member. Discrete maps read the reductions at step $n$, jumps after every event, and events at the state they
receive.

### Element sets

An interaction also takes a list of single elements by their labels and sets one law per element, each element
keeping its own value names. Three named units grow logistically and inhibit each other with the strength `beta` of 2.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


class Inhibition(Interaction):
    def __init__(self, label, *, units: list[str], beta=2.0):
        super().__init__(label)
        self.units = units
        self.beta = beta

    def _prepare(self, s):
        super()._prepare(s)
        xs = [s.get_value(f'{unit}.x') for unit in self.units]
        beta, total = s.get_value('beta'), sum(xs)
        self.laws_ = [DynamicLaw(target=x, rate=x * (1 - x) - beta * x * (total - x)) for x in xs]


network = System(
    components=[
        *[Element(f'unit_{index}', states={'x': 0.1 * (index + 1)}) for index in range(3)],
        Inhibition('inhibition', units=['unit_0', 'unit_1', 'unit_2']),
    ],
).prepare()
(network.simulate(horizon=np.arange(31.0)).states[-1].round(3) + 0.0).tolist()
```

The unit that starts highest, `unit_2`, ends at 1.0 and the other two at 0.0. Strong mutual inhibition lets one winner
take all.

## Shaped constants

A constant of an interaction given as an array keeps its shape, such as a weight matrix with one row per target member
and one column per source member. Three cells relax toward weighted sums of two inputs, and drive data double the
weights at time 20.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import contraction, reduction
from skcomplex.systems import System
from skcomplex.types import Role


class Drive(Interaction):
    def __init__(self, label, *, target: Role, source: Role, W=0.0):
        super().__init__(label)
        self.target = target
        self.source = source
        self.W = W

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=-x + reduction(s.get_value(f'{self.source}.x'), weights=s.get_value('W')),
            )
        ]


W = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 2.0]])
system = System(
    components=[
        Element('cells', states={'x': 0.0}, constants={'n_members': 3}),
        Element('inputs', constants={'x': [1.0, 2.0], 'n_members': 2}),
        Drive('drive', target='cells', source='inputs', W=W),
    ],
).prepare()
trajectory = system.simulate(np.arange(401) * 0.1, data={'drive.W': ([20.0], [2 * W])})
trajectory.get_values('cells.x')[200].round(3).tolist(), trajectory.get_values('cells.x')[-1].round(3).tolist()
```

At time 20 the cells sit at 1.0, 1.5, and 4.0, the products of `W` with the inputs 1 and 2. At time 40, after the
doubling, they sit at 2.0, 3.0, and 8.0. A shaped constant works like any other constant. Trajectories read it with
its shape, so `trajectory.get_values('drive.W')` has the shape `(401, 3, 2)`, and drive data and experiments set it
with its shape. A [training](learning_by_gradient_steps.md) trains it when its solver names it in `trained`.

### Coupling tensors

An array with $k$ indices, one per member, couples the members of a group by a tensor of order $k$.
`contraction(T, a, b)` of `skcomplex.components.laws.utils` gives $\sum_{jk} T_{ijk} a_j b_k$ for every member $i$,
with one expression for every index after the first. Four species grow logistically and compete in triplets, every
triplet with the coefficient $-1$.

```python continuation
class Triplets(Interaction):
    def __init__(self, label, *, target: Role, T=0.0):
        super().__init__(label)
        self.target = target
        self.T = T

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        competition = contraction(s.get_value('T'), x, x) / reduction(1, kind='count', over=s.get_value(self.target))
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time')), rate=x * (1 - x) + x * competition)]


species = Element('species', states={'x': 0.1}, constants={'n_members': 4})
triplets = Triplets('triplets', target='species', T=-np.ones((4, 4, 4)))
community = System(components=[species, triplets]).prepare()
trajectory = community.simulate(horizon=np.arange(501) * 0.1)
trajectory.get_values('species.x')[-1].round(3).tolist()
```

Every species settles at 0.39. With every coefficient $-1$ the rate is $x (1 - x - 4 x^2)$, whose positive root
$(\sqrt{17} - 1) / 8$ is 0.390. A tensor of order $k$ over $N$ members holds $N^k$ entries, a million for order 3 over
100 members. The [higher-order random community][higher-order-random-lotka-volterra] of the gallery builds the one of
Sidhom and Galla (2024) on such a tensor.

## Variadic roles

A variadic role gives one law any number of inputs, such as a node that sums weighted signals from a chosen list of
other nodes. The node `out` sums two single nodes and the member 3 of a group, with
the weights 1, 1, and 10, through a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) with an `update`. Drive data
set the third weight to 0 from time 1.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class WeightedSum(Interaction):
    def __init__(self, label, *, target: Role, inputs: tuple[Role, ...], weights=1.0):
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.weights = weights

    def _prepare(self, s):
        super()._prepare(s)
        inputs = [s.get_value(f'{label}.x') for label in self.inputs]
        total_input = sum(weight * value for weight, value in zip(s.get_value('weights'), inputs, strict=True))
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), update=total_input)]


summed = System(
    components=[
        Element('a', constants={'x': 1.0}),
        Element('b', constants={'x': 2.0}),
        Element('out', states={'x': 0.0}),
        Element('nodes', constants={'x': [0.0, 1.0, 2.0, 3.0, 4.0], 'n_members': 5}),
        WeightedSum('sum', target='out', inputs=('a', 'b', 'nodes[3]'), weights=[1.0, 1.0, 10.0]),
    ],
).prepare()
trajectory = summed.simulate(np.arange(3.0), data={'sum.weights[2]': ([1.0], [0.0])})
trajectory.get_values('out.x').tolist(), trajectory.get_values('sum.weights')[-1].tolist()
```

The node `out` reads 0, then $1 + 2 + 10 \cdot 3 = 33$, then 3 once the third weight is 0. The weights end at
`[1.0, 1.0, 0.0]`. A role typed `tuple[Role, ...]` binds a tuple of element paths and group members `<group>[<i>]`, and
the laws read each entry by its path, such as `s.get_value(f'{label}.x')`, in the given order. A constant given as a
list, such as `weights=[1.0, 1.0, 10.0]`, holds one value per entry, and the laws read it as a tuple of symbols. Each
entry is the constant `<path>.<name>[<i>]`, which drive data of `simulate` set like any constant.

An element set and a variadic role both bind a list. An element set applies the laws once per element, each element
read like a single element. A variadic role gives one law the whole sequence. The gallery script of the
[yeast cell cycle][yeast] reads the inputs of every node through one variadic role.

An argument typed `WienerProcess` binds a shared noise process instead of a path, as the shared and correlated
noise of [Delays, events, drivers, and noise](delays_events_drivers_and_noise.md) shows.

## Several groups and member offsets

A member offset reads a neighbour in the order of the group, such as the car ahead on a ring road. Twenty cars sit 2.0
apart on a ring of length 40, and each speeds toward a velocity that depends on its headway, the distance to the car
ahead. A push of 0.1 to the first car breaks the even spacing.

```python
import numpy as np
from sage.all__sagemath_symbolics import tanh

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import mod, shift_member
from skcomplex.systems import System
from skcomplex.types import Role


class Following(Interaction):
    def __init__(self, label, *, cars: Role = 'cars', length=40.0):
        super().__init__(label)
        self.cars = cars
        self.length = length

    def _prepare(self, s):
        super()._prepare(s)
        x, v = s.get_value(f'{self.cars}.x'), s.get_value(f'{self.cars}.v')
        headway = mod(shift_member(x, 1) - x, s.get_value('length'))
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time')), rate=v),
            DynamicLaw(target=v.diff(s.get_value('time')), rate=tanh(headway - 2.0) + tanh(2.0) - v),
        ]


positions = np.arange(20) * 2.0 + np.eye(20)[0] * 0.1
cars = Element('cars', states={'x': positions, 'v': 1.0}, constants={'n_members': 20})
ring = System(components=[cars, Following('following', length=40.0)]).prepare()
bool(ring.simulate(horizon=np.arange(51.0)).get_values('cars.v')[-1].std() > 0.1)
```

At time 50 the velocities of the cars differ with a standard deviation above 0.1, so the small push has grown into a
traffic jam.

`shift_member(expression, offset, boundary='periodic', fill=0.0)` reads an expression of a group's members at the
member `offset` places further along the order of the group. Past the ends, `'periodic'` wraps around, `'reflecting'`
mirrors the order, and `'fixed'` reads `fill`. Nested offsets add, and an offset read of a single element raises an
error. The read compiles to an index table of the group, so one kernel runs over every member on the NumPy and the
Numba [backends](../glossary.md#backend).

The ring roads of the gallery, of the [optimal velocity model][optimal-velocity] and of the [intelligent driver
model][intelligent-driver], read the car ahead this way, with `mod` for the headway across the point where positions
wrap.

Roles of one interaction can also bind several groups of one size, and the laws read row `i` of every group together.
Groups of different sizes raise a `RoleError`, since coupling every member of one group with every member of another
is the work of a pair interaction or a reduction.

## Jacobians of reductions

The Jacobian of a system is the matrix of the derivatives of every rate with respect to every state. Implicit solvers
need it, and the library computes it exactly, by the chain rule through the reductions. The 50 units of the first
reduction example give their Jacobian at the initial state.

```python
import numpy as np
from sage.all__sagemath_symbolics import tanh

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.problems import RunState
from skcomplex.systems import System


def relax(s):
    x = s.get_value('units.x')
    return [DynamicLaw(target=x.diff(s.get_value('time')), rate=-x + tanh(reduction(x)))]


units = Element('units', states={'x': np.linspace(-1, 1, 50)}, constants={'n_members': 50})
system = System(components=[units, Interaction('relax', laws=relax)]).prepare()
problem = system.simulate(horizon=1).problem
state = RunState(0.0, problem.initial_state, problem.initial_constants)
jacobian = problem.jacobian.prepare(problem).apply(state).values_
jacobian.shape, problem.jacobian.get_pattern().nnz
```

The Jacobian is a 50 by 50 matrix, and all of its 2500 entries can be nonzero. A reduction makes every reading member
depend on every reduced member, so every reduction $R$ adds the rank-one block
$\frac{\partial F_i}{\partial R} \frac{\partial R}{\partial x_j}$.

`problem.jacobian` of an ODE problem is a kernel. Prepared with the problem and applied to a `RunState`, it sets the
exact Jacobian in `values_` as a SciPy sparse matrix. `problem.jacobian.get_pattern()` gives its sparsity pattern,
which the implicit methods of `ScipyODESolver` receive, as
[Discretizations and stiff solvers](fields.md#discretizations-and-stiff-solvers) shows. When the dense blocks exceed 4
million entries, `get_pattern()` returns `None` and an implicit solver estimates a dense Jacobian.

Mean-field groups are rarely stiff, so an explicit method such as `ScipyODESolver(method='RK45')` suits large groups
with reductions.

`stability` and the other analyses of the vector field in `skcomplex.analysis` expand a group of at most
64 members into one equation per member, with every reduction written as an explicit sum. The fixed points of
replicator dynamics are therefore derived symbolically. A larger group raises an error that states the limit.

## Pair interactions

Forces that depend on the distance between members, such as the forces between the atoms of a liquid, act on pairs. An
[`Interaction`](../core_components/interactions.md#interaction) whose space is
`Neighborhood('radius', {'radius': r})` applies its laws to every pair closer than `r`, reading the two members with
`at='first'` and `at='second'`. A hundred atoms on a square grid of spacing 1.2 interact through the
Lennard-Jones potential $4 (r^{-12} - r^{-6})$, cut off at the distance 2.5. Its force on the first atom of a pair is
$24 (2 r^{-12} - r^{-6}) d / r^2$ for the gap $d$ from the second atom, and the second atom feels the opposite force.

```python
import numpy as np
from sage.all__sagemath_symbolics import sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def lennard_jones(s):
    first, second = s.get_value('atoms.x', at='first'), s.get_value('atoms.x', at='second')
    gap = first - second
    r = sqrt(sum(item**2 for item in gap))
    force = 24 * (2 * r**-12 - r**-6) * gap / r**2
    return [
        DynamicLaw(target=first.diff(s.get_value('time'), 2), rate=force),
        DynamicLaw(target=second.diff(s.get_value('time'), 2), rate=-force),
    ]


side = np.arange(10) * 1.2
positions = np.stack(np.meshgrid(side, side), axis=-1).reshape(-1, 2)
plane = ContinuousSpace(n_dim=2)
atoms = Element('atoms', states={'x': positions}, constants={'n_members': 100}, space=plane)
pairs = Interaction('lj', space=Neighborhood('radius', {'radius': 2.5}), laws=lennard_jones)
liquid = System(components=[atoms, pairs], space=plane).prepare()
liquid.simulate(horizon=np.arange(21) * 0.05).get_values('atoms.x').shape
```

The positions hold 21 frames of 100 atoms in two dimensions. The pairs come from one group, or from the groups bound to
the roles `first` and `second`. The laws read the two members at the positions `at='first'` and `at='second'` and change
both. The laws give the second derivative of the positions, so the velocities `atoms.x'` are states too.

## Boundaries

Walls keep members inside a box. The gas at the top of the page bounces off the walls of its
`ContinuousSpace(boundary='reflecting')`, which mirrors the positions of its elements at the walls and reverses their
velocities `x'`. With `boundary='periodic'` it wraps positions around the box. A wall of your own is a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) with an `update` next to the rates, which corrects the state after
every step. A thousand walkers drift toward 0 with noise, and `DynamicLaw(target=x, update=abs(x))` reflects them at the
wall at 0.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def reflected(s):
    x = s.get_value('walkers.x')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=-0.5),
        DynamicLaw(target=x, noise=1.0),
        DynamicLaw(target=x, update=abs(x)),
    ]


walkers = Element('walkers', states={'x': 0.1}, constants={'n_members': 1000})
wall = Interaction('wall', laws=reflected)
system = System(components=[walkers, wall], random_state=0).prepare()
trajectory = system.simulate(horizon=np.arange(1001) * 0.01)
x = trajectory.get_values('walkers.x')
bool(x.min() >= 0), round(float(x[-1].mean()), 2)
```

No walker goes below 0, and their mean position at time 10 is 0.95, close to the mean 1 of the exponential spread
that a reflected walk with this drift settles into. An `update` of a state that rates or noise also change is a
correction. It sets the state after every internal step of the solver, however long the frame, so a frame never shows
a state that a wall would change. Adaptive solvers find the first time in a step where a wall acts and restart there.
Walls and periodic boxes work for differential equations, stochastic systems, jump processes, and discrete maps.

[ideal-gas]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_ideal_gas.py
[yeast]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_yeast_cell_cycle.py
[optimal-velocity]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/traffic/plot_optimal_velocity.py
[intelligent-driver]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/traffic/plot_intelligent_driver.py
[higher-order-random-lotka-volterra]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_higher_order_random_lotka_volterra.py
