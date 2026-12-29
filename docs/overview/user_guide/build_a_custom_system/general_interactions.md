# General interactions

Many processes share one mechanism, such as a rate, a jump, or a transfer. You pick the law that does what you need,
bind an interaction to your elements, and write the expressions that make it your process. The table lists the
mechanisms and the section that shows each. The gallery holds a recipe class for many of them in
[`shared/general`][general], which you copy into your project.

| Mechanism | Law or binding | Section |
| --- | --- | --- |
| A state changes by a rate, towards a goal, or with noise | `rate` and `noise` of a `DynamicLaw` | [Rates and relaxation](#rates-and-relaxation) |
| A state moves down a potential, or follows a Lagrangian or a Hamiltonian | Rates of derivatives that Sage takes | [Gradients and mechanics](#gradients-and-mechanics) |
| A metric follows the Einstein equations | Rates of second derivatives | [Curved spacetimes](#curved-spacetimes) |
| A quantity of a field is conserved, carried, or spread | The rate `-divergence(flux)` on a finite-volume field | [Conservation laws](#conservation-laws) |
| A state takes steps, searches, or follows a cellular automaton | `update` of a `DynamicLaw` | [Discrete time](#discrete-time) |
| Members couple over a group or over close pairs | `reduction`, and `space=Neighborhood(...)` | [Coupling over a structure](#coupling-over-a-structure) |
| Random events change states by fixed amounts | `jumps` of a `DynamicLaw` | [Jumps](#jumps) |
| A member moves between discrete values | An update with a draw, or a jump | [Transitions between values](#transitions-between-values) |
| States reset when a condition crosses zero | `events` of a `DynamicLaw` | [Crossings and impulses](#crossings-and-impulses) |
| Configurations are sampled by Monte Carlo | `objective` of a `StaticLaw` with a `MetropolisSolver` | [Monte Carlo sampling](#monte-carlo-sampling) |
| A state is set from the time of the step | An update whose value is a Python function | [Updates that read the step](#updates-that-read-the-step) |
| One operation runs as symbolic laws or as agent update functions | `update=expression` or `update=function` | [Agent and symbolic forms](#agent-and-symbolic-forms) |
| Members learn from payoffs | An update of a score | [Learning](#learning) |
| Amounts move between stocks, members form groups, a network rewires | Signed targets, partition views, jumps of counts | [Agents, groups, and exchange](#agents-groups-and-exchange) |
| Laws use Hill functions, pulses, or group reductions | `skcomplex.components.laws.utils` | [Law utilities](#law-utilities) |
| A field carries a tensor | `Tensor` in `Annotated` | [Tensor fields](#tensor-fields) |

A component of your own that only one field needs is a subclass of `Interaction` kept beside the systems that use it,
as [Extend the library](../extend_the_library.md#where-a-new-component-goes) explains. The growth, predation, and death
of the hares and lynxes of [Build a custom system](index.md) are three such interactions, which the gallery keeps in
[`shared/biology/populations`][populations].

## Elements of an interaction

A general interaction acts on any [`Element`](../core_components/elements.md#element) that has the values it reads. A
subclass of `Element` lists its values as the arguments of its `__init__`, with their allowed values in `Annotated`, as
[Defining elements](defining_elements.md) shows. `Element(label, states=..., constants={'n_members': n})` holds `n` members, and
`space=` places one member at every site of a space, as [Groups of many elements](groups_of_many_elements.md) and
[Fields](fields.md) show. A value whose law gives its second derivative also gets its first derivative `x'` as a state.
The recipe [`PointElement`][point] of the gallery is such an element.

## Continuous time

### Rates and relaxation

`DynamicLaw(target=s.get_value('ball.x', order=1), rate=r)` gives the state `x` the rate `r`, and
`DynamicLaw(target=s.get_value('ball.x', order=k),
rate=r)` gives the rate of its derivative of order `k`. A sample of 8 grams of a radioactive isotope decays at the rate
0.5, so its mass `m` follows $m' = -0.5\, m$.

```python
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.spaces import CellSpace
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.systems import System

decay = Interaction(
    'decay',
    constants={'k': 0.5},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('sample.m').diff(s.get_value('time')), rate=-s.get_value('k') * s.get_value('sample.m')
        )
    ],
)
system = System(components=[Element('sample', states={'m': 8.0}), decay]).prepare()
round(float(system.simulate(horizon=2.0).get_values('sample.m')[-1]), 3)
```

After two units of time 2.943 grams are left, which is $8 e^{-1}$.

The rate $(g - x) / \tau$ pulls a state towards a goal $g$ with the relaxation time $\tau$. A belief moves towards
the goal 10.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

smoothing = Interaction(
    'smoothing',
    constants={'goal': 10.0, 'tau': 0.5},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('belief.x').diff(s.get_value('time')),
            rate=(s.get_value('goal') - s.get_value('belief.x')) / s.get_value('tau'),
        )
    ],
)
system = System(components=[Element('belief', states={'x': 0.0}), smoothing]).prepare()
round(float(system.simulate(horizon=5.0).get_values('belief.x')[-1]), 3)
```

The belief reaches 10.0 within five units of time, ten times its relaxation time. A `noise` added to the same law,
`DynamicLaw(target=s.get_value('ball.x', order=1), rate=..., noise=a)`, makes it an Ornstein-Uhlenbeck process, a random
walk pulled back towards a mean. The recipe [`EquationInteraction`][equation] of the gallery writes such laws from a
dict of one function per state. A field that has its own name for this form gives it a subclass, such as the relaxation
time of the
[BGK equation][bgk] in physics or the [leaky integration][leaky] of neuroscience.

### Gradients and mechanics

A state moves down a potential whose derivative Sage takes. On a state of order 1 this is a gradient flow. The potential
is written in a symbol `q`, and the law puts the state in its place.

```python
import numpy as np
from sage.all__sagemath_symbolics import var

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

q = var('q')
slope = (q**2 / 2).diff(q)
well = Interaction(
    'well',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('walker.x').diff(s.get_value('time')), rate=-slope.subs(q=s.get_value('walker.x'))
        )
    ],
)
flow = System(components=[Element('walker', states={'x': 1.0}), well]).prepare()
round(float(flow.simulate(horizon=1.0).get_values('walker.x')[-1]), 4)
```

The walker slides from 1.0 to 0.3679 in the well $x^2 / 2$, the decay $e^{-t}$ of the flow $x' = -x$.

The same slope gives Newton's equations when the force goes to the second derivative of the position, divided by the
mass when it is not one. The trajectory reports the velocity as `"point.x'"`.

```python continuation
spring = Interaction(
    'spring',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('point.x').diff(s.get_value('time'), 2), rate=-slope.subs(q=s.get_value('point.x'))
        )
    ],
)
newton = System(components=[Element('point', states={'x': 1.0}), spring]).prepare()
round(float(newton.simulate(horizon=np.append(np.arange(315) * 0.01, 3.1416)).get_values('point.x')[-1]), 3)
```

The point starts at 1.0 and reaches -1.0 after half a period $\pi$ of the spring. The recipe
[`GradientInteraction`][gradient] of the gallery takes the potential as a function of the namespace, and also gives the
variational or conserved dynamics of a field.

A pendulum swings from the angle 0.1 under the law $q'' = -\sin q$, written in Sage.

```python
from sage.all__sagemath_symbolics import sin

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Swing(Interaction):
    def __init__(self, label, *, target: Role = 'bob'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        q = s.get_value(f'{self.target}.q')
        self.laws_ = [DynamicLaw(target=q.diff(s.get_value('time'), 2), rate=-sin(q))]


pendulum = System(components=[Element('bob', states={'q': 0.1}), Swing('swing')]).prepare()
round(float(pendulum.simulate(horizon=3.2).get_values('bob.q')[-1]), 2)
```

The angle is -0.1 at the time 3.2, close to half the small-swing period $2\pi$.

Hamilton's equations $q' = \partial H / \partial p$ and $p' = -\partial H / \partial q$ are two rate laws for each
canonical pair. A planet circles a sun under the Hamiltonian

$$H = \frac{p_x^2 + p_y^2}{2} - \frac{1}{r}$$

```python
import numpy as np

from sage.all__sagemath_symbolics import sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import SymplecticSolver
from skcomplex.systems import System
from skcomplex.types import Role


class Gravity(Interaction):
    def __init__(self, label, *, target: Role = 'planet'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        x, y, px, py, t = (
            s.get_value(f'{self.target}.x'),
            s.get_value(f'{self.target}.y'),
            s.get_value(f'{self.target}.px'),
            s.get_value(f'{self.target}.py'),
            s.get_value('time'),
        )
        r3 = sqrt(x**2 + y**2) ** 3
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=px),
            DynamicLaw(target=y.diff(t), rate=py),
            DynamicLaw(target=px.diff(t), rate=-x / r3),
            DynamicLaw(target=py.diff(t), rate=-y / r3),
        ]


planet = Element('planet', states={'x': 1.0, 'y': 0.0, 'px': 0.0, 'py': 1.0})
system = System(
    components=[planet, Gravity('gravity')],
    solver=SymplecticSolver(order=4, dt=0.01),
).prepare()
round(float(system.simulate(horizon=np.append(np.arange(7) * 1.0, 6.2832)).get_values('planet.x')[-1]), 6)
```

The planet is back at $x = 1$ after one period $2\pi$ of its circular orbit. The [solver](../glossary.md#solver)
`SymplecticSolver(order=4)` integrates a separable Hamiltonian at fourth order by three velocity Verlet steps. It first
splits the states into two blocks whose rates read only the other block, and it keeps the energy bounded over long runs.

A Lagrangian $L$ gives the equation of motion of a coordinate $q$,

$$\frac{d}{dt} \frac{\partial L}{\partial q'} = \frac{\partial L}{\partial q}$$

Sage takes the derivatives in symbols for the coordinate, its velocity, and its acceleration, and the `constraint` of a
[`StaticLaw`](../core_components/laws.md#staticlaw) states the equation. The pendulum swings again, now from the
Lagrangian $L = q'^2 / 2 + \cos q$.

```python continuation
from sage.all__sagemath_symbolics import cos, var

from skcomplex.components.laws import StaticLaw

q, velocity, acceleration = var('q velocity acceleration')
lagrangian = velocity**2 / 2 + cos(q)
momentum = lagrangian.diff(velocity)
motion = momentum.diff(q) * velocity + momentum.diff(velocity) * acceleration - lagrangian.diff(q)


def swing(s):
    angle = s.get_value('bob.q')
    values = {q: angle, velocity: angle.diff(s.get_value('time')), acceleration: angle.diff(s.get_value('time'), 2)}
    return [StaticLaw(constraint=motion.subs(values) == 0, over=angle)]


bob = Element('bob', states={'q': 0.1})
pendulum = System(components=[bob, Interaction('swing', laws=swing)]).prepare()
round(float(pendulum.simulate(horizon=3.2).get_values('bob.q')[-1]), 2)
```

The angle is -0.1 at the time 3.2, as with the rate law written by hand. The recipe
[`EulerLagrangeInteraction`][euler-lagrange] of the gallery does this for any number of coordinates, with a dissipation
and a forcing.

`invariants` tells whether expressions given as `Observable`s are conserved by the equations of a system.

```python continuation
from skcomplex.analysis import invariants
from skcomplex.types import Observable

momentum = Observable('angular_momentum', lambda s: s.planet.x * s.planet.py - s.planet.y * s.planet.px)
invariants(system, expressions=[momentum]).conserved
```

The angular momentum of the planet is conserved. `express` writes an `Observable`, or the path of a state such as
`'planet.x'`, in the symbols of the states of a system, as the symbolic analyses read it.

```python continuation
from skcomplex.analysis import express

express(invariants(system).namespace, momentum)
```

The formula is $x p_y - y p_x$ in the symbols of the planet. The same call gives the total population of an epidemic or
the money of an exchange economy. The module [`shared/physics/mechanics.py`][mechanics] of the gallery adds
`poisson_brackets`, the brackets over the canonical pairs, and `noether`, which checks a symmetry against the
Hamiltonian or the Lagrangian and gives its Noether charge, the quantity that a continuous symmetry conserves.

### Curved spacetimes

General relativity is written with the rate laws of the core. When the metric itself is the unknown, a symmetry reduces
the Einstein equations to ordinary differential equations of a few functions of time. A flat universe of dust has one,
the scale factor $a(t)$, which follows $a'' = -H^2 / (2 a^2)$ with the initial expansion rate $H$, here 1.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

expansion = Interaction(
    'expansion',
    constants={'H': 1.0},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('universe.a').diff(s.get_value('time'), 2),
            rate=-(s.get_value('H') ** 2) / (2 * s.get_value('universe.a') ** 2),
        )
    ],
)
universe = Element('universe', states={'a': 1.0, "a'": 1.0})
system = System(components=[universe, expansion]).prepare()
round(float(system.simulate(horizon=2.0).get_values('universe.a')[-1]), 3)
```

The scale factor grows from 1 to 2.52 after two units of time, which is $(3t/2 + 1)^{2/3}$. The Friedmann equation is a
constraint that the start values meet, since the starting rate `a'` equals $H$.

Three recipes of the gallery derive such laws from a metric. The `EinsteinFieldEquationsInteraction` of
[`shared/physics/metric_cosmologies.py`][cosmologies] takes one entry of the mixed Einstein equations for each unknown
function and solves them for the second time derivatives, with the energy-momentum tensor as a function. The
[expanding universe][flrw] uses it. The `SpacetimeSpace` of [`shared/physics/relativity.py`][relativity] derives the
Christoffel symbols of a metric through EinsteinPy, and the `GeodesicInteraction` of the same module moves a point along
the geodesics of the metric, as in the [precession of an orbit][schwarzschild] around a static mass.

### Conservation laws

A conserved quantity of a field is only moved around, never created or lost except by a source. A finite-volume field
of a [`LatticeSpace`](../core_components/spaces.md#latticespace) stores the mean of each cell, so its total changes only
through the boundary. Burgers' flux $u^2/2$, a drift, and diffusion run on a periodic field.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System

space = LatticeSpace((50,), spacing=0.1, boundary='periodic', discretization='finite-volume')
values = {'u': 1.0 + np.sin(2 * np.pi * np.arange(50) / 50)}
flux = {
    'burgers': lambda u: -divergence([u**2 / 2]),
    'drift': lambda u: -divergence([1.0 * u]),
    'heat': lambda u: 0.1 * laplacian(u),
}
rates = {
    label: lambda s, rate=rate: [
        DynamicLaw(target=s.get_value('wave.u').diff(s.get_value('time')), rate=rate(s.get_value('wave.u')))
    ]
    for label, rate in flux.items()
}
totals = {}
for label, laws in rates.items():
    wave = Element('wave', states=values, space=space)
    interaction = Interaction(label, laws=laws)
    system = System(components=[wave, interaction]).prepare()
    total = system.simulate(horizon=0.5).get_values('wave.u')[-1].sum()
    totals[label] = round(float(total), 6)
totals
```

The total stays 50.0 under each of the three rates. A finite-volume field reads the rate `-divergence(flux)` as a
conservation law and computes it from the differences of the flux between cells, under the limiter and numerical flux of
the `scheme` and `scheme_params` of its lattice, as [Fields](fields.md) shows. Spectral and finite-difference fields
discretize the divergence by their own operators. A drift $a$ carries a state as the flux $a u$. Diffusion is the rate
$D \nabla^2 u$, the divergence of the flux $-D \nabla u$, which keeps the total of a periodic field. The module
[`shared/physics/fields.py`][fields] of the gallery names these forms `AdvectionInteraction` and
`DiffusivityInteraction`.

## Discrete time

The `update` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) sets the next value of a state from the current
one, and a system of next values takes one step for each unit of time. Newton's method finds $\sqrt{2}$ by the map
$x_{n+1} = (x_n + 2 / x_n) / 2$.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

newton = Interaction(
    'newton',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('guess.x'), update=(s.get_value('guess.x') + 2 / s.get_value('guess.x')) / 2)
    ],
)
system = System(components=[Element('guess', states={'x': 1.0}), newton]).prepare()
system.simulate(horizon=3).get_values('guess.x').round(6).tolist()
```

The guesses are 1.0, 1.5, 1.416667 and 1.414216, and the last differs from $\sqrt{2}$ by about $2 \cdot 10^{-6}$. Every
next value reads the values at the start of the step, so all members and states update at once.

A state that searches for a target by trial and error, such as a price that rises while demand exceeds supply, steps by
the sign of a signal and keeps within bounds.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, sign
from skcomplex.systems import System


def step(s):
    x = s.get_value('quote.x')
    return [DynamicLaw(target=x, update=clip(x * (1 + 0.5 * sign(2 - x)), None, 2.0))]


search = Interaction('search', laws=step)
system = System(components=[Element('quote', states={'x': 1.0}), search]).prepare()
system.simulate(horizon=3).get_values('quote.x').tolist()
```

The quote rises from 1.0 to 1.5 and to 2.0, where the signal $2 - x$ vanishes, and it stays there. The next value is
$x (1 + c\, \mathrm{sign}(\text{signal}))$ with the step $c = 0.5$, kept within its bounds. The gallery script of the
[shops][shops] names this search `PriceAdjustmentInteraction`, with an additive step and a schedule that walks the
agents.

A cellular automaton updates each cell from the cells around it. An `update` with a `neighborhood` runs one, and here
its [`Neighborhood`](../core_components/spaces.md#neighborhood) of the kind `'radius'` takes the two nearest cells. The
cells are an element on a row of five sites.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

nearest = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})
parity = Interaction(
    'parity',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('cells.c'), update={1: 1}, update_params={'neighborhood': nearest, 'rule': 'totalistic'}
        )
    ],
)
cells = Element('cells', states={'c': np.eye(5)[2]}, space=LatticeSpace(5))
system = System(components=[cells, parity], random_state=0).prepare()
system.simulate(horizon=np.arange(2.0)).states[-1].tolist()
```

The automaton turns on a cell whose neighbourhood holds exactly one live cell, so the single live cell in the middle
gives `[0.0, 1.0, 0.0, 1.0, 0.0]` after one step. An automaton can also follow a rule table or a function of the ordered
neighbourhood, as [Lattice systems](lattice_systems.md) shows. A cascade, which relaxes every member at or above a
threshold until none is left, is an `update` whose value is the operator
[`relax`](../core_components/laws.md#relax), as [Cascades](lattice_systems.md#cascades) shows. The gallery names the
cascade of a [sandpile][sandpile] `TopplingInteraction`.

## Coupling over a structure

Members can act on their neighbours on a lattice or a network, on every member of a group, or on the members closer than
a cutoff. Kuramoto oscillators couple every member of a group through the mean of the sine of their phase differences.
Since $\sin(b - a) = \sin b \cos a - \cos b \sin a$, the sum over the group needs only the totals of $\sin\theta$ and
$\cos\theta$, which `reduction` gives, and `reduction(1, kind='count')` gives the number of members.

```python
import numpy as np
from sage.all__sagemath_symbolics import cos, sin

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System


def kuramoto(s):
    theta = s.get_value('oscillators.theta')
    pull = (reduction(sin(theta)) * cos(theta) - reduction(cos(theta)) * sin(theta)) / (reduction(1, kind='count') - 1)
    return [DynamicLaw(target=theta.diff(s.get_value('time')), rate=s.get_value('oscillators.omega') + 2.0 * pull)]


rng = np.random.default_rng(0)
values = {'theta': rng.uniform(-np.pi, np.pi, 50), 'omega': rng.normal(0.0, 0.5, 50)}
oscillators = Element('oscillators', states=values, constants={'n_members': 50})
coupling = Interaction('kuramoto', laws=kuramoto)
system = System(components=[oscillators, coupling]).prepare()
phases = system.simulate(horizon=np.arange(11.0)).get_values('oscillators.theta')[-1]
round(float(np.abs(np.exp(1j * phases).mean())), 2)
```

The order parameter, the length of the mean of $e^{i\theta}$, reaches 0.97 at the time 10, so the phases have locked.
With `by=`, `reduction` reduces over the members that share a value. `neighbors(expression, kind=...)` reduces over the
neighbours of a lattice or a network, where `.other` of a group, such as `s.get_value('cells').other`, reads the neighbour, as
[Networks](networks.md#reductions-over-neighbourhoods) shows, and `hyperedges(expression, size=k)` reduces over the
hyperedges of a member.

An [`Interaction`](../core_components/interactions.md#interaction) whose space is
`Neighborhood('radius', {'radius': r})` runs its laws once for every pair of members closer than `r`. The laws read the
two members with `at='first'` and `at='second'`, and give the laws of both. A Morse potential $V(r) = 2 (1 - e^{1 - r})^2$ holds two atoms together. Its
force on the first atom is $-V'(r)$ along the unit vector from the second atom, and the second atom feels the opposite
force.

```python
import numpy as np
from sage.all__sagemath_symbolics import exp, sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def morse(s):
    first, second = s.get_value('pair.x', at='first'), s.get_value('pair.x', at='second')
    gap = first - second
    r = sqrt(sum(item**2 for item in gap))
    force = -4 * (1 - exp(1 - r)) * exp(1 - r) * gap / r
    return [
        DynamicLaw(target=first.diff(s.get_value('time'), 2), rate=force),
        DynamicLaw(target=second.diff(s.get_value('time'), 2), rate=-force),
    ]


plane = ContinuousSpace(n_dim=2)
pair = Element('pair', states={'x': np.array([[0.0, 0.0], [1.5, 0.0]])}, constants={'n_members': 2}, space=plane)
bond = Interaction('morse', space=Neighborhood('radius', {'radius': 3.0}), laws=morse)
system = System(components=[pair, bond], space=plane).prepare()
positions = system.simulate(horizon=np.arange(51) * 0.1).get_values('pair.x')
distances = np.linalg.norm(positions[:, 1] - positions[:, 0], axis=1)
round(float(distances.min()), 2), round(float(distances.max()), 2)
```

The distance between the atoms swings between 0.67 and 1.5 around the minimum of the potential at 1.

Spheres in a viscous fluid at low Reynolds number couple through the flow, since the force on one sphere moves all the
others. Two spheres that sink side by side fall faster than one alone. A lone sphere of radius $a$ moves at
$F / (6 \pi \eta a)$, and a second sphere at the distance $r$ adds the fraction $3a / (4r) + a^3 / (2r^3)$ to its
speed, about a quarter at $r = 3a$. The grand mobility $M$ is the linear map from the forces and torques on all spheres
to their velocities and angular velocities. The gallery computes it in the `StokesianMobilityInteraction` of
[`_stokesian_mobility.py`][mobility], with the tensor of Oseen, the flow of a point force, or that of Rotne, Prager, and
Yamakawa, which adds the size of the spheres and stays positive definite when they overlap. The force, the torque, an
intrinsic velocity, a stresslet, and a potential dipole are functions of the namespace of a member. The stresslet and
the dipole are force-free sources whose flows move and turn the other spheres, so together with the intrinsic velocity
they give the active slip of a microswimmer. In discrete time every step is the Ermak-McCammon step of Brownian
dynamics,

$$x_{n+1} = x_n + M F\, \Delta t + \sqrt{2 k T \Delta t}\, B \xi, \quad B B^\top = M$$

The fluid is unbounded and three-dimensional. Every evaluation costs $O(N^2)$, and the Cholesky factor $B$ costs
$O(N^3)$. The gallery uses it for [squirmers][squirmers], spherical microswimmers whose slip modes make them pushers or
pullers, and for two [hydrodynamically coupled traps][traps], Brownian spheres in blinking optical tweezers whose free
steps correlate through the mobility.

## Events and discrete states

### Jumps

A jump of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) fires random events that change states by fixed
amounts. Customers arrive at a queue at the rate 2.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

arrivals = Interaction(
    'arrivals',
    laws=lambda s: [DynamicLaw(jumps={'jump': {'frequency': 2.0, 'change': {s.get_value('queue.x'): 1}}})],
)
queue = System(components=[Element('queue', states={'x': 0.0}), arrivals], random_state=0).prepare()
counts = queue.simulate(horizon=np.arange(6.0)).get_values('queue.x')
counts.tolist()
```

The queue holds 0, 0, 2, 4, 6 and 8 customers after zero to five units of time, always a whole number, and two
arrivals for each unit of time on average.

A jump `{'frequency': rate, 'change': changes}` fires events at a rate and changes states by signed amounts, and a jump
`{'waiting': ..., 'reset': ...}` fires them after drawn waiting times. A system of jumps is a jump process, which
Gillespie's method runs. The [`ReactionInteraction`][reaction] of the gallery builds reactions between species on these
jumps and on rates.

### Transitions between values

A member moves between discrete values, such as states of health or of ownership, by an update with a random draw in
discrete time, or by a jump in continuous time. Each of 1000 holders leaves the value 1 for the value 2 with the
probability 0.2 at every step. `draw('leave', 'bernoulli', p=0.2)` draws 1 with the probability 0.2 for every member at
every step.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, where
from skcomplex.systems import System


def leave(s):
    state = s.get_value('holders.state')
    return [DynamicLaw(target=state, update=where(state == 1, 1 + draw('leave', 'bernoulli', p=0.2), state))]


holders = Element('holders', states={'state': 1}, constants={'n_members': 1000})
system = System(
    components=[holders, Interaction('move', laws=leave)],
    random_state=0,
)
values = system.prepare().simulate(horizon=3).get_values('holders.state')
round(float((values[-1] == 1).mean()), 2)
```

After three steps 52 percent of the holders keep the value 1, as $0.8^3 = 0.512$ predicts.

In continuous time the same move is a jump of each member that fires at the rate 0.2 while the member holds the value 1.

```python continuation
def leave_in_time(s):
    state = s.get_value('holders.state')
    return [DynamicLaw(jumps={'leave': {'frequency': where(state == 1, 0.2, 0), 'change': {state: 1}}})]


system = System(
    components=[holders, Interaction('move', laws=leave_in_time)],
    random_state=0,
)
values = system.prepare().simulate(horizon=np.arange(4.0)).get_values('holders.state')
system.form_, round(float((values[-1] == 1).mean()), 2)
```

The system is now a jump process, and after three units of time 55 percent of the holders keep the value 1, as
$e^{-0.6} = 0.549$ predicts.A rate can also read the neighbours of a member through `neighbors`, as the epidemics of
[Networks](networks.md) do.

### Crossings and impulses

An event of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) acts when a guard crosses zero. A guard of the time
acts at chosen times. A clock wraps back to zero each time it reaches 1, and is kicked forward once at the time 1.5.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def tick(s):
    x = s.get_value('clock.x')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=1.0),
        DynamicLaw(events={'wrap': {'when': x - 1, 'reset': {x: 0}, 'direction': 1}}),
        DynamicLaw(events={'kick': {'when': s.get_value('time') - 1.5, 'reset': {x: x + 0.25}, 'direction': 1}}),
    ]


ticking = Interaction('ticking', laws=tick)
system = System(components=[Element('clock', states={'x': 0.0}), ticking]).prepare()
events = system.simulate(horizon=np.append(np.arange(5) * 0.5, 2.2)).events
[(event.label, round(event.time, 3)) for event in events]
```

The clock wraps at 1.0, is kicked at 1.5, and wraps again at 1.75, because the kick moved it from 0.5 to 0.75. An event
`{'when': guard, 'reset': ..., 'direction': 0, 'stop': False}` fires when its guard crosses zero, and it resets states
or, with `'stop': True`, ends the run. The guard `s.get_value('time') - t_k` acts at the time $t_k$, and the guard
`periodic_guard(s.get_value('time'), period, start, n_crossings)` of `skcomplex.components.laws.utils` at periodic
times. The gallery names these resets `PulseInteraction` in its [signals of engineering][signals], and periodic ones
`KickInteraction` in its [impulsive oscillator][kicks].

### Monte Carlo sampling

A `MetropolisSolver` samples the configurations of a group by the `objective` of a
[`StaticLaw`](../core_components/laws.md#staticlaw), as the magnet of the
[README](https://github.com/georgedouzas/scikit-complexity#a-magnet) does with flips of spins. A move is kept with the
probability $\min(1, e^{-\Delta})$, where $\Delta$ is the change of the objective, so an energy over a temperature
samples the Boltzmann weight at that temperature. In the Potts model every site holds one of three colours, and two
neighbours of the same colour lower the energy by one. The move `'random-value'` proposes a new colour from `values`.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import neighbors, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System


def potts(s):
    colour = s.get_value('tiles.colour')
    alike = neighbors(where(s.get_value('tiles.other').colour == colour, 1, 0))
    return [StaticLaw(objective=-alike / s.get_value('T'), over=colour)]


start = np.random.default_rng(0).integers(0, 3, 256).astype(float)
tiles = Element('tiles', states={'colour': start}, space=LatticeSpace((16, 16)))
solver = MetropolisSolver(moves={'tiles.colour': 'random-value'}, values={'tiles.colour': [0.0, 1.0, 2.0]})
potts_model = Interaction('potts', constants={'T': 0.5}, laws=potts)
system = System(components=[tiles, potts_model], solver=solver, random_state=0)
shares = []
for temperature in (0.5, 2.0):
    colours = system.set_params(potts__T=temperature).prepare().simulate(horizon=200).get_values('tiles.colour')
    largest = [np.bincount(row.astype(int), minlength=3).max() / 256 for row in colours[100:]]
    shares.append(round(float(np.mean(largest)), 2))
shares
```

After 100 sweeps every tile shares one colour at $T = 0.5$, and the most common colour covers only 38 percent of the
tiles at $T = 2$, close to the third that random colours give. The exact transition of the three-colour model on the
square lattice lies at $T_c = 1 / \ln(1 + \sqrt{3}) \approx 0.995$.

With the move `'cluster'` the solver makes Wolff cluster flips instead. An interaction whose objective reads more than
the neighbours gives its own Monte Carlo sweep as an `update` with a NumPy function of the whole array. The gallery
samples whole [RNA sequences][rna] this way, and the matrix links of a [lattice gauge field][yang-mills]. A temperature
near zero keeps a move only when the objective does not grow.

## Updates that read the step

An `update` can be a Python function `f(t, values)` of the time of the step and the current values by name, so a state
follows a recorded series. A harbour replays five measured tide levels and holds the last one after the record ends.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

tides = np.array([1.2, 2.5, 1.1, -0.4, 0.9])
replay = Interaction(
    'replay',
    laws=lambda s: [DynamicLaw(target=s.get_value('harbour.level'), update=lambda t, values: tides[min(int(t), 4)])],
)
system = System(components=[Element('harbour', states={'level': 0.0}), replay]).prepare()
system.simulate(horizon=7).get_values('harbour.level').tolist()
```

The level starts at 0.0, takes the five recorded levels 1.2, 2.5, 1.1, -0.4 and 0.9 in turn, and stays at 0.9. The
[fuzzy oil drop][oil-drop] of the gallery sets a lattice state to one recorded configuration at every step this way.

## Agent and symbolic forms

One operation can be written as a symbolic law or as an agent update function. A symbolic law, such as an `update`
whose value is an expression, updates every member at once and runs on every solver. An agent update function,
`DynamicLaw(target=s.get_value('walkers'), update=function)`, is a Python function that reads and changes one agent, so it can also
read the history of the system and the neighbours and cell of the agent. Choose it when your members are agents, as
[Agent-based systems](agent_based_systems.md) shows. Three walkers step by one, first as a symbolic map and then as an
update function that also records the step each walker reached.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Step(Interaction):
    def __init__(self, label, *, target: Role = 'walkers'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.get_value(self.target), update=self.step)]

    def step(self, agent, system):
        agent.x += 1
        agent.steps = agent.x


symbolic = Interaction(
    'step', laws=lambda s: [DynamicLaw(target=s.get_value('walkers.x'), update=s.get_value('walkers.x') + 1)]
)
walkers = Element('walkers', states={'x': 0.0, 'steps': 0.0}, constants={'n_members': 3})
mapped = System(components=[walkers, symbolic]).prepare()
agents = System(components=[walkers, Step('step')], random_state=0).prepare()
mapped.simulate(horizon=4).get_values('walkers.x')[-1].tolist(), mapped.form_, agents.form_
```

The map takes each walker to 4.0 after four steps, as a `'discrete map'`. The update function makes an
`'agent-based system'`, which `MesaSolver` runs and whose trajectory holds the values of its agents.

```python continuation
agents.simulate(horizon=4).get_agents('walkers', 4).values['steps'].tolist()
```

Each of the three walkers records 4.0 steps after four steps. An update function takes all the actions of its agent in
one go, so `steps` reads the step its walker took in the same activation. Since an update function may change any
value, every value of a group with update functions is a state, recorded in the trajectory.

## Learning

When members keep a score for each option, an update moves every score towards the payoff its option gave, here 1.0
for the first option and 2.0 for the second, at the learning rate of the interaction. Each score moves by
$\text{rate} \cdot (\text{payoff} - \text{score})$.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def learn(s):
    first, second = s.get_value('learners.first'), s.get_value('learners.second')
    return [
        DynamicLaw(target=first, update=first + s.get_value('rate') * (1.0 - first)),
        DynamicLaw(target=second, update=second + s.get_value('rate') * (2.0 - second)),
    ]


learning = Interaction('learning', constants={'rate': 0.5}, laws=learn)
learners = Element('learners', states={'first': 0.0, 'second': 0.0}, constants={'n_members': 2})
trajectory = System(components=[learners, learning]).prepare().simulate(horizon=10)
first, second = trajectory.get_values('learners.first')[-1][0], trajectory.get_values('learners.second')[-1][0]
round(float(first), 2), round(float(second), 2)
```

After ten steps the scores are 1.0 and 2.0, the payoffs of the two options. The gallery names this learning
`PayoffLearningInteraction` in [`shared/economics/learning.py`][learning], with average and cumulative scores, a chosen
option, and a schedule that walks the agents.

## Agents, groups, and exchange

Amounts pass between agents, agents gather into groups, and the network they live on changes. The movement, the birth
and death, and the matching of agents are recipes of the gallery, such as [`MovementInteraction`][movement].

### Transfers

A flow moves an amount from one stock to another and keeps the total. It is one rate law whose target maps each stock
to the sign of its change, `-1` for the stock it leaves and `+1` for the stock it enters, with a label that names the
flow. An upper tank drains into a lower one through a pipe.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Pipe(Interaction):
    def __init__(self, label, *, upper: Role = 'upper', lower: Role = 'lower', k=0.5):
        super().__init__(label)
        self.upper = upper
        self.lower = lower
        self.k = k

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target={s.get_value(f'{self.upper}.level'): -1, s.get_value(f'{self.lower}.level'): +1},
                rate=s.get_value('k') * s.get_value(f'{self.upper}.level'),
                label='flow',
            )
        ]


tanks = [Element('upper', states={'level': 4.0}), Element('lower', states={'level': 0.0})]
trajectory = System(components=[*tanks, Pipe('pipe')]).prepare().simulate(horizon=np.arange(2.0))
(trajectory.get_values('upper.level') + trajectory.get_values('lower.level')).tolist(), trajectory.get_values(
    'pipe.flow'
).round(3).tolist()
```

The two levels still sum to 4.0, and the flow falls from 2.0 to 1.213 as the upper tank empties. The trajectory records
the flow under its label, `pipe.flow`. A flow whose stocks belong to one element is recorded under that element instead,
such as `population.births`. A flow from outside the system names only the stock it enters, such as
`DynamicLaw(target={s.get_value('tank.level'): +1}, rate=f, label='tap')`, and a flow out of it only the stock it
leaves. The
[loops analysis](stocks_and_flows.md#feedback-loops) and its flow matrix read the signs, so they draw every flow from
the stock it leaves to the stock it enters. The recipe [`FlowInteraction`][flow] of the gallery writes such flows
between the stocks of one element from functions of their amounts, and [`StockFlowSystem`][stock-flow] builds a whole
system of stocks and flows.

Amounts can also move within one group in discrete time, as in the exclusion process of particles that hop along a
ring. Every site holds at most one particle, and a particle hops to the next site with the probability one half when
that site is empty. `shift_member(x, k)` reads the value of the member `k` places along the group, so each site loses
the particle that hops away and gains the one that hops in from behind.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, shift_member
from skcomplex.systems import System
from skcomplex.types import Role


class Hops(Interaction):
    def __init__(self, label, *, target: Role = 'ring', p=0.5):
        super().__init__(label)
        self.target = target
        self.p = p

    def _prepare(self, s):
        super()._prepare(s)
        n = s.get_value(f'{self.target}.occupied')
        hop = n * (1 - shift_member(n, 1)) * draw('hop', 'bernoulli', p=self.p)
        self.laws_ = [DynamicLaw(target=n, update=n - hop + shift_member(hop, -1))]


ring = Element('ring', states={'occupied': np.tile([1.0, 0.0], 10)}, constants={'n_members': 20})
exclusion = System(components=[ring, Hops('hops')], random_state=0).prepare()
trajectory = exclusion.simulate(horizon=np.arange(11.0))
set(trajectory.get_values('ring.occupied').sum(axis=1).tolist())
```

Every recorded step holds 10.0 particles. A draw in an expression is one draw for each member, and
`shift_member(hop, -1)` reads the draw of the member behind, so the particle that leaves one site is the one that
enters the next. `shift_member(x, k, boundary='fixed')` reads a line instead of a ring, whose ends read zero.

### Grouping

An [`Interaction`](../core_components/interactions.md#interaction) on the view
`CellSpace(kind='partition', params={'size': k})` lets the members of a group meet in random groups of `k` at every
step and act together, here in the majority vote of Galam. The laws read the member they change with `at='member'` and
its group with `at='members'`.

```python
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction, where
from skcomplex.components.spaces import CellSpace
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.systems import System


def majority(s):
    return [
        DynamicLaw(
            target=s.get_value('voters.s', at='member'),
            update=where(
                reduction(s.get_value('voters.s', at='members'), kind='mean', over=s.get_value('voters', at='members'))
                > 1 / 2,
                1,
                0,
            ),
        )
    ]


voters = Element('voters', states={'s': [1.0, 1.0, 0.0]}, constants={'n_members': 3})
galam = Interaction('galam', space=CellSpace(kind='partition', params={'size': 3}), laws=majority)
trajectory = System(components=[voters, galam], random_state=0).prepare().simulate(horizon=1)
trajectory.get_values('voters.s')[-1].tolist()
```

The three voters held `[1.0, 1.0, 0.0]`, and all hold 1.0 after one vote. `params={'size': 2}` draws pairs, and the
view `space.get_cells('neighborhoods')` groups every member with the members around it in the space, as
[Networks](networks.md#random-groups-and-neighbourhoods) shows.

### Network topology

A jump of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) that changes a count of the network, such as
`{edge(source, target): -1}` with the two ends read at `'source'` and `'target'`, changes the network itself, with the
probability it gives. Every edge of a ring of five in a [`NetworkSpace`](../core_components/spaces.md#networkspace) is
removed in one step, through an interaction on the edges.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

space = NetworkSpace(nx.cycle_graph(5))
nodes, links = Element('nodes', space=space), Element('links', space=space.get_cells('edges'))
ends = lambda s: edge(s.get_value('nodes', at='source'), s.get_value('nodes', at='target'))
expire = lambda s: [DynamicLaw(jumps={'expire': {'probability': 1.0, 'change': {ends(s): -1}}})]
expiry = Interaction('expiry', space=space.get_cells('edges'), laws=expire)
system = System(components=[nodes, links, expiry], space=space, random_state=0).prepare()
trajectory = system.simulate(horizon=1)
len(trajectory.get_network(0).sources), len(trajectory.get_network(1).sources)
```

The ring has 5 edges at the start and none after the step. The helpers `node`, `edge`, `hyperedge`, `copy_links`, and
`move_links` name the counts a jump adds or removes, and rewire edges, preferentially towards a `weight`. An interaction
that creates a node and reads no other node fires its jump once per step, such as a node that arrives from outside the network, as
[Networks](networks.md#counts-of-nodes-and-edges) shows.

### When no general class fits

The `space` of an [`Interaction`](../core_components/interactions.md#interaction) fixes which members its laws run
for, so it covers operations that the sections above do not.

| Space | The laws run for |
| --- | --- |
| None | Once, reading every value by its path |
| `space.get_cells('edges')` or a layer name | Every edge of a lattice or a network |
| `Neighborhood('radius', {'radius': r})` | Every pair of members closer than `r` |
| `space.get_cells('hyperedges')`, optionally with `size=k` | The members of every hyperedge |

[Groups of many elements](groups_of_many_elements.md), [Networks](networks.md), and
[Pair interactions](groups_of_many_elements.md#pair-interactions) show them.

## Law utilities

`skcomplex.components.laws.utils` holds the common functions of laws, which every
[backend](../glossary.md#backend) compiles.

```python
from sage.all__sagemath_symbolics import var

from skcomplex.components.laws.utils import clip, hill, logistic, pulse_train, reduction, sign

x, t, theta = var('x t theta')
pointwise = float(hill(x, 2, 3).subs(x=2)), float(logistic(x, 1, 2).subs(x=1))
clipped = [clip(x, 0, 1).subs(x=value) for value in (-2, 0.5, 3)]
signs = [sign(x).subs(x=value) for value in (-2, 0, 3)]
pulses = [float(pulse_train(t, 10, 1, n_pulses=2).subs({t: time})) for time in (10.5, 20.5)]
pointwise, clipped, signs, pulses, reduction(theta, kind='circular-mean')
```

The Hill function and the logistic function are both 0.5 at their centre. Clipping to $[0, 1]$ gives 0, 0.5 and 1, the
signs are -1, 0 and 1, and a train of two pulses is on at 10.5 and off at 20.5, after its last pulse. The circular mean
is the symbolic `arctan2(reduction(sin(theta)), reduction(cos(theta)))`.

| Function | What it gives |
| --- | --- |
| `where`, `either`, `both`, `mod` | A choice by a condition, combined conditions, a remainder |
| `hill(x, half, n)`, `logistic(x, center, width)` | Saturating pointwise functions |
| `clip(x, low, high)`, `sign(x)` | A value kept within bounds, the sign of a value |
| `minimum`, `maximum` | The least or greatest of several expressions, or of one expression over a group |
| `reduction(x, kind=..., by=...)` | The `'sum'`, `'mean'`, `'count'`, or `'circular-mean'` over a group, or over the members that share a value |
| `distributed_delay(value, time, order, conserved=True)` | The material delay of stock-and-flow systems, or a smoothing with `conserved=False` |
| `pulse_train(t, period, width, height, start, n_pulses=None)` | A train of rectangular pulses, finite with a number of pulses |

## Tensor fields

A field can carry a matrix at every site, such as the orientation of a liquid crystal or a stress. A symmetric
traceless tensor is stirred by the flow it drives, while diffusion and decay shrink it.

```python
from typing import Annotated

import numpy as np

from skcomplex.systems import Element
from skcomplex.types import Tensor
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    advection,
    inverse_helmholtz,
    laplacian,
    leray_projection,
    tensor_divergence,
)
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


class Film(Element):
    def __init__(self, label, *, Q: Annotated[object, Tensor('traceless')] = 0.0, space=None):
        super().__init__(label, space=space)
        self.Q = Q


def stir(s):
    Q = s.get_value('film.Q')
    force = tensor_divergence(Q)
    velocity = leray_projection(force.apply_map(lambda item: inverse_helmholtz(-item)))
    return [
        DynamicLaw(target=Q, rate=-Q.apply_map(lambda item: advection(item, velocity)) + Q.apply_map(laplacian) - Q)
    ]


size = 16
spacing = 2 * np.pi / size
x, y = np.meshgrid(np.arange(size) * spacing, np.arange(size) * spacing, indexing='ij')
start = np.stack([0.1 * np.cos(x).ravel(), 0.1 * np.sin(y).ravel()], axis=1)
lattice = LatticeSpace((size, size), spacing=spacing, discretization='spectral')
film = Film('film', Q=start, space=lattice)
system = System(components=[film, Interaction('stir', laws=stir)]).prepare()
trajectory = system.simulate(horizon=0.2)
bool(np.max(np.abs(trajectory.get_values('film.Q')[-1])) < np.max(np.abs(start)))
```

The largest entry at the time 0.2 is smaller than at the start.

`Tensor(symmetry)` in `Annotated` says that a value holds a rank-2 tensor of a field on a lattice of 2 or 3 dimensions.
The symmetry is `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`, which means symmetric and traceless. The
element stores only the independent entries, such as $Q_{xx}$ and $Q_{xy}$ for a symmetric traceless state in 2
dimensions, so start values give one value for each independent entry. Laws read `s.get_value('crystal.Q')` as a Sage matrix whose
dependent entries are written in terms of the independent ones, and a `rate` on it takes a matrix.

| Operation | What it gives |
| --- | --- |
| `vector_gradient(v)` | The matrix $\partial_j v_i$ |
| `tensor_divergence(T)` | The vector $\sum_j \partial_j T_{ij}$ |
| `symmetric_part(M)`, `antisymmetric_part(M)` | The symmetric and antisymmetric halves of a matrix |
| `T.apply_map(laplacian)` | The Laplacian of a matrix or a vector, entry by entry |
| `leray_projection(v)` | The divergence-free projection $v - \nabla \nabla^{-2} (\nabla \cdot v)$ of a vector |

The strain rate of a velocity `u` is `symmetric_part(vector_gradient(u))`. The transport of a tensor or a vector by a
flow advects it, rotates it with the vorticity, and aligns it with the strain rate. It is an expression of `advection`,
`vector_gradient`, `symmetric_part`, and `antisymmetric_part`, which a law subtracts from its rate. `leray_projection`
is exact on spectral fields of periodic lattices, and a velocity odd about the middle of an axis, set by the `symmetry`
of the field, gives walls there.

The `boundary` of a field takes a matrix of the symmetry of the state as the fixed value `('fixed', matrix)`, which
gives every edge of the lattice that matrix. `simulate` reports a rate law that breaks the declared symmetry with the
code `tensor-symmetry`, and a tensor operation given the wrong shape with the code `law-domain`.

[general]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md
[point]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#pointelement
[equation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#equationinteraction
[gradient]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#gradientinteraction
[reaction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#reactioninteraction
[movement]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#movementinteraction
[flow]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#flowinteraction
[euler-lagrange]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#eulerlagrangeinteraction
[stock-flow]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#stockflowsystem
[populations]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/biology/populations/__init__.py
[bgk]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/fluids/plot_bgk_equation.py
[leaky]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/biology/neuroscience.py
[mechanics]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/mechanics.py
[cosmologies]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/metric_cosmologies.py
[flrw]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/cosmology/plot_flrw_cosmology.py
[relativity]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/relativity.py
[schwarzschild]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/celestial_mechanics/plot_schwarzschild_precession.py
[fields]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/fields.py
[shops]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/markets/plot_shops.py
[sandpile]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_sandpile.py
[mobility]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/particles/_stokesian_mobility.py
[squirmers]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/active_matter/plot_squirmers.py
[traps]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/soft_matter/plot_hydrodynamically_coupled_traps.py
[signals]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/engineering/signals.py
[kicks]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/nonlinear_oscillators/plot_impulsive_oscillator.py
[rna]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/evolution/plot_rna_neutral_networks.py
[yang-mills]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/waves/plot_lattice_yang_mills.py
[oil-drop]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_fuzzy_oil_drop.py
[learning]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/economics/learning.py
