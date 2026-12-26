# General interactions

This page finds the mechanism behind a process and configures it for a model. An interaction reads the values of the
elements it binds and sets the laws that change them. Many processes share one mechanism, such as a rate, a jump, or a
transfer: you pick the law that does what you need, bind the interaction to your elements, and write the expressions
that make it your process. Here a stock of 8 units decays at the rate 0.5, through an
[`Interaction`](../core_components/interactions.md#interaction) whose
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) gives the value `x` its `rate`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.systems import System

decay = Interaction(
    'decay', roles={'target': 'stock'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-0.5 * s.target.x)]
)
system = System(elements=[Element('stock', values={'x': 8.0})], interactions=[decay]).prepare()
round(float(system.simulate(horizon=2.0).get_values('stock.x')[-1]), 3)
```

The stock holds 2.943 after two time units, which is `8 exp(-1)`.

Every mechanism is an `Interaction` that sets laws of `skcomplex.components.laws`. The gallery also shares recipes, each
a class for one mathematical operation that several fields use, in the folder [`shared/general`][general]. They are not
installed with the library, so you copy a recipe into your project to use it. Find the operation you need in the list
below, then follow the link to its subsection.

- Change a state continuously by a rate, towards a goal, or with noise:
  the `rate` and the `noise` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw), in
  [Rates and relaxation](#rates-and-relaxation).
- Move states down a potential, or write the mechanics of a Lagrangian or a Hamiltonian: rates of the derivatives that
  Sage takes, in [Gradients and mechanics](#gradients-and-mechanics).
- Evolve a metric by the Einstein equations, or move a particle along its geodesics: rates of the second derivative, in
  [Curved spacetimes](#curved-spacetimes).
- Conserve, carry, or spread a quantity over a field: the rate `-divergence(flux)` on a finite-volume field, in
  [Conservation laws](#conservation-laws).
- Update a state in steps, search by trial and error, or run a cellular automaton: the
  `update` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw), with a neighbourhood for an automaton, in
  [Discrete time](#discrete-time).
- Couple members over the whole group or over close pairs: the kinds `'sum'` and `'count'` of `reduction`, and the
  binding `within=Neighborhood('radius', {'radius': r})`, in [Coupling over a structure](#coupling-over-a-structure).
- Move particles through a viscous fluid by the forces, torques, and active slip of all of them: a recipe
  of physics, in [Coupling over a structure](#coupling-over-a-structure).
- Fire random events: the `jumps` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw), in [Jumps](#jumps).
- Move a member between discrete values, such as susceptible and infected: an update with a random draw or a jump, in
  [Transitions between values](#transitions-between-values).
- Reset states when a condition crosses zero, or at chosen times: the `events` of a
  [`DynamicLaw`](../core_components/laws.md#dynamiclaw), in [Crossings and impulses](#crossings-and-impulses).
- Sample configurations by Monte Carlo: the `objective` of a [`StaticLaw`](../core_components/laws.md#staticlaw) moved
  by a `MetropolisSolver`, in [Monte Carlo sampling](#monte-carlo-sampling).
- Set a state from the time or the random stream of the step: an update whose value is a function, in
  [Updates that read the step](#updates-that-read-the-step).
- Write an operation as symbolic laws or as agent rules: in [Agent and symbolic forms](#agent-and-symbolic-forms).
- Learn from payoffs: an update of a score, in [Learning](#learning).
- Move amounts between stocks, form groups, or rewire a network: rate laws whose targets map stocks to signs, the
  binding `along='partition', along_params={'size': k}`, and update laws whose target is the kind of a change of a
  network, in [Agents, groups, and exchange](#agents-groups-and-exchange).
- Move agents, create and remove them, let them choose, imitate, and evolve, match partners, fire reactions, or give
  the encounters of a kinetic system: the recipes that several fields share, in
  [`shared/general`][general].
- Write laws with Hill functions, delays, pulses, or group reductions: `skcomplex.components.laws.utils`, in
  [Law utilities](#law-utilities).
- Evolve a tensor value of a field: `Tensor` in `Annotated`, in [Tensor fields](#tensor-fields).
- Do something the list does not cover: the bindings of `Interaction`, in
  [When no general class fits](#when-no-general-class-fits).

## How the general classes are configured

This section shows the arguments that turn a general mechanism into a process of a field. `Interaction`, the laws, and
their operators name what they do, never what a state means. No core class or argument names a force, a position, a
price, an infection, or a harvest. You configure an interaction by the roles it binds, the states its laws read and
write, and the expressions you give.

- `roles` maps each [role](../glossary.md#role), the slot of the interaction that an element fills, to an element.
  `target` usually names the element whose states the laws change, and other roles are read.
- A law names the state it changes, so one law serves any meaning. A force is a rate of the second derivative of a
  position.
- `laws` is a function of the namespace `s` that returns the laws, whose expressions read states and constants, such as
  `-s.k * s.target.x`.
- `constants` holds the model constants, such as `{'k': 0.5}`, which the expressions read as `s.k` and `set_params`
  changes as `<label>__k`.
- A variant is a string, such as `kind='count'` of `reduction` or `rule='totalistic'` of an update, and its settings
  go into a dict, such as `along_params={'size': 3}` or `update_params={'rule': 'totalistic'}`.

## What enters the core

This section tells where a component of your own belongs. A class enters the core when it is a structural base, or when
the engine handles it by type, such as a variational principle, a conservation law, or a Markov jump process, and when
it applies in principle to other domains than the one that first needs it. Every other component is a recipe written
with core components, placed beside the systems that use it. The [placement
rule](../extend_the_library.md#where-a-new-component-goes) states the test.

The case of one field is a thin subclass of `Interaction` or a function that returns one, even when it only names the
roles in the words of its field. In the gallery it lives in the script of the one system that uses it, or in the folder
its field shares when several systems use it. A recipe that several fields share lives in
[`shared/general`][general]. These components double as examples of how to build one of your own. The predation of hares
by lynxes, for example, is three interactions of the core:

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def predation(s):
    meetings = s.prey.x * s.predators.x
    return [DynamicLaw(target=s.prey.x, rate=-s.a * meetings), DynamicLaw(target=s.predators.x, rate=s.b * meetings)]


system = System(
    elements=[Element('prey', values={'x': 30.0}), Element('predators', values={'x': 4.0})],
    interactions=[
        Interaction(
            'growth',
            roles={'target': 'prey'},
            constants={'r': 0.55},
            laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x)],
        ),
        Interaction(
            'predation',
            roles={'prey': 'prey', 'predators': 'predators'},
            constants={'a': 0.028, 'b': 0.024},
            laws=predation,
        ),
        Interaction(
            'death',
            roles={'target': 'predators'},
            constants={'d': 0.8},
            laws=lambda s: [DynamicLaw(target=s.target.x, rate=-s.d * s.target.x)],
        ),
    ],
).prepare()
system.equations_
```

The rate of the prey is `growth.r*prey.x - predation.a*predators.x*prey.x`, and that of the predators
`predation.b*predators.x*prey.x - death.d*predators.x`. Growth and mortality change one population, and predation
changes both at once. The gallery holds the three as subclasses of `Interaction` in
[`shared/biology/populations`][populations], since several systems of ecology use them.

## Elements of an interaction

This section picks the element that an interaction binds. A general interaction acts on any element that has the
values it reads, so an [`Element`](../core_components/elements.md#element) with its values by name is all an
interaction needs.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

stock = Element('stock', values={'x': 5.0})
decay = Interaction(
    'decay', roles={'target': 'stock'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-s.target.x)]
)
system = System(elements=[stock], interactions=[decay]).prepare()
round(float(system.simulate(horizon=np.arange(2.0)).get_values('stock.x')[-1]), 3)
```

The stock falls from 5 to 1.839, which is `5 exp(-1)`.

- A subclass of `Element` lists its values as the arguments of its `__init__`, with their allowed values in
  `Annotated`, as [Defining elements](defining_elements.md) shows.
- `Element(label, values=..., n_members=n)` holds `n` members, and `space=` places one member at every site of a space,
  as [Groups of many elements](groups_of_many_elements.md) and [Fields](fields.md) show.
- A value whose laws give its second derivative, such as `x.diff(t, 2)`, is the position of a point, and its velocity
  `x'` is a state too. The recipe [`PointElement`][point] of the gallery is such an element.

## Continuous time

This section writes differential equations, with or without noise, from rates, potentials, and fluxes.

### Rates and relaxation

Here you add a rate to a state, as the decay at the top of this page does, or pull a state towards a goal, with the
`rate` of a `DynamicLaw`.

`DynamicLaw(target=x, rate=r)` adds the rate `r` to the state `x`, and `DynamicLaw(target=x.diff(s.t, k), rate=r)` to
its derivative of order `k`. `DynamicLaw(target=x, noise=a)` adds the noise `a dW`. The expressions read the entries of
`constants` as `s.<name>`, so one interaction holds the constants of all its laws once.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

smoothing = Interaction(
    'smoothing',
    roles={'target': 'belief'},
    constants={'goal': 10.0},
    laws=lambda s: [DynamicLaw(target=s.target.x, rate=(s.goal - s.target.x) / 0.5)],
)
system = System(elements=[Element('belief', values={'x': 0.0})], interactions=[smoothing]).prepare()
round(float(system.simulate(horizon=5.0).get_values('belief.x')[-1]), 3)
```

The belief reaches the goal 10.0 within five time units, ten times its relaxation time of 0.5. The rate
`(goal - x) / time` relaxes a state towards a goal. With noise, it is an Ornstein-Uhlenbeck process, a random walk
pulled back towards a mean. The recipe [`EquationInteraction`][equation] of the gallery writes such laws from a dict of
one function per state. A field that has its own term for this form names it by a subclass, such as the relaxation time
of the [BGK equation][bgk] in physics or the [leaky integration][leaky] of neuroscience.

### Gradients and mechanics

Here a state moves down a potential, whose derivative Sage takes. On a state of order 1 it is a gradient flow. The
potential is written in a symbol `q`, and the law puts the state in its place.

```python
import numpy as np
from sage.all__sagemath_symbolics import var

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

q = var('q')
slope = (q**2 / 2).diff(q)
well = Interaction(
    'well', roles={'target': 'walker'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=-slope.subs(q=s.target.x))]
)
flow = System(elements=[Element('walker', values={'x': 1.0})], interactions=[well]).prepare()
round(float(flow.simulate(horizon=1.0).get_values('walker.x')[-1]), 4)
```

The walker slides from 1.0 to 0.3679 in the well `x^2 / 2`, the decay `exp(-t)` of the flow `x' = -x`.

The same slope gives Newton's equations when the force goes to the second derivative of the position, divided by the
mass when it is not one. The trajectory reports the first derivative as `"point.x'"`.

```python continuation
spring = Interaction(
    'spring',
    roles={'target': 'point'},
    laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t, 2), rate=-slope.subs(q=s.target.x))],
)
newton = System(elements=[Element('point', values={'x': 1.0})], interactions=[spring]).prepare()
round(float(newton.simulate(horizon=np.append(np.arange(315) * 0.01, 3.1416)).get_values('point.x')[-1]), 3)
```

The point starts at 1.0 and reaches -1.0 after half a period `pi` of the harmonic spring.

The recipe [`GradientInteraction`][gradient] of the gallery takes the potential as a function of the namespace, and also
gives the variational or conserved dynamics of a field.

An interaction states Newton's or Hamilton's equations directly as rate laws written in Sage. Here a pendulum swings
from the angle 0.1 under the law `q'' = -sin q`.

```python
from sage.all__sagemath_symbolics import sin

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Swing(Interaction):
    def __init__(self, label, *, target: Role = 'bob'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        q = s.target.q
        self.laws_ = [DynamicLaw(target=q.diff(s.t, 2), rate=-sin(q))]


pendulum = System(elements=[Element('bob', values={'q': 0.1})], interactions=[Swing('swing')]).prepare()
round(float(pendulum.simulate(horizon=3.2).get_values('bob.q')[-1]), 2)
```

The angle is -0.1 at the time 3.2, close to half the small-swing period `2 pi`.

Hamilton's equations `q' = dH/dp` and `p' = -dH/dq` are two rate laws per canonical pair. Here a planet circles a sun
under the Hamiltonian `H = (px^2 + py^2) / 2 - 1 / r`.

```python
import numpy as np

from sage.all__sagemath_symbolics import sqrt

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        x, y, px, py, t = s.target.x, s.target.y, s.target.px, s.target.py, s.t
        r3 = sqrt(x**2 + y**2) ** 3
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=px),
            DynamicLaw(target=y.diff(t), rate=py),
            DynamicLaw(target=px.diff(t), rate=-x / r3),
            DynamicLaw(target=py.diff(t), rate=-y / r3),
        ]


planet = Element('planet', values={'x': 1.0, 'y': 0.0, 'px': 0.0, 'py': 1.0})
system = System(
    elements=[planet],
    interactions=[Gravity('gravity')],
    solver=SymplecticSolver(order=4, dt=0.01),
).prepare()
round(float(system.simulate(horizon=np.append(np.arange(7) * 1.0, 6.2832)).get_values('planet.x')[-1]), 6)
```

The planet returns to `x = 1.0` after one period `2 pi` of its circular orbit.

The [solver](../glossary.md#solver) `SymplecticSolver(order=4)` integrates a separable Hamiltonian at fourth order by
three velocity Verlet steps. It first splits the states into two blocks whose rates read only the other block. It keeps
the energy bounded over long runs.

A Lagrangian gives the equation of motion of a coordinate `q` as `d/dt (dL/dq') = dL/dq`. Sage takes the derivatives in
symbols for the coordinate, its velocity, and its acceleration, and the `constraint` of a
[`StaticLaw`](../core_components/laws.md#staticlaw) states the equation. Here the pendulum above swings again from the
Lagrangian `q'^2 / 2 + cos q`.

```python continuation
from sage.all__sagemath_symbolics import cos, var

from skcomplex.components.laws import StaticLaw

q, velocity, acceleration = var('q velocity acceleration')
lagrangian = velocity**2 / 2 + cos(q)
momentum = lagrangian.diff(velocity)
motion = momentum.diff(q) * velocity + momentum.diff(velocity) * acceleration - lagrangian.diff(q)


def swing(s):
    angle = s.target.q
    values = {q: angle, velocity: angle.diff(s.t), acceleration: angle.diff(s.t, 2)}
    return [StaticLaw(constraint=motion.subs(values) == 0, over=angle)]


bob = Element('bob', values={'q': 0.1})
pendulum = System(elements=[bob], interactions=[Interaction('swing', roles={'target': 'bob'}, laws=swing)]).prepare()
round(float(pendulum.simulate(horizon=3.2).get_values('bob.q')[-1]), 2)
```

The angle is -0.1 at the time 3.2, as with the rate law written by hand. The recipe
[`EulerLagrangeInteraction`][euler-lagrange] of the gallery does this for any number of coordinates, with a dissipation
and a forcing.

`invariants` decides whether expressions given as `Observable`s are conserved by the equations of any system.

```python continuation
from skcomplex.analysis import invariants
from skcomplex.types import Observable

momentum = Observable('angular_momentum', lambda s: s.planet.x * s.planet.py - s.planet.y * s.planet.px)
invariants(system, expressions=[momentum]).conserved
```

The angular momentum is conserved. `express` writes an `Observable`, or the path of a state such as `'planet.x'`, in the
symbols of the states of a system, as the symbolic analyses read it.

```python continuation
from skcomplex.analysis import express

express(invariants(system).namespace, momentum)
```

The formula is `x py - y px` in the symbols of the planet. The same call gives the total population of an epidemic or
the money of an exchange economy. The module [`shared/physics/mechanics.py`][mechanics] of the gallery adds
`poisson_brackets`, the brackets over the canonical pairs, and `noether`, which checks a symmetry against the
Hamiltonian or the Lagrangian and gives its Noether charge, the quantity that a continuous symmetry conserves.

### Curved spacetimes

This section evolves a metric and points to the recipes for the motion along its geodesics. General relativity is
written with the rate laws of the core. When the metric itself is the unknown, a symmetry reduces the Einstein equations
to ordinary differential equations of a few functions of time. A flat universe of dust has one, the scale factor
`a(t)`, whose second derivative is `-H^2 / (2 a^2)` with the initial expansion rate `H`, here 1.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

expansion = Interaction(
    'expansion',
    roles={'target': 'universe'},
    constants={'H': 1.0},
    laws=lambda s: [DynamicLaw(target=s.target.a.diff(s.t, 2), rate=-(s.H**2) / (2 * s.target.a**2))],
)
universe = Element('universe', values={'a': 1.0, "a'": 1.0})
system = System(elements=[universe], interactions=[expansion]).prepare()
round(float(system.simulate(horizon=2.0).get_values('universe.a')[-1]), 3)
```

The scale factor grows from 1 to 2.52 after two units of time, which is `(3 t / 2 + 1)^(2/3)`. The Friedmann equation
is a constraint that the initial values satisfy, since the starting rate `a'` equals `H`.

Three recipes of the gallery derive such laws from a metric.

- The `EinsteinFieldEquationsInteraction` of [`shared/physics/metric_cosmologies.py`][cosmologies] takes one component
  of the mixed Einstein equations per unknown function and solves them for the second time derivatives. The source is a
  function that returns the energy-momentum tensor. The [expanding universe][flrw] uses it.
- The `SpacetimeSpace` of [`shared/physics/relativity.py`][relativity] derives the Christoffel symbols of a metric
  through EinsteinPy.
- The `GeodesicInteraction` of the same module moves a point along the geodesics of the metric, as in the
  [precession of an orbit][schwarzschild] around a static mass.

### Conservation laws

Here a quantity of a field is only moved around, never created or lost except by a source. The example runs Burgers'
flux, a drift, and diffusion on a periodic finite-volume field of a
[`LatticeSpace`](../core_components/spaces.md#latticespace). A finite-volume field stores the mean of a cell, so the
total changes only through the boundary.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System

space = LatticeSpace((50,), spacing=0.1, boundary='periodic', discretization='finite-volume')
values = {'u': 1.0 + np.sin(2 * np.pi * np.arange(50) / 50)}
rates = {
    'burgers': lambda s: [DynamicLaw(target=s.target.u, rate=-divergence([s.target.u**2 / 2]))],
    'drift': lambda s: [DynamicLaw(target=s.target.u, rate=-divergence([1.0 * s.target.u]))],
    'heat': lambda s: [DynamicLaw(target=s.target.u, rate=0.1 * laplacian(s.target.u))],
}
totals = {}
for label, laws in rates.items():
    wave = Element('wave', values=values, space=space)
    interaction = Interaction(label, roles={'target': 'wave'}, laws=laws)
    system = System(elements=[wave], interactions=[interaction]).prepare()
    total = system.simulate(horizon=0.5).get_values('wave.u')[-1].sum()
    totals[label] = round(float(total), 6)
totals
```

The total stays 50.0 under each of the three rates.

- A finite-volume field reads the rate `-divergence(flux)` of a state as a conservation law and computes it by the
  differences of the flux between cells, under the limiter and numerical flux of the `scheme` and `scheme_params` of its
  lattice, as [Fields](fields.md) shows. Spectral and finite-difference fields discretize the divergence by their own
  operators.
- A drift `a` carries a state as the flux `a u`.
- Diffusion is the rate `D laplacian(u)`, the divergence of the flux `-D gradient(u)`, which keeps the total of a
  periodic field. The module [`shared/physics/fields.py`][fields] of the gallery names these forms by the interactions
  `AdvectionInteraction` and `DiffusivityInteraction`.

## Discrete time

This section updates states in steps, as maps, searches, cellular automata, and cascades. The `update` of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) sets the next value of a state from the current one, and a system
of next values steps once per unit of time. Here it is the logistic map `x(t+1) = 3 x (1 - x)`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

logistic = Interaction(
    'map',
    roles={'target': 'value'},
    laws=lambda s: [DynamicLaw(target=s.target.x, update=3 * s.target.x * (1 - s.target.x))],
)
system = System(elements=[Element('value', values={'x': 0.5})], interactions=[logistic]).prepare()
system.simulate(horizon=2).get_values('value.x').tolist()
```

The values are `[0.5, 0.75, 0.5625]`. Every next value reads the values at the start of the step, so all members and
states update at once.

A state that searches for a target by trial and error, such as a price that rises while demand exceeds supply, steps
by the sign of a signal and keeps within bounds:

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip, sign
from skcomplex.systems import System


def step(s):
    return [DynamicLaw(target=s.target.x, update=clip(s.target.x * (1 + 0.5 * sign(2 - s.target.x)), None, 2.0))]


search = Interaction('search', roles={'target': 'quote'}, laws=step)
system = System(elements=[Element('quote', values={'x': 1.0})], interactions=[search]).prepare()
system.simulate(horizon=3).get_values('quote.x').tolist()
```

The quote rises from 1.0 to 1.5 and to 2.0, where the signal `2 - x` vanishes, and it stays there. The next value is
`x (1 + step sign(signal))` kept within `[lower, upper]`. The gallery script of the [shops][shops] names this search
`PriceAdjustmentInteraction`, with an additive stepping and a schedule that walks the agents.

A cellular automaton updates each cell from the cells around it by a fixed rule. An `update` with a `neighborhood`
runs one, and here its [`Neighborhood`](../core_components/spaces.md#neighborhood) of the kind `'radius'` takes the two
nearest cells. The cells are an element on a row of five sites.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

nearest = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})
parity = Interaction(
    'parity',
    roles={'target': 'cells'},
    laws=lambda s: [
        DynamicLaw(target=s.target.c, update={1: 1}, update_params={'neighborhood': nearest, 'rule': 'totalistic'})
    ],
)
cells = Element('cells', values={'c': np.eye(5)[2]}, space=LatticeSpace(5))
system = System(elements=[cells], interactions=[parity], random_state=0).prepare()
system.simulate(horizon=np.arange(2.0)).states[-1].tolist()
```

The rule turns on a cell whose neighbourhood holds exactly one live cell. The single live cell in the middle gives
`[0.0, 1.0, 0.0, 1.0, 0.0]` after one step.

`DynamicLaw(target=target, update=rule, update_params={'neighborhood': ...})` runs a cellular automaton from a rule
table, a totalistic rule, or a function of the ordered neighbourhood, as [Lattice systems](lattice_systems.md) shows.

A cascade, which relaxes every member at or above a threshold until none is left, is an `update` whose value is
the operator [`relax`](../core_components/laws.md#relax) of the core, in
[Cascades](lattice_systems.md#cascades). The gallery names the cascade of a [sandpile][sandpile]
`TopplingInteraction`.

## Coupling over a structure

This section lets members influence each other: neighbours on a lattice or a network, every member of a group, or
pairs of points closer than a cutoff. Kuramoto oscillators, for example, couple every member of a group through the
mean of a sine of their phase differences. The mean over the other members is a reduction over the group: since
`sin(b - a) = sin b cos a - cos b sin a`, the sum over the group needs only the totals of `sin theta` and `cos theta`,
which `total` gives, and `reduction(1, kind='count')` gives the number of members.

```python
import numpy as np
from sage.all__sagemath_symbolics import cos, sin

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System


def kuramoto(s):
    theta = s.target.theta
    pull = (reduction(sin(theta)) * cos(theta) - reduction(cos(theta)) * sin(theta)) / (reduction(1, kind='count') - 1)
    return [DynamicLaw(target=theta, rate=s.target.omega + 2.0 * pull)]


rng = np.random.default_rng(0)
values = {'theta': rng.uniform(-np.pi, np.pi, 50), 'omega': rng.normal(0.0, 0.5, 50)}
oscillators = Element('oscillators', values=values, n_members=50)
coupling = Interaction('kuramoto', roles={'target': 'oscillators'}, laws=kuramoto)
system = System(elements=[oscillators], interactions=[coupling]).prepare()
phases = system.simulate(horizon=np.arange(11.0)).get_values('oscillators.theta')[-1]
round(float(np.abs(np.exp(1j * phases).mean())), 2)
```

The order parameter, the length of the mean of `exp(i theta)`, reaches 0.97 at the time 10. The phases have locked.

The reductions of `skcomplex.components.laws.utils` give the other couplings.

- `reduction` reduces over the whole group, and with `by=` over the members that share a value.
- `neighbors(expression, kind=...)` reduces over the neighbours of a lattice or a network, where `s.target.other`
  reads the neighbour, as [Networks](networks.md#reductions-over-neighbourhoods) shows.
- `hyperedges(expression, size=k)` reduces over the hyperedges of a member.

An [`Interaction`](../core_components/interactions.md#interaction) with `within=Neighborhood('radius', {'radius': r})`
runs its laws once for every pair of members closer than `r`. The laws read the two members as `s.first` and `s.second`,
and give the laws of both. Here a Morse potential `2 (1 - exp(1 - r))^2` holds two atoms together. Its force on the
first atom is minus its derivative times the unit vector from the second atom, and the second atom feels the opposite
force.

```python
import numpy as np
from sage.all__sagemath_symbolics import exp, sqrt

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.systems import System


def morse(s):
    gap = s.first.x - s.second.x
    r = sqrt(sum(item**2 for item in gap))
    force = -4 * (1 - exp(1 - r)) * exp(1 - r) * gap / r
    return [
        DynamicLaw(target=s.first.x.diff(s.t, 2), rate=force),
        DynamicLaw(target=s.second.x.diff(s.t, 2), rate=-force),
    ]


plane = ContinuousSpace(n_dim=2)
pair = Element('pair', values={'x': np.array([[0.0, 0.0], [1.5, 0.0]])}, n_members=2, space=plane)
bond = Interaction(
    'morse', roles={'first': 'pair', 'second': 'pair'}, within=Neighborhood('radius', {'radius': 3.0}), laws=morse
)
system = System(elements=[pair], interactions=[bond], space=plane).prepare()
positions = system.simulate(horizon=np.arange(51) * 0.1).get_values('pair.x')
distances = np.linalg.norm(positions[:, 1] - positions[:, 0], axis=1)
round(float(distances.min()), 2), round(float(distances.max()), 2)
```

The distance between the atoms oscillates between 0.67 and 1.5 around the minimum of the potential at 1. The laws
give the second derivative of the positions, so their velocities `pair.x'` are states too.

Spheres in a viscous fluid at low Reynolds number couple through the flow, since the force on one sphere moves all the
others. Two spheres that sediment side by side fall faster than one alone. A lone sphere moves at `F / (6 pi eta a)`,
and a second sphere adds the fraction `3 a / (4 r) + a^3 / (2 r^3)` to the speed of the first, about a quarter at the
distance `r = 3`. The grand mobility `M` is the linear map from the forces and torques on all spheres to their
velocities and angular velocities. It is a recipe of physics, the `StokesianMobilityInteraction` of the gallery module
[`_stokesian_mobility.py`][mobility].

- The tensor is that of Oseen, the flow of a point force, or that of Rotne, Prager, and Yamakawa, which adds the finite
  size of the spheres and stays positive definite when they overlap. Without coupling the spheres drain freely.
- The force, the torque, an intrinsic velocity, a stresslet, and a potential dipole are functions of the namespace of a
  member. The stresslet and the dipole are force-free sources whose flows move and turn the other spheres, so together
  with the intrinsic velocity they carry the active slip of a microswimmer.
- In discrete time every step is the Ermak-McCammon step `x + M F dt + sqrt(2 kT dt) B xi` of Brownian dynamics, where
  `B B^T = M`.
- The fluid is unbounded and three-dimensional, every evaluation costs `O(N^2)`, and the Cholesky factor of `M` costs
  `O(N^3)`.

The gallery uses it for [squirmers][squirmers], spherical microswimmers whose slip modes make them pushers or pullers,
and for two [hydrodynamically coupled traps][traps], Brownian spheres in blinking optical tweezers whose free steps
correlate through the mobility.

## Events and discrete states

This section changes states by discrete, often random, events.

### Jumps

A jump of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) fires random events that change states by fixed
amounts, here arrivals to a queue at the rate 2.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

arrivals = Interaction(
    'arrivals',
    roles={'target': 'queue'},
    laws=lambda s: [DynamicLaw(jumps={'jump': {'frequency': 2.0, 'change': {s.target.x: 1}}})],
)
queue = System(elements=[Element('queue', values={'x': 0.0})], interactions=[arrivals], random_state=0).prepare()
counts = queue.simulate(horizon=np.arange(6.0)).get_values('queue.x')
all(count == round(count) for count in counts)
```

Every recorded length of the queue is a whole number.

A jump `{'frequency': rate, 'change': changes}` fires events at a rate that change states by signed amounts, and a jump
`{'waiting': ..., 'reset': ...}` fires them after drawn waiting times. A system of jumps is a jump process, which
Gillespie's method runs.

A reaction between species at a product propensity is a recipe on these jumps and on rates, the
[`ReactionInteraction`][reaction] of the gallery.

### Transitions between values

A member moves between discrete values, such as states of health or of ownership, by an update law with a random draw in
discrete time, or by a jump law in continuous time. Here each of 1000 holders leaves the value 1 for the value 2 with
the probability 0.2 per step. `draw('leave', 'bernoulli', p=0.2)` is a draw of 1 with probability 0.2 for every member
at every step.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, neighbors, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def leave(s):
    state = s.target.state
    return [DynamicLaw(target=state, update=where(state == 1, 1 + draw('leave', 'bernoulli', p=0.2), state))]


holders = Element('holders', values={'state': 1}, n_members=1000)
system = System(
    elements=[holders],
    interactions=[Interaction('move', roles={'target': 'holders'}, laws=leave)],
    random_state=0,
)
values = system.prepare().simulate(horizon=3).get_values('holders.state')
round(float((values[-1] == 1).mean()), 1)
```

After three steps half the holders keep the value 1, close to `0.8^3 = 0.512`.

A rate can read the neighbours of a member, so spreading along edges with recovery takes two jump laws. Each jump law
fires for every site at its rate, which is 0 for a site its change does not apply to.

```python continuation
def spread(s):
    state = s.target.state
    infected = neighbors(where(s.target.other.state == 1, 1, 0), kind='mean')
    return [
        DynamicLaw(jumps={'jump': {'frequency': where(state == 0, 4.0 * infected, 0), 'change': {state: 1}}}),
        DynamicLaw(jumps={'jump': {'frequency': where(state == 1, 1.0, 0), 'change': {state: -1}}}),
    ]


sites = Element('sites', values={'state': 1}, space=LatticeSpace((20, 20)))
system = System(
    elements=[sites],
    interactions=[Interaction('spread', roles={'target': 'sites'}, laws=spread)],
    random_state=0,
)
values = system.prepare().simulate(horizon=np.arange(11.0)).get_values('sites.state')
values[-1].mean() > 0.3
```

More than three in ten sites are infected at the time 10. The epidemics of the
[gallery](https://georgedouzas.github.io/scikit-complexity) build on such laws.

### Crossings and impulses

An event of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) acts when a guard crosses zero, or at chosen times
with a guard of the time. The example wraps a clock back to zero each time it reaches 1, and kicks it forward once at
the time 1.5.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def tick(s):
    x = s.target.x
    return [
        DynamicLaw(target=x, rate=1.0),
        DynamicLaw(events={'wrap': {'when': x - 1, 'reset': {x: 0}, 'direction': 1}}),
        DynamicLaw(events={'kick': {'when': s.t - 1.5, 'reset': {x: x + 0.25}, 'direction': 1}}),
    ]


ticking = Interaction('ticking', roles={'target': 'clock'}, laws=tick)
system = System(elements=[Element('clock', values={'x': 0.0})], interactions=[ticking]).prepare()
events = system.simulate(horizon=np.append(np.arange(5) * 0.5, 2.2)).events
[(event.label, round(event.time, 3)) for event in events]
```

The events are a wrap at 1.0, the kick at 1.5, and a second wrap at 1.75, because the kick moved the clock from 0.5
to 0.75.

- An event `{'when': guard, 'reset': ..., 'direction': 0, 'stop': False}` fires when a guard crosses zero. The event
  resets states, or ends the run.
- A guard `s.t - t_k` resets states at the time `t_k`, and the guard `periodic_guard(s.t, period, start, n_crossings)`
  of `skcomplex.components.laws.utils` at periodic times. The gallery names these resets `PulseInteraction` in its
  [signals of engineering][signals], and periodic ones `KickInteraction` in its [impulsive oscillator][kicks].

### Monte Carlo sampling

An interaction gives the objective of every member as the `objective` of a `StaticLaw`, and a `MetropolisSolver` samples
the configurations of a lattice by its moves, here the spins of an Ising magnet at low temperature, which align.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System


def ising(s):
    spin = s.target.s
    return [StaticLaw(objective=-spin * neighbors(s.target.other.s) / s.target.T, over=spin)]


spins = Element('spins', values={'s': np.ones(64), 'T': 1.0}, space=LatticeSpace((8, 8)))
magnet = Interaction('ising', roles={'target': 'spins'}, laws=ising)
system = System(
    elements=[spins],
    interactions=[magnet],
    solver=MetropolisSolver(moves={'spins.s': 'flip'}),
    random_state=0,
)
abs(system.prepare().simulate(horizon=20).states[-1].mean()) > 0.9
```

The mean spin stays above 0.9 in absolute value after 20 sweeps.

`MetropolisSolver(moves={'spins.s': 'flip'})` runs Monte Carlo sweeps of the states it names. A move is accepted from
the change of the objective with probability `exp(-change)`, so an energy over a temperature samples the Boltzmann
weight at that temperature, which stays a value of the system. With the move `'cluster'`, it makes Wolff cluster flips
instead.

An interaction that scores more than local terms returns its own Monte Carlo sweep as an `update` of a NumPy function of
the whole array. The gallery samples whole rows of [RNA sequences][rna] this way, and the matrix links of a
[lattice gauge field][yang-mills]. A temperature near zero accepts a move only when the
objective does not grow.

## Updates that read the step

This section sets a state from outside, by the time of the step, with the `update` of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose value is a Python function `f(t, values)`. Here it replays
an ensemble of recorded configurations.

```python
import numpy as np
from sage.all__sagemath_symbolics import var

from skcomplex.components.laws import DynamicLaw

ensemble = np.zeros((38, 20, 3))
replay = DynamicLaw(target=var('x'), update=lambda t, values: ensemble[min(int(t), 37)])
replay.target
```

The law targets the one state `x`.

The function receives the time of the step and the current values by name. It can then set a lattice state to one
member of an ensemble per step, as the [fuzzy oil drop][oil-drop] of the gallery does, and hold the last
member after the end.

## Agent and symbolic forms

This section writes one operation either as symbolic laws or as an agent rule. A symbolic law, such as an `update` whose
value is an expression, updates every member at once and runs on every solver. An agent rule,
`DynamicLaw(target=s.target, update=rule)`, is a Python function that reads and changes one agent, so it can also read
the history of the system and the agent's neighbours and cell. Choose it when your members are agents, as [Agent-based
systems](agent_based_systems.md) shows. Here three walkers step by one, first as a symbolic map and then as a rule that
also records the step each walker reached.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Step(Interaction):
    def __init__(self, label, *, target: Role = 'walkers'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.step)]

    def step(self, agent, system):
        agent.x += 1
        agent.steps = agent.x


symbolic = Interaction(
    'step', roles={'target': 'walkers'}, laws=lambda s: [DynamicLaw(target=s.target.x, update=s.target.x + 1)]
)
walkers = Element('walkers', values={'x': 0.0, 'steps': 0.0}, n_members=3)
mapped = System(elements=[walkers], interactions=[symbolic]).prepare()
ruled = System(elements=[walkers], interactions=[Step('step')], random_state=0).prepare()
mapped.simulate(horizon=4).get_values('walkers.x')[-1].tolist(), mapped.form_, ruled.form_
```

The map takes each walker to 4.0 after four steps, as a `'discrete map'`. The rule makes an `'agent-based system'`,
which `MesaSolver` runs and whose trajectory holds the values of its agents.

```python continuation
ruled.simulate(horizon=4).get_agents('walkers', 4).values['steps'].tolist()
```

Each of the three walkers records 4.0 steps after four steps.

- The symbolic form lowers to symbolic laws, which every solver compiles.
- A rule takes all the actions of its agent in one go, such as stepping and then recording the step it reached, so
  `steps` reads the step its walker took in the same activation.
- Since a rule may change any value, every value of a group with rules is a state, recorded in the trajectory.

## Learning

This section lets members learn from payoffs. When members keep a score per option, an update law moves every score
towards the payoff its option realized, here 1.0 for the first option and 2.0 for the second, at the learning rate the
interaction holds.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def learn(s):
    first, second = s.target.first, s.target.second
    return [
        DynamicLaw(target=first, update=first + s.rate * (1.0 - first)),
        DynamicLaw(target=second, update=second + s.rate * (2.0 - second)),
    ]


learning = Interaction('learning', roles={'target': 'learners'}, constants={'rate': 0.5}, laws=learn)
learners = Element('learners', values={'first': 0.0, 'second': 0.0}, n_members=2)
trajectory = System(elements=[learners], interactions=[learning]).prepare().simulate(horizon=10)
first, second = trajectory.get_values('learners.first')[-1][0], trajectory.get_values('learners.second')[-1][0]
round(float(first), 2), round(float(second), 2)
```

After ten steps the scores are 1.0 and 2.0, the payoffs of the two options.

Each score moves by `rate (payoff - score)`. The gallery names this learning `PayoffLearningInteraction` in
[`shared/economics/learning.py`][learning], with the average and cumulative rules, a chosen option, and a schedule that
walks the agents.

## Agents, groups, and exchange

This section passes amounts between agents, gathers them into groups, and changes the network they live on. The
movement, the birth and death, and the matching of agents are recipes of the gallery, such as
[`MovementInteraction`][movement].

### Transfers

A flow moves an amount from one stock to another, so that the total is kept. It is one rate law whose target maps
each stock to the sign of its change, `-1` for the stock it leaves and `+1` for the stock it enters, with a label that
names the flow. Here an upper tank drains into a lower one through a pipe.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        self.laws_ = [DynamicLaw(target={s.upper.level: -1, s.lower.level: +1}, rate=s.k * s.upper.level, label='flow')]


tanks = [Element('upper', values={'level': 4.0}), Element('lower', values={'level': 0.0})]
trajectory = System(elements=tanks, interactions=[Pipe('pipe')]).prepare().simulate(horizon=np.arange(2.0))
(trajectory.get_values('upper.level') + trajectory.get_values('lower.level')).tolist(), trajectory.get_values(
    'pipe.flow'
).round(3).tolist()
```

The two levels still sum to 4.0, and the flow falls from 2.0 to 1.213 as the upper tank empties.

- The trajectory records the flow under its label, `pipe.flow`. A flow whose stocks belong to one element is recorded
  under that element instead, such as `population.births`.
- A flow from outside the system names only the stock it enters, such as
  `DynamicLaw(target={s.tank.level: +1}, rate=f, label='tap')`, and a flow out of it only the stock it leaves.
- The [loops analysis](stocks_and_flows.md#feedback-loops) and its flow matrix read the signs of the stocks, so they
  draw every flow from the stock it leaves to the stock it enters.
- The recipe [`FlowInteraction`][flow] of the gallery writes such flows between the stocks of one element from functions
  of their amounts, and [`StockFlowSystem`][stock-flow] builds a whole system of stocks and flows.

Amounts can also move within one group in discrete time, as in the exclusion process of particles hopping along a lane.
Every site holds at most one particle, and a particle hops to the next site with probability one half when that site is
empty. `shift_member(x, k)` reads the value of the member `k` places along the group, so each site loses the particle
that hops away and gains the one that hops in from behind.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, shift_member
from skcomplex.systems import System
from skcomplex.types import Role


class Hops(Interaction):
    def __init__(self, label, *, target: Role = 'lane', p=0.5):
        super().__init__(label)
        self.target = target
        self.p = p

    def _prepare(self, s):
        super()._prepare(s)
        n = s.target.occupied
        hop = n * (1 - shift_member(n, 1)) * draw('hop', 'bernoulli', p=self.p)
        self.laws_ = [DynamicLaw(target=n, update=n - hop + shift_member(hop, -1))]


lane = Element('lane', values={'occupied': np.tile([1.0, 0.0], 10)}, n_members=20)
traffic = System(elements=[lane], interactions=[Hops('hops')], random_state=0).prepare()
trajectory = traffic.simulate(horizon=np.arange(11.0))
set(trajectory.get_values('lane.occupied').sum(axis=1).tolist())
```

Every recorded step holds 10.0 particles.

- A draw in an expression is one draw per member, and `shift_member(hop, -1)` reads the draw of the member behind, so
  the particle that leaves one site is the one that enters the next.
- `shift_member(x, k, boundary='fixed')` reads a line instead of a ring, whose ends read zero.

### Grouping

An [`Interaction`](../core_components/interactions.md#interaction) with `along='partition'` and
`along_params={'size': k}` lets the members of the group `among` meet in random groups of `k` at every step and act
together, here the majority vote of Galam's majority rule. The laws read the member they change as `s.member` and its
group as `s.members`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction, where
from skcomplex.systems import System


def majority(s):
    return [
        DynamicLaw(target=s.member.s, update=where(reduction(s.members.s, kind='mean', over=s.members) > 1 / 2, 1, 0))
    ]


voters = Element('voters', values={'s': [1.0, 1.0, 0.0]}, n_members=3)
galam = Interaction('galam', among='voters', along='partition', along_params={'size': 3}, laws=majority)
trajectory = System(elements=[voters], interactions=[galam], random_state=0).prepare().simulate(horizon=1)
trajectory.get_values('voters.s')[-1].tolist()
```

The three voters held `[1.0, 1.0, 0.0]` and all hold 1.0 after one vote.

`along_params={'size': 2}` draws pairs, and `along='neighborhoods'` groups every member with the members around it in
the space, as [Networks](networks.md#random-groups-and-neighbourhoods) shows.

### Network topology

A jump of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) that changes a count of the network, such as
`{edge(s.source, s.target): -1}`, changes the network itself, with the probability it gives. Here every edge of a ring
of five in a [`NetworkSpace`](../core_components/spaces.md#networkspace) is removed in one step, through an interaction
that runs along the edges.

```python
import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

space = NetworkSpace(nx.cycle_graph(5))
nodes, links = Element('nodes', space=space), Element('links', space=space, on='edges')
expire = lambda s: [DynamicLaw(jumps={'expire': {'probability': 1.0, 'change': {edge(s.source, s.target): -1}}})]
expiry = Interaction('expiry', among='nodes', along='edges', laws=expire)
system = System(elements=[nodes, links], interactions=[expiry], space=space, random_state=0).prepare()
trajectory = system.simulate(horizon=1)
len(trajectory.get_network(0).sources), len(trajectory.get_network(1).sources)
```

The ring has 5 edges at the start and none after the step.

The helpers `node`, `edge`, `hyperedge`, `copy_links`, and `move_links` name the counts a jump adds or removes, and
rewire edges, preferentially towards a `weight`. An interaction that binds only a created node fires its jump once per
step, such as a node that arrives from outside the network, as [Networks](networks.md#counts-of-nodes-and-edges)
shows.

### When no general class fits

This section names the bindings of [`Interaction`](../core_components/interactions.md#interaction) for an operation
the sections above do not cover. They fix only which members the laws of an interaction run for.

- Named roles, such as `Interaction('pipe', roles={'upper': 'upper', 'lower': 'lower'}, laws=...)`, for laws over the
  elements the roles bind.
- `among` and `along='edges'` or a layer name, over the edges of a lattice or a network.
- `within=Neighborhood('radius', {'radius': r})`, over the pairs of members closer than `r`.
- `along='hyperedges'` or `along='hyperedges', along_params={'size': k}`, over the members of hyperedges.

The sections [Groups of many elements](groups_of_many_elements.md), [Networks](networks.md), and
[Pair interactions](groups_of_many_elements.md#pair-interactions) show them.

## Law utilities

This section writes laws with the common functions of `skcomplex.components.laws.utils`, which every
[backend](../glossary.md#backend) lowers.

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

The Hill function and the logistic function are both 0.5 at their centre. Clipping to `[0, 1]` gives `[0, 0.5, 1]`,
the signs are `[-1, 0, 1]`, and a train of two pulses is on at 10.5 and off at 20.5, after its count. The circular mean
is the symbolic `arctan2(reduction(sin(theta)), reduction(cos(theta)))`.

- `where`, `either`, `both`, and `mod` select, combine conditions, and take remainders.
- `hill(x, half, n)`, `logistic(x, center, width)`, `clip(x, low, high)`, and `sign(x)` are pointwise functions.
- `minimum` and `maximum` of several expressions compare them. Of one expression, they reduce it over a group.
- `reduction` reduces over a group, with the kinds `'sum'`, `'mean'`, `'count'`, and `'circular-mean'`. With `by=`, they
  reduce over the members that share the value of a state, such as the members of one household or one cell.
- `distributed_delay(value, time, order, conserved=True)` is the material delay of stock-and-flow systems, and the
  smoothing with `conserved=False`.
- `pulse_train(t, period, width, height, start, n_pulses=None)` is a train of rectangular pulses, finite with a
  number of pulses.

## Tensor fields

This section evolves a field that carries a matrix at every site, such as the orientation of a liquid crystal or a
stress. The example stirs a symmetric traceless tensor by the flow it drives, and diffusion and decay shrink it.

```python
from typing import Annotated

import numpy as np

from skcomplex.components.elements import Element
from skcomplex.types import Tensor
from skcomplex.components.interactions import Interaction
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
    Q = s.target.Q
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
system = System(elements=[film], interactions=[Interaction('stir', roles={'target': 'film'}, laws=stir)]).prepare()
trajectory = system.simulate(horizon=0.2)
bool(np.max(np.abs(trajectory.get_values('film.Q')[-1])) < np.max(np.abs(start)))
```

The largest component at the time 0.2 is smaller than at the start, so the block returns `True`.

`Tensor(symmetry)` in `Annotated` says that a value holds a rank-2 tensor of a field on a lattice of 2 or 3
dimensions. The symmetry is `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`, which means symmetric and
traceless.


- The element stores only the independent components, such as `Q_xx` and `Q_xy` for a symmetric traceless state in 2
  dimensions. Initial values give one value per independent component.
- Laws read `s.Q` as a Sage matrix whose dependent entries are written in terms of the independent ones. A `rate` on it
  takes a matrix.

The operations on vectors and tensors are:

- `vector_gradient(v)` is the matrix `partial(v_i, j)`, and `tensor_divergence(T)` the vector of the sums of
  `partial(T_ij, j)` over `j`.
- `symmetric_part(M)` and `antisymmetric_part(M)` split a matrix, so the strain rate of a velocity is
  `symmetric_part(vector_gradient(u))`.
- `T.apply_map(laplacian)` is the Laplacian of a matrix, entry by entry, as `v.apply_map(laplacian)` is that of a
  vector.
- The transport of a tensor or a vector by a flow advects it, rotates it with the vorticity, and aligns it with the
  strain rate. It is an expression of `advection`, `vector_gradient`, `symmetric_part`, and `antisymmetric_part`, and a
  law subtracts it from its rate.
- `leray_projection(v)` is the divergence-free part of a vector, `v - gradient(inverse_helmholtz(divergence(v)))`. It
  is exact on spectral fields of periodic lattices. A velocity odd about the middle of an axis, set by the `symmetry`
  of the field, gives walls there.

The `boundary` of a field takes a matrix of the symmetry of the state as the fixed value `('fixed', matrix)`, which
gives every edge of the lattice that matrix. `simulate` reports a rate law that breaks the declared symmetry with
the code `tensor-symmetry`, and a tensor operation given the wrong shape with the code `law-domain`.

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
