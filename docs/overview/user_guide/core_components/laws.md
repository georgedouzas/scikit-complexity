# Laws

A law is a rule that values follow, as the [overview](../../../index.md#overview) shows. A `DynamicLaw` says how values
change over time. A `StaticLaw` gives a condition the values meet at every moment, either an equation or a quantity to
minimise. Interactions set their laws when a system prepares them, and the kinds of law decide the form of the problem
that a solver runs. Rate laws give ordinary differential equations, update laws give a map, and jump laws give a Markov
chain in continuous time. The [laws page](../../../components/laws.md) compares the fields of the two laws and holds
their fact sheets.

## DynamicLaw

A `DynamicLaw` states how a value changes over time. Its fields name the terms of the change: a `rate` in continuous
time, a `noise` added to it, an `update` or an `increment` at each step of discrete time, `jumps` at random times, and
`events` that reset values when a condition crosses zero. It is a scikit-learn estimator, so every field is given by
keyword and `get_params`, `set_params`, and `clone` work on it.

```python
from sage.all__sagemath_symbolics import var
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw

n, r = var('n r')
law = DynamicLaw(target=n, rate=r * n, label='growth')
copy = clone(law).set_params(rate=-r * n)
law.rate, copy.rate, copy.get_params()['label']
```

The clone holds its own rate, `-n*r`, and the first law keeps `n*r`. A positional argument such as
`DynamicLaw(n, r * n)` raises `TypeError`, and the fields are checked when the interaction that states the law is
prepared.

A solver names a law by its label. It takes the order in which the members of a law update, as in
`IterationSolver(schedules={'growth': 'sequential'})`, and the phase a law runs in, as in
`IterationSolver(phases={'count': {'laws': ['growth']}})`. What belongs to the model stays on the law:
`update_params={'activity': ...}` marks the active members of an update, and `update_params={'order': ...}` orders the
members of a sequential schedule. A label the solver names that no law has is reported when the system is prepared.

See its [API entry][skcomplex.components.laws.DynamicLaw].

## StaticLaw

A `StaticLaw` gives a condition the values meet at every moment. It holds either a `constraint`, an equation or an
inequality that must hold, or an `objective`, a quantity that the values in `over` minimise or are sampled by.

```python
from sage.all__sagemath_symbolics import var

from skcomplex.components.laws import StaticLaw

x, y = var('x y')
law = StaticLaw(constraint=x + y == 1, over=[y])
law.get_params()
```

Its params are its six fields, and the ones it was not given are `None`, or the empty string for the label. A linear
objective takes `objective_params`, with `infeasible`, what the run does when its constraints cannot all hold, and
`duals`, whether it records the dual value of each constraint.

See its [API entry][skcomplex.components.laws.StaticLaw].

## Rates

The `rate` of a `DynamicLaw` adds a rate to a time derivative of a state, so that a system with only rate laws is a
system of ordinary differential equations. A reactant consumed by a reaction of second order has the rate $-k c^2$.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

reactant = Element('reactant', states={'c': 1.0}, constants={'k': 0.5})
reaction = Interaction(
    'reaction',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('reactant.c').diff(s.get_value('time')),
            rate=-s.get_value('reactant.k') * s.get_value('reactant.c') ** 2,
        )
    ],
)
system = System(components=[reactant, reaction]).prepare()
system.simulate(horizon=np.arange(3) * 2.0).get_values('reactant.c').round(3).tolist()
```

The concentration falls to 0.5 and 0.333, which is $1 / (1 + 0.5 t)$.

The same law gives the acceleration of a mass on a spring. On the second derivative the rate is an acceleration, so
$-k x$ is Hooke's law for a unit mass.

```python continuation
spring = Element('spring', states={'x': 1.0}, constants={'k': 4.0})
hooke = Interaction(
    'hooke',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('spring.x').diff(s.get_value('time'), 2),
            rate=-s.get_value('spring.k') * s.get_value('spring.x'),
        )
    ],
)
system = System(components=[spring, hooke]).prepare()
(system.simulate(horizon=np.arange(5) * (np.pi / 4)).get_values('spring.x').round(3) + 0.0).tolist()
```

The position reads 1, 0, -1, 0, and 1 over one period, which is $\cos(2 t)$.

The law needs continuous time. Rates on the same state add, and the compiler writes a state whose laws reach its
derivative of order $k$ as $k$ states of order 1. `ScipyODESolver` integrates the result by default, and fixed step
solvers such as `RungeKuttaSolver` take the same problem.

Every mechanism adds its own rate law, so a growth and a predation superpose on one state. Interactions of one element,
of neighbours, and of pairs return rate laws. A `noise` adds a random term.

### Errors

A rate is deterministic, so a random draw in it raises an `IncompatibleLawsError`. NumPy builds an array when a NumPy
scalar multiplies a symbolic vector, and preparing a system with it rejects that array.

```python continuation
from sage.all__sagemath_symbolics import vector

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

orbit = Element('orbit', constants={'x': 1.0, 'y': 0.0})
rotation = Interaction(
    'rotation',
    laws=lambda s: [
        DynamicLaw(
            target=vector([s.get_value('orbit.x'), s.get_value('orbit.y')]),
            rate=np.float64(0.5) * vector([-s.get_value('orbit.y'), s.get_value('orbit.x')]),
        )
    ],
)
try:
    System(components=[orbit, rotation]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the value of the rate law is a NumPy array and asks to convert the NumPy scalar with `float(...)`
first. The fix is `float(np.float64(0.5)) * vector([-y, x])`.

### In other fields

A field names a rate in an interaction class of its own, such as the recovery of an epidemic.

```python continuation
from skcomplex.types import Role


class RecoveryInteraction(Interaction):
    def __init__(self, label, *, infected: Role, gamma: float = 0.1):
        super().__init__(label)
        self.infected = infected
        self.gamma = gamma

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.infected}.x')
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time')), rate=-s.get_value('gamma') * x)]


infected = Element('infected', states={'x': 100.0})
epidemic = System(
    components=[infected, RecoveryInteraction('recovery', infected='infected')])
epidemic.prepare().simulate(horizon=np.arange(2) * 10.0).get_values('infected.x').round(1).tolist()
```

The infected fall from 100 to 36.8 in ten days.

## Noise

The `noise` of a `DynamicLaw` adds the amplitude $g$ of a random drive, $g \, dW$, to the highest derivative of a state,
where $dW$ is the increment of a Wiener process, the random walk of continuous time. With a `rate` it forms a stochastic
differential equation. A stock price that follows a geometric Brownian motion has the drift $0.05 S$ and the amplitude
$0.2 S$.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def brownian_motion(s):
    price = s.get_value('stocks.price')
    return [
        DynamicLaw(target=price.diff(s.get_value('time')), rate=s.get_value('stocks.mu') * price),
        DynamicLaw(target=price, noise=s.get_value('stocks.sigma') * price),
    ]


stocks = Element('stocks', states={'price': 100.0}, constants={'mu': 0.05, 'sigma': 0.2, 'n_members': 2000})
market = Interaction('market', laws=brownian_motion)
system = System(components=[stocks, market], random_state=0).prepare()
prices = system.simulate(horizon=1).get_values('stocks.price')
round(float(prices[-1].mean()), 1), round(float(np.log(prices[-1] / 100).std()), 2)
```

Over 2000 paths the mean price after one year is 105, which is $100 e^{0.05}$, and the standard deviation of the log
return is 0.2, the volatility.

The same law moves a particle that diffuses in a fluid. With the amplitude $\sqrt{2 D}$ alone, the variance of the
position grows as $2 D t$.

```python continuation
particles = Element('particles', states={'x': 0.0}, constants={'D': 0.5, 'n_members': 2000})
diffusion = Interaction(
    'diffusion',
    laws=lambda s: [DynamicLaw(target=s.get_value('particles.x'), noise=(2 * s.get_value('particles.D')) ** 0.5)],
)
system = System(components=[particles, diffusion], random_state=0).prepare()
positions = system.simulate(horizon=np.arange(21) * 0.1).get_values('particles.x')
round(float(positions[-1].var()), 1)
```

The variance at time 2 is 2.0, which is $2 D t$ for $D = 0.5$.

The law needs continuous time. The compiler builds the stochastic form, and `SDESolver` draws one increment per process
and step. The `convention`, Itô, Stratonovich, or anti-Itô, adds its drift correction at compile time, so every solver
integrates the Itô form.

It adds to the rates of the same state. Every member and component gets its own process, unless laws name the same
`process`, which correlates them. A `conserved` noise on a lattice field adds the divergence of a random flux, and
`hurst` makes the process a fractional Brownian motion.

### Errors

A Hurst index lies strictly between 0 and 1, and an index of 1/2 gives the Wiener process.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

particle = Element('particle', constants={'x': 1.0})
kicks = Interaction(
    'kicks',
    laws=lambda s: [DynamicLaw(target=s.get_value('particle.x'), noise=1.0, noise_params={'hurst': 1.0})],
)
try:
    System(components=[particle, kicks]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The Hurst index of the noise of x is 1.0. Give a number in (0, 1)."

### In other fields

The stock above comes from finance and the particle from physics. Biology writes the molecular noise of gene expression
with the same law.

## Updates

The `update` of a `DynamicLaw` gives the next value of a state after one step of discrete time. The logistic map follows
a population of insects from year to year, $x_{t+1} = r x_t (1 - x_t)$.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

insects = Element('insects', states={'x': 0.2}, constants={'r': 2.5})
breeding = Interaction(
    'breeding',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('insects.x'),
            update=s.get_value('insects.r') * s.get_value('insects.x') * (1 - s.get_value('insects.x')),
        )
    ],
)
system = System(components=[insects, breeding]).prepare()
system.simulate(horizon=30).get_values('insects.x')[-3:].round(3).tolist()
```

At $r = 2.5$ the population settles at the fixed point $1 - 1 / r = 0.6$.

The same law compounds interest monthly. A balance of 1000 at a yearly rate of 6 percent grows by half a percent each
month.

```python continuation
account = Element('account', states={'balance': 1000.0}, constants={'rate': 0.06})
interest = Interaction(
    'interest',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('account.balance'),
            update=s.get_value('account.balance') * (1 + s.get_value('account.rate') / 12),
        )
    ],
)
system = System(components=[account, interest]).prepare()
round(float(system.simulate(horizon=12).get_values('account.balance')[-1]), 2)
```

After twelve months the balance is 1061.68, which is $1000 \cdot 1.005^{12}$.

The law needs discrete time. `IterationSolver` computes every update from the states at the start of the step, so the
order of the laws does not matter. With `order`, the members of a group update one after the other, and with `phase`,
the law runs in a phase of the step. With `neighborhood`, the law is a local law of the cells of a lattice or a network,
such as `DynamicLaw(target=s.get_value('cells.alive'), update=life, update_params={'neighborhood': MOORE})` for the Game of Life,
which the lattice solver runs with lookup tables and fused loops.

A state takes one update law, unless each of its laws says how it combines: an `increment` law adds a change, and a law
with a `source` changes only members that hold that value. Update laws take random draws, such as
`draw('step', 'norm')`.

### Errors

An increment changes every value, so it takes no source, and preparing a system with it raises a `ValidationError` for
both.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

account = Element('account', constants={'x': 1.0})
deposit = Interaction(
    'deposit',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('account.x'), increment=s.get_value('account.x') + 1, update_params={'source': 0.0}
        )
    ],
)
try:
    System(components=[account, deposit]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the update law is an increment with the source 0.0 and asks to give it no source.

### In other fields

The insects above come from ecology and the account from finance.

## Updates of a whole array

An update with `'arrays': True`, `DynamicLaw(target=state, update=f, update_params={'arrays': True})`, takes a NumPy
function of the whole array. It hands the array of the state to the function at every step and stores the array it
returns. Without `arrays`, a function value is `f(t, values)` and gives the next value of one state. A sandpile of 5 by
5 sites receives one grain at a random site per step.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def drop(values, *, random, **kwargs):
    following = values.copy()
    following[tuple(random.integers(values.shape))] += 1
    return following


pile = Element('pile', states={'height': 0.0}, space=LatticeSpace((5, 5)))
rain = Interaction(
    'rain',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('pile.height'), update=drop, update_params={'arrays': True, 'stochastic': True})
    ],
)
system = System(components=[pile, rain], random_state=0).prepare()
heights = system.simulate(horizon=10).get_lattice('pile.height')
int(heights[-1].sum()), int(heights[-1].max())
```

After ten steps the pile holds 10 grains, and the highest site holds 3 of them.

The same law mutates a genome. Each step one random site of a sequence of 30 bases takes one of the four bases at
random.

```python continuation
def mutate(values, *, random, **kwargs):
    following = values.copy()
    following[random.integers(values.size)] = random.integers(4)
    return following


genome = Element('genome', states={'base': 0.0}, space=LatticeSpace(30))
mutation = Interaction(
    'mutation',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('genome.base'), update=mutate, update_params={'arrays': True, 'stochastic': True})
    ],
)
system = System(components=[genome, mutation], random_state=1).prepare()
bases = system.simulate(horizon=20).get_values('genome.base')
int((bases[-1] != 0).sum())
```

After 20 mutations, 9 sites differ from the first base. Some mutations hit a site twice or draw the base it already
holds.

The law needs discrete time and a lattice or a network. The lattice solver calls the function once per step with the
array of the state, shaped like the lattice or with one row per edge, and the array it returns becomes the state. Every
function of an update law receives the same keywords: the constants of the element, `time`, the time of the step,
`space`, the space of the element, `degree`, which is `None` here, and `random`. A law with `stochastic=True` draws
numbers, so `random` is the generator of the run, and a fixed `random_state` repeats the run. Without it `random` is
`None`. The function takes `**kwargs` for the keywords it ignores.

It is the drive of a relaxation, `relax(..., drive=...)`, which adds grains before the lattice relaxes, and it runs in
the same step as the local laws of other states.

### Errors

The law changes one whole state at once, so it cannot read the ordered neighbourhood of a site the way a local law does.
The function takes the array as its only positional argument and everything else by keyword. A function `f(t, values)`
of two positional arguments gives instead the next value of one state.

### In other fields

A field names the drive in an interaction class of its own, which binds the pile through a role.

```python continuation
from skcomplex.types import Role


class GrainDropInteraction(Interaction):
    def __init__(self, label, *, pile: Role):
        super().__init__(label)
        self.pile = pile

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.pile}.height'),
                update=drop,
                update_params={'arrays': True, 'stochastic': True},
            )
        ]


table = Element('table', states={'height': 0.0}, space=LatticeSpace((3, 3)))
dropping = System(components=[table, GrainDropInteraction('rain', pile='table')], random_state=0).prepare()
int(dropping.simulate(horizon=4).get_lattice('table.height')[-1].sum())
```

Four steps drop 4 grains on the table.

## relax

The function `relax` of `skcomplex.components.laws.utils` is the operator of a relaxation. A `DynamicLaw` whose `update`
is `relax(state, rules, stable, drive=...)` drives a lattice once per step and then relaxes it until it is stable, so
one step holds a whole avalanche. In the sandpile of Bak, Tang, and Wiesenfeld, a site with 4 grains or more topples and
passes one grain to each of its four neighbours, and grains that fall off the edge leave the pile.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import relax
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.systems import System

cross = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


def drop(values, *, random, **kwargs):
    following = values.copy()
    following[tuple(random.integers(values.shape))] += 1
    return following


def topple(z, *around, **kwargs):
    return z - 4 * (z >= 4) + sum(neighbour >= 4 for neighbour in around)


def sandpile(s):
    height = s.get_value('pile.height')
    drive = DynamicLaw(target=height, update=drop, update_params={'arrays': True, 'stochastic': True})
    rule = DynamicLaw(target=height, update=topple, update_params={'neighborhood': cross})
    relaxed = relax(height, rule, lambda z: bool((z < 4).all()), drive=drive)
    return [DynamicLaw(target=height, update=relaxed, label='avalanche')]


def run(label, space, laws, until, dt, values):
    """Return the trajectory of one element on a space under the laws of one interaction."""
    element = Element(label, states=values, space=space)
    interaction = Interaction('cascade', laws=laws)
    system = System(components=[element, interaction], random_state=0).prepare()
    return system.simulate(horizon=np.arange(round(until / dt) + 1) * dt)


trajectory = run('pile', LatticeSpace((6, 6), boundary='fixed'), sandpile, 300, 100, {'height': 0.0})
len(trajectory.events), max(event.size for event in trajectory.events)
```

In 300 steps the pile records 91 avalanches, and the largest updates 114 sites.

The same operator runs the earthquake model of Olami, Feder, and Christensen. The drive loads every site of a fault
until the most stressed one reaches 1. A site at 1 or above slips to 0 and passes a fifth of its stress to each
neighbour.

```python continuation
def load(values, *, random, **kwargs):
    return values + (1.0 - values.max())


def slip(z, *around, **kwargs):
    return np.where(z >= 1.0, 0.0, z) + 0.2 * sum(np.where(neighbour >= 1.0, neighbour, 0.0) for neighbour in around)


def fault(s):
    stress = s.get_value('fault.stress')
    drive = DynamicLaw(target=stress, update=load, update_params={'arrays': True, 'stochastic': True})
    rule = DynamicLaw(target=stress, update=slip, update_params={'neighborhood': cross})
    relaxed = relax(stress, rule, lambda z: bool((z < 1.0).all()), drive=drive)
    return [DynamicLaw(target=stress, update=relaxed, label='earthquake')]


stress = np.random.default_rng(0).random((6, 6))
quakes = run('fault', LatticeSpace((6, 6), boundary='fixed'), fault, 200, 100, {'stress': stress}).events
len(quakes), max(event.size for event in quakes)
```

Every step triggers one earthquake, so 200 steps record 200 events, and the largest updates 66 sites.

In a forest, fire spreads in one step from a burning tree to the trees beside it. A tree is 1, a burning tree 2, and ash
0. Lightning strikes a random site, and the fire burns until no tree is alight.

```python continuation
def strike(values, *, random, **kwargs):
    following = values.copy()
    site = tuple(random.integers(values.shape))
    following[site] = np.where(following[site] == 1.0, 2.0, following[site])
    return following


def burn(z, *around, **kwargs):
    alight = sum(neighbour == 2.0 for neighbour in around) > 0
    return np.where(z == 2.0, 0.0, np.where((z == 1.0) & alight, 2.0, z))


def wildfire(s):
    tree = s.get_value('forest.tree')
    rule = DynamicLaw(target=tree, update=burn, update_params={'neighborhood': cross})
    drive = DynamicLaw(target=tree, update=strike, update_params={'arrays': True, 'stochastic': True})
    relaxed = relax(tree, rule, lambda z: bool((z < 2.0).all()), drive=drive)
    return [DynamicLaw(target=tree, update=relaxed, label='fire')]


fires = run('forest', LatticeSpace((8, 8), boundary='fixed'), wildfire, 1, 1, {'tree': 1.0}).events
fires[0].area
```

The first strike burns the whole forest, so the fire reaches all 64 sites.

In neuronal avalanches, a neuron whose potential reaches 1 fires, falls to 0, and passes a half of a unit to each
neighbour. The drive raises the potential of one neuron of a line, and `activity` counts the neurons that fire.

```python continuation
line = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


def charge(values, *, random, **kwargs):
    return values + 0.3 * (np.arange(values.size) == random.integers(values.size))


def fire(left, value, right, **kwargs):
    return value * (value < 1.0) + 0.5 * (left >= 1.0) + 0.5 * (right >= 1.0)


def neurons(s):
    potential = s.get_value('neurons.potential')
    relaxed = relax(
        potential,
        DynamicLaw(target=potential, update=fire, update_params={'neighborhood': line}),
        lambda v: bool((v < 1.0).all()),
        drive=DynamicLaw(target=potential, update=charge, update_params={'arrays': True, 'stochastic': True}),
        activity=lambda v: v >= 1.0,
    )
    return [DynamicLaw(target=potential, update=relaxed, label='avalanche')]


bursts = run('neurons', LatticeSpace(20, boundary='fixed'), neurons, 500, 500, {'potential': 0.0}).events
len(bursts) > 0, all(event.size >= event.area for event in bursts)
```

The line fires in bursts, and every burst fires at least as many times as it has distinct neurons.

The relaxation needs discrete time and a lattice or a network. The lattice solver applies the drive laws once, then
applies the rules again and again until `stable` holds. Each cascade that changes the lattice becomes an event in
`trajectory.events`, named by the label of the update law, with its size, the number of site updates, its duration, the
number of iterations, and its area, the number of distinct sites updated.

Its drive laws are updates of a whole array or local laws, updates with a neighbourhood, and its rules are local laws,
or updates of a whole array for a relaxation that sends parcels to random neighbours. The argument `activity` counts the
sites that topple, in place of the sites that change.

### Errors

The relaxation must end. A condition `stable` that never holds stops the step after `max_iter` iterations with a
`SolverError`.

```python continuation
from skcomplex.errors import SolverError


def stuck(s):
    height = s.get_value('stuck.height')
    drive = DynamicLaw(target=height, update=drop, update_params={'arrays': True, 'stochastic': True})
    rule = DynamicLaw(target=height, update=topple, update_params={'neighborhood': cross})
    relaxed = relax(height, rule, lambda z: bool((z < 0).all()), drive=drive, max_iter=50)
    return [DynamicLaw(target=height, update=relaxed, label='stuck')]


try:
    run('stuck', LatticeSpace((3, 3), boundary='fixed'), stuck, 1, 1, {'height': 0.0})
except SolverError as error:
    message = str(error)
message
```

The message reads "The cascade stuck is not stable after 50 iterations. Check its stability condition or raise
max_iter." The condition `z < 0` never holds for heights, and the fix is `z < 4`.

### In other fields

The interactions above model the sandpile, earthquakes, forest fires, and neuronal avalanches. A field also wraps the
drive and the relaxation in one interaction, with the threshold and the share as its arguments, as `TopplingInteraction`
does for the physics packages.

## fractional

The function `fractional` of `skcomplex.components.laws.utils` is the Caputo derivative of a fractional order. A
`DynamicLaw` whose target is `fractional(x, alpha)` states $D^\alpha x = f$, with the order `alpha` between 0 and 1. The
derivative weighs the whole past of the state, so a state it moves remembers its history. Charge in a dielectric, stress
in a viscoelastic material, and a drug held in tissue relax this way, slower than any exponential.

A state relaxes as $D^{0.5} x = -k x$ from 1.0. The exact solution is the Mittag-Leffler function $E_{0.5}(-k t^{0.5})$,
which equals $\operatorname{erfcx}(k t^{0.5})$ for this order.

```python
import numpy as np
from scipy.special import erfcx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import fractional
from skcomplex.types import Role
from skcomplex.systems import System


class AnomalousRelaxation(Interaction):
    def __init__(self, label, *, target: Role = 'charge', k=0.8, alpha=0.5):
        super().__init__(label)
        self.target = target
        self.k = k
        self.alpha = alpha

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=fractional(x, self.alpha), rate=-s.get_value('k') * x)]


system = System(
    components=[Element('charge', states={'x': 1.0}), AnomalousRelaxation('relax')],
).prepare()
trajectory = system.simulate(horizon=np.arange(11) * 0.5)
error = np.abs(trajectory.get_values('charge.x') - erfcx(0.8 * np.sqrt(trajectory.times))).max()
system.form_, type(system.solver_).__name__, bool(error < 1e-4)
```

The system prepares fractional differential equations, picks the predictor-corrector `FractionalSolver`, and follows the
exact solution to within `1e-4`.

Sage has no fractional derivative, so `fractional` carries the order and `prepare` reads it. The state gets the order of
its derivative, and a system with such a state is solved by a Caputo solver on a fixed grid from the start of the run:
`FractionalSolver` by default, or `FractionalSolver(method='l1')` and `FractionalSolver(method='grunwald-letnikov')`
given as the system's `solver`. The order 1 is the ordinary first derivative, so a sweep over the order reaches the
ordinary equation, solved by the default solver of ordinary equations.

Several rate laws on one fractional derivative add up, as for any state, and other states of the same system keep their
ordinary derivatives. The order is a number of the interaction, such as `self.alpha`, so `set_params(relax__alpha=0.7)`
followed by `prepare()` changes it.

### Errors

An order that is not a number in $(0, 1]$, or a derivative of anything but a state, raises a `ValidationError` when the
law is written. Every rate law of a state takes the same order, so a state with a fractional and an ordinary rate law
raises an error naming both orders, and so does a `noise` that targets a fractional derivative, since no solver
integrates noise of a fractional order.

```python continuation
from sage.all__sagemath_symbolics import var

from skcomplex.errors import ValidationError

try:
    fractional(var('x'), 1.5)
except ValidationError as raised:
    message = str(raised)
message
```

The message reads "The order of a fractional derivative is a number in (0, 1], but got 1.5. Give an order such as
`fractional(x, 0.5)`."

## Jumps

A jump, an entry of the `jumps` of a `DynamicLaw`, is a random event that changes states by whole amounts. With
`frequency`, events arrive as a Poisson process of that propensity. A small colony of bacteria divides at a rate of 0.5
per cell and dies at a rate of 0.4 per cell.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def divide_and_die(s):
    n = s.get_value('colony.n')
    return [
        DynamicLaw(jumps={'jump': {'frequency': s.get_value('colony.b') * n, 'change': {n: 1}}}),
        DynamicLaw(jumps={'jump': {'frequency': s.get_value('colony.d') * n, 'change': {n: -1}}}),
    ]


colony = Element('colony', states={'n': 10.0}, constants={'b': 0.5, 'd': 0.4})
life = Interaction('life', laws=divide_and_die)
colonies = System(components=[colony, life], random_state=0).prepare()
colonies.simulate(horizon=np.arange(3) * 5.0).get_values('colony.n').tolist()
```

This run counts 10, 6, and 25 cells. The mean grows as $10 e^{0.1 t}$, but a small colony fluctuates far from it.

The same law runs a queue. Customers arrive at a rate of 2 per minute, and the desk serves them at a rate of 3 per
minute while anyone waits.

```python continuation
from skcomplex.components.laws.utils import where


def arrive_and_leave(s):
    q = s.get_value('desk.q')
    return [
        DynamicLaw(jumps={'jump': {'frequency': s.get_value('desk.arrival'), 'change': {q: 1}}}),
        DynamicLaw(jumps={'jump': {'frequency': where(q > 0, s.get_value('desk.service'), 0), 'change': {q: -1}}}),
    ]


desk = Element('desk', states={'q': 0.0}, constants={'arrival': 2.0, 'service': 3.0})
queue = Interaction('queue', laws=arrive_and_leave)
lengths = System(components=[desk, queue], random_state=0).prepare().simulate(horizon=1000)
round(float(lengths.get_values('desk.q').mean()), 1)
```

The mean length of the queue over 1000 minutes is 2.1. Queueing theory gives 2 when customers arrive at 2/3 of the rate
of service.

The law needs continuous time. Jump laws give a Markov chain in continuous time, and `GillespieSolver` draws the time of
the next event and which event fires, an exact stochastic simulation. With `waiting` in place of `frequency`, each
firing waits a drawn time and applies `reset`, and `RenewalSolver` runs it.

Rates and noises move the states between jumps. An interaction that binds several elements returns jump laws that change
the states of all of them at once, as a reaction does.

### Errors

The changes are fixed numbers or functions of the states. A symbol in a change would make its size unknown before the
run, and preparing a system with it raises a `ValidationError`.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

pool = Element('pool', constants={'n': 5.0, 'k': 1.0})
draining = Interaction(
    'draining',
    laws=lambda s: [
        DynamicLaw(
            jumps={
                'jump': {'frequency': s.get_value('pool.n'), 'change': {s.get_value('pool.n'): s.get_value('pool.k')}}
            }
        )
    ],
)
try:
    System(components=[pool, draining]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the jump of `n` has the increment `k`, which holds a symbol, and asks for a number or a function
`f(t, values)`.

### In other fields

The colony above comes from population biology and the queue from operations research. Chemistry writes each reaction as
a jump law whose changes are the stoichiometric numbers.

## Events

An event, an entry of the `events` of a `DynamicLaw`, resets states, or ends the run, when an expression of the states,
its guard, crosses zero. A ball dropped from a height of 1 metre bounces off the floor and keeps 80 percent of its
speed.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def bounce(s):
    h, e = s.get_value('ball.h'), s.get_value('ball.e')
    speed = s.get_value('ball.h', order=1)
    return [
        DynamicLaw(target=s.get_value('ball.h', order=2), rate=-9.81),
        DynamicLaw(events={'event': {'when': h, 'reset': {speed: -e * speed}, 'direction': -1}}),
    ]


ball = Element('ball', states={'h': 1.0}, constants={'e': 0.8})
system = System(components=[ball, Interaction('bounce', laws=bounce)])
trajectory = system.prepare().simulate(horizon=2)
[round(event.time, 3) for event in trajectory.events]
```

The ball hits the floor at 0.452, 1.174, and 1.752 seconds. The first time is $\sqrt{2 / 9.81}$, and each flight after a
bounce lasts 0.8 times the one before.

The same law fires a neuron. The potential of a leaky integrate-and-fire neuron rises toward the input current, and when
it reaches the threshold 1 it resets to 0.

```python continuation
def fire(s):
    v = s.get_value('neuron.v')
    return [
        DynamicLaw(
            target=v.diff(s.get_value('time')), rate=(s.get_value('neuron.current') - v) / s.get_value('neuron.tau')
        ),
        DynamicLaw(events={'event': {'when': v - 1, 'reset': {v: 0}, 'direction': 1}}),
    ]


neuron = Element('neuron', states={'v': 0.0}, constants={'current': 1.5, 'tau': 10.0})
system = System(components=[neuron, Interaction('fire', laws=fire)])
spikes = system.prepare().simulate(horizon=np.arange(501) * 0.1).events
[round(event.time, 2) for event in spikes]
```

The neuron fires at the times 10.99, 21.97, 32.96, and 43.94, once every $10 \ln 3$.

The law needs continuous time. The solver watches the sign of the guard, locates the crossing on its interpolant within
its tolerance, applies every reset at once, and restarts the integration from there. The trajectory keeps each crossing
with its time and the states before and after it, and a `terminal` crossing ends the run.

It leaves the equations as they are, so it combines with rates and noises. An interaction returns it with its other
laws, so a threshold can read the states of several elements.

### Errors

A guard that crosses zero again right after its reset raises an error that names the chattering event. The direction is
`1` for upward crossings, `-1` for downward ones, or `0` for both, and preparing a system with it raises a
`ValidationError` for any other value.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

ball = Element('ball', constants={'h': 1.0})
bounce = Interaction(
    'bounce',
    laws=lambda s: [DynamicLaw(events={'event': {'when': s.get_value('ball.h'), 'direction': 2}})],
)
try:
    System(components=[ball, bounce]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "The direction of a crossing is -1, 0, or 1, but got 2." The fix is `direction=-1` for a fall.

### In other fields

The neuron above comes from neuroscience, and a thermostat of engineering switches a heater with the same law when the
temperature crosses a set point.

## Rates of an operator

A `DynamicLaw` whose `rate` is an operator adds a Hermitian operator to the generator $H$ of the linear evolution
$dx/dt = -i H x$, which is the Schrödinger equation of a closed quantum system, with $\hbar = 1$. Its operator is built
with `local_operator` from the operators of the Hilbert space of an element. An element holds a state in a Hilbert space
when one of its values gives the `dimension`, the `operators`, the `basis`, and the `display` of that space and names
the compiler of operator dynamics. A field of strength 1 along `x` turns a two-level atom from up to down and back, a
Rabi oscillation.

```python fixture:extra_physics_quantum
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import local_operator
from skcomplex.engine.compile import OperatorCompiler
from skcomplex.systems import System
from skcomplex.types import Observable


class Qubit:
    dimension, basis, display = 2, {'up': 0, 'down': 1}, 'z'
    operators = {
        'x': (np.array([[0.0, 1.0], [1.0, 0.0]]), True),
        'z': (np.diag([1.0, -1.0]), True),
        'minus': (np.array([[0.0, 0.0], [1.0, 0.0]]), False),
    }

    def _get_compiler(self):
        return OperatorCompiler()


atom = Element('atom', states={'psi': 'up'}, constants={'hilbert': Qubit()})
drive = Interaction(
    'drive',
    laws=lambda s: [DynamicLaw(rate=local_operator(s.get_value('atom.psi'), 'x') / 2)],
)
z = Observable('z', element='atom', variable='z')
system = System(components=[atom, drive], observables=[z]).prepare()
(system.simulate(horizon=np.arange(5) * (np.pi / 2)).get_values('atom.z').round(3) + 0.0).tolist()
```

The expectation of `z` reads 1, 0, -1, 0, and 1 over one period, which is $\cos t$.

The law needs continuous time. Every element whose state lies in a Hilbert space names the `OperatorCompiler`, which
builds the matrix of every operator on the tensor product of the spaces of the elements and adds the operator of every
such rate into `H`. `LindbladSolver` runs the result by default, and `UnitarySolver` takes it as well, both through
QuTiP from the extra `physics-quantum`.

Operator rates add up, so each coupling of a model writes its own law, such as a field on every spin and an exchange
between neighbours. A jump whose `change` is an operator adds an irreversible term and makes the system open.

### Errors

The generator must be Hermitian, so a law with a ladder operator alone raises a `ValidationError` when the system is
prepared.

```python continuation fixture:extra_physics_quantum
from skcomplex.errors import ValidationError

ladder = Interaction(
    'ladder',
    laws=lambda s: [DynamicLaw(rate=local_operator(s.get_value('atom.psi'), 'minus'))],
)
try:
    System(components=[atom, ladder]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the operator rate of `ladder` is not Hermitian and asks to add `dagger(term)`, the adjoint of
every term that is not Hermitian, to the `rate`.

## Jumps of an operator

A jump whose `change` is an operator, a collapse operator $L$, adds one Lindblad term with its `frequency` as the rate
$\gamma$ to the master equation of the density matrix $\rho$,

$$\gamma \left(L \rho L^\dagger - \tfrac{1}{2} (L^\dagger L \rho + \rho L^\dagger L)\right).$$

It makes a system open, so that it loses energy or coherence to its surroundings. The atom of the operator rate above,
left alone with the lowering operator `minus`, decays from up to down by spontaneous emission.

```python continuation fixture:extra_physics_quantum
decay = Interaction(
    'decay',
    laws=lambda s: [
        DynamicLaw(jumps={'emit': {'frequency': 1.0, 'change': local_operator(s.get_value('atom.psi'), 'minus')}})
    ],
)
system = System(components=[atom, decay], observables=[z]).prepare()
((1 + system.simulate(horizon=np.arange(3.0)).get_values('atom.z')) / 2).round(3).tolist()
```

The probability of the up state falls to 0.368 and 0.135, which is $e^{-t}$ at the rate 1.

A drive and a decay together give a damped Rabi oscillation, which settles toward a mixture.

```python continuation fixture:extra_physics_quantum
damped = Interaction(
    'damped',
    laws=lambda s: [
        DynamicLaw(
            rate=local_operator(s.get_value('atom.psi'), 'x') / 2,
            jumps={'emit': {'frequency': 0.2, 'change': local_operator(s.get_value('atom.psi'), 'minus')}},
        ),
    ],
)
system = System(components=[atom, damped], observables=[z]).prepare()
system.simulate(horizon=np.arange(3) * np.pi).get_values('atom.z').round(3).tolist()
```

The expectation of `z` swings from 1 to -0.657 and back to 0.378, less far each half period than the undamped -1 and 1.

The law needs continuous time. The `OperatorCompiler` stores the state of a system with collapse jumps as a density
matrix, and `LindbladSolver`, the default, solves the master equation with QuTiP from the extra `physics-quantum`.
`JumpTrajectoriesSolver` samples the same equation by random jumps of a pure state, which costs less for large systems.

Every collapse jump adds its own term, so a qubit that decays and loses its phase takes two jumps, one with `minus` and
one with `z`. Operator rates give the reversible term of the same evolution.

### Errors

A rate is a non-negative number or a symbolic expression, so a negative rate raises a `ValidationError` when the system
is prepared.

```python continuation fixture:extra_physics_quantum
gain = Interaction(
    'gain',
    laws=lambda s: [
        DynamicLaw(jumps={'gain': {'frequency': -1.0, 'change': local_operator(s.get_value('atom.psi'), 'minus')}})
    ],
)
try:
    System(components=[atom, gain]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the collapse jump of `gain` has the frequency -1, which is not a non-negative number.

## Constraints

The `constraint` of a `StaticLaw` gives an equation that is linear in the highest derivatives of its states, as Newton's
second law is linear in the acceleration. The pendulum $m l \theta'' = -m g \sin \theta$ is one such equation, written
as it reads.

```python
import numpy as np

from sage.all__sagemath_symbolics import sin

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.systems import System


def swing(s):
    theta, m, l = s.get_value('bob.theta'), s.get_value('bob.m'), s.get_value('bob.l')
    return [StaticLaw(constraint=m * l * theta.diff(s.get_value('time'), 2) == -m * 9.81 * sin(theta))]


bob = Element('bob', states={'theta': 0.1}, constants={'m': 1.0, 'l': 1.0})
system = System(
    components=[bob, Interaction('swing', laws=swing)])
system.prepare().simulate(horizon=np.arange(3.0)).get_values('bob.theta').round(3).tolist()
```

The angle swings from 0.1 to -0.1 after one second and back to 0.1 after two, close to the small period
$2 \pi \sqrt{l / g}$ of 2.006 seconds.

The same law gives the charge `q` of a series circuit of an inductor, a resistor, and a capacitor,
$L q'' + R q' + q / C = 0$.

```python continuation
def discharge(s):
    q, L, R, C = s.get_value('rlc.q'), s.get_value('rlc.L'), s.get_value('rlc.R'), s.get_value('rlc.C')
    return [StaticLaw(constraint=L * q.diff(s.get_value('time'), 2) + R * q.diff(s.get_value('time')) + q / C == 0)]


rlc = Element('rlc', states={'q': 1.0}, constants={'L': 1.0, 'R': 0.5, 'C': 0.25})
system = System(
    components=[rlc, Interaction('discharge', laws=discharge)])
system.prepare().simulate(horizon=np.arange(4.0)).get_values('rlc.q').round(3).tolist()
```

The charge oscillates and decays: 1, -0.223, -0.467, and 0.428.

The law needs continuous or static time. The compiler collects every equation of the system, solves them together for
the highest derivatives, adds the rate laws on the same states, and reduces the result to first order. `ScipyODESolver`
then integrates it. Equations that share a `target` add into one before the solve.

Equations of several components couple through their derivatives, as the two angles of a double pendulum do through a
mass matrix. `EulerLagrangeInteraction` and the balances of circuits return equation laws, and a `DynamicLaw` with a
`rate` on the same state adds a force.

### Errors

The relation must be linear in the highest derivatives. It is solved symbolically, so neither side can be a function.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

pendulum = Element('pendulum', constants={'x': 1.0})
balance = Interaction(
    'balance',
    laws=lambda s: [StaticLaw(constraint=lambda t, values: 0.0 == 0.0)],
)
try:
    System(components=[pendulum, balance]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that equations are solved symbolically, so a side cannot be a function, and asks for a `DynamicLaw` on
the highest derivative with the function as its `rate`.

### In other fields

The circuit above comes from electrical engineering and the pendulum from mechanics. A robot arm writes one equation per
joint in the same way.

## Objectives

The `objective` of a `StaticLaw` gives a scalar function of states, $U(x)$, that a static system minimises over the
states in `over`. A mass hung on a spring of stiffness `k` comes to rest where its potential energy $k x^2 / 2 - m g x$
is least, at $x = m g / k$.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.systems import System
from skcomplex.types import Role


class HangingInteraction(Interaction):
    def __init__(self, label, *, target: Role = 'mass', k=50.0, m=2.0):
        super().__init__(label)
        self.target = target
        self.k = k
        self.m = m

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [StaticLaw(objective=s.get_value('k') * x**2 / 2 - s.get_value('m') * 9.81 * x, over=x)]


mass = Element('mass', states={'x': 0.0})
hanging = System(components=[mass, HangingInteraction('spring')]).prepare()
round(float(hanging.simulate(horizon=1.0).get_values('mass.x')[0]), 4)
```

The mass rests 0.3924 below the hook, which is $2 \cdot 9.81 / 50$.

The same law allocates a budget. A household splits one unit of money between two goods to maximise the utility
$\log a + 2 \log b$, which is the same as minimising its negative under the budget $a + b = 1$.

```python continuation
from sage.all__sagemath_symbolics import log


def spend(s):
    utility = log(s.get_value('a.x')) + 2 * log(s.get_value('b.x'))
    return [
        StaticLaw(objective=-utility, over=[s.get_value('a.x'), s.get_value('b.x')]),
        StaticLaw(constraint=s.get_value('a.x') + s.get_value('b.x') == 1, over=s.get_value('b.x')),
    ]


goods = [Element('a', states={'x': 0.5}), Element('b', states={'x': 0.5})]
spending = Interaction('spending', laws=spend)
budget = System(components=[*goods, spending]).prepare().simulate(horizon=1.0)
round(float(budget.get_values('a.x')[0]), 4), round(float(budget.get_values('b.x')[0]), 4)
```

The household spends a third on the first good and two thirds on the second, in the ratio of the weights.

An objective makes its system static, so the system needs no time of its own. The compiler adds the objectives of every
component into one, and `MinimizeSolver`, the default solver of such a system, minimises it with
`scipy.optimize.minimize` and the exact gradient. A constraint the compiler solves explicitly fixes its state from the
others, and a constraint it cannot solve holds as an equality constraint of the minimisation.

Objectives add up, so several interactions can each add a cost to the same states. Constraint laws hold at the minimum.

### Errors

The objective is minimised with its exact gradient, so it must be a symbolic expression, and it must name the states it
varies.

```python continuation
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.errors import ValidationError
from skcomplex.systems import System

design = Element('design', constants={'x': 1.0})
cost = Interaction(
    'cost', laws=lambda s: [StaticLaw(objective=lambda values: 0.0, over=s.get_value('design.x'))]
)
try:
    System(components=[design, cost]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that an objective is minimised with its exact gradient, so its value is a symbolic expression.

### In other fields

The hanging mass comes from mechanics and the household from economics. The loss of a statistical model, minimised over
its weights, is another.

## RequirementsResult

`get_requirements()` of an interaction returns a `RequirementsResult`, what it needs of the elements its roles bind: its
roles, with the states each reads, and the law classes it returns when it declares them. An `Interaction` takes its laws
as a function of its roles, so its law classes are known only once a system binds the roles and runs it.

```python
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.types import RequirementsResult

growth = Interaction(
    'growth', laws=lambda s: [DynamicLaw(target=s.get_value('rabbits.n').diff(s.get_value('time')), rate=1.0)]
)
requirements = growth.get_requirements()
isinstance(requirements, RequirementsResult), list(requirements.roles), requirements.laws
```

The interaction reads the role `target`, and its laws are empty until a system runs it.

See its [API entry][skcomplex.components.types.RequirementsResult].

## Migrating from the seven law classes

The two laws replace the seven classes of earlier versions, `RateLaw`, `NoiseLaw`, `UpdateLaw`, `JumpLaw`, `EventLaw`,
`ConstraintLaw`, and `ObjectiveLaw`, and the two operator laws `GeneratorLaw` and `DissipatorLaw`. Each old field has
one place in a `DynamicLaw` or a `StaticLaw`, and every field is given by keyword.

| Old | New |
|---|---|
| the target of `RateLaw`, `NoiseLaw`, and `UpdateLaw` | `DynamicLaw(target=...)` |
| `RateLaw.value` | `DynamicLaw(rate=...)` |
| `NoiseLaw.value` | `DynamicLaw(noise=...)` |
| `convention`, `process`, `conserved`, and `hurst` of `NoiseLaw` | keys of `DynamicLaw(noise_params=...)` |
| `UpdateLaw.value` | `DynamicLaw(update=...)` |
| `UpdateLaw(increment=True)` | `DynamicLaw(increment=...)` |
| the other fields of `UpdateLaw`, and `order` of its `schedule_params` | keys of `DynamicLaw(update_params=...)` |
| the schedule and the phase of an `UpdateLaw` | `IterationSolver(schedules=..., phases=...)`, by the label of the law |
| `JumpLaw` | an entry of `DynamicLaw(jumps={name: {...}})`, with `frequency`, `probability`, or `waiting`, and `change` or `reset` |
| `EventLaw` | an entry of `DynamicLaw(events={name: {...}})`, with `when`, `reset`, `direction`, and `stop` |
| `GeneratorLaw(H)` | `DynamicLaw(rate=H)` with an operator `H` |
| `DissipatorLaw(L, rate)` | an entry of `DynamicLaw(jumps=...)` with `change=L` and `frequency=rate` |
| `ConstraintLaw` | `StaticLaw(constraint=...)` |
| `ConstraintLaw.target` | `StaticLaw(over=...)` |
| `ObjectiveLaw.value` and `terminal` | `StaticLaw(objective=...)`, with `integral` and `final` |
| `ObjectiveLaw.targets` and `controls` | `StaticLaw(over=...)` |
| `ObjectiveLaw.active` | `StaticLaw(active=...)` |
| `infeasible` and `duals` of `ObjectiveLaw` | keys of `StaticLaw(objective_params=...)` |

Messages name the law and the field, such as `DynamicLaw rate` or `StaticLaw objective`.
