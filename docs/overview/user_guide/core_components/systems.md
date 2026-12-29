# Systems

A `System` holds elements, interactions, other systems, and a space, as a `Pipeline` holds its steps, and the
[overview](../../../index.md#overview) shows how `prepare` and `simulate` run it. A `BaseSystem` builds its system from
its params, so you can set, sweep, and calibrate them. The [systems page](../../../components/systems.md) compares the
system classes and holds their fact sheets.

## System

A `System` holds the components of a model as they are given. Prey grow and predators hunt them on every site of a
lattice of three by three sites, and prey move between neighbouring sites. The prey start unevenly, with more on the
first site and fewer on the third.

```python
import numpy as np
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System

prey = [1.5, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
habitats = Element('habitats', states={'prey': prey, 'predators': 0.5}, space=LatticeSpace((3, 3)))
births = Interaction(
    'births',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('habitats.prey').diff(s.get_value('time')),
            rate=s.get_value('habitats.prey') * (1.0 - s.get_value('habitats.predators')),
        )
    ],
)
hunting = Interaction(
    'hunting',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('habitats.predators').diff(s.get_value('time')),
            rate=s.get_value('habitats.predators') * (s.get_value('habitats.prey') - 1.0),
        )
    ],
)
dispersal = Interaction(
    'dispersal',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('habitats.prey').diff(s.get_value('time')),
            rate=neighbors(s.get_value('habitats.other').prey - s.get_value('habitats.prey')),
        )
    ],
)
ecosystem = System('ecosystem', components=[habitats, births, hunting, dispersal])
ecosystem.prepare().simulate(horizon=np.arange(3) * 2.0).get_values('habitats.prey').mean(axis=1).round(2).tolist()
```

The mean prey over the lattice rises to 1.65 and falls to 0.52, a cycle of Lotka and Volterra. The element on the
lattice holds one member per site, and its value `predators` starts at 0.5 on every site.

The same class holds a savings account. Interest of 5 percent a year grows the balance, and withdrawals of 120 a year
draw it down.

```python continuation
account = Element('account', states={'x': 1000.0})
interest = Interaction(
    'interest',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('account.x').diff(s.get_value('time')), rate=0.05 * s.get_value('account.x'))
    ],
)
withdrawals = Interaction(
    'withdrawals',
    laws=lambda s: [DynamicLaw(target=s.get_value('account.x').diff(s.get_value('time')), rate=-120.0)],
)
savings = System('savings', components=[account, interest, withdrawals])
savings.prepare().simulate(horizon=np.arange(3) * 5.0).get_values('account.x').round(2).tolist()
```

The withdrawals exceed the interest, so the balance falls to 602.36 after five years and to 91.79 after ten.

`prepare` checks every component, binds the interactions to the elements their roles name, and compiles the laws of
every component into one problem. The kinds of the laws choose the form of the problem and its default solver, and
`prepare` sets the attributes it learns, such as `form_` and `solver_`.

```python continuation
ecosystem.form_, type(ecosystem.solver_).__name__
```

The rate laws of the ecosystem make ordinary differential equations, so `ScipyODESolver` integrates it.

A system nests other systems through `components`, and an interaction names an element of a nested system by its path, such
as `savings/account`. A family fund grows by 10 percent a year of the balance of the nested account, a matching gift
that the account itself does not pay.

```python continuation
fund = Element('fund', states={'x': 0.0})
deposit = Interaction(
    'deposit',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('fund.x').diff(s.get_value('time')), rate=0.1 * s.get_value('savings/account.x'))
    ],
)
family = System('family', components=[fund, deposit, savings]).prepare()
trajectory = family.simulate(horizon=np.arange(3.0))
trajectory.get_values('savings/account.x').round(2).tolist(), trajectory.get_values('fund.x').round(2).tolist()
```

The account falls to 928.22 and 852.76 under its own laws, and the fund grows to 96.44 and 185.52. A nested system may
also be a `BaseSystem` subclass, which the system replaces by the system it builds.

### Errors

Every role must name an element of the system, and `prepare` raises a `RoleError`, a kind of `ValidationError`, for a
path that names none.

```python continuation
from skcomplex.errors import ValidationError

typo = Interaction(
    'interest',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('acount.x').diff(s.get_value('time')), rate=0.05 * s.get_value('acount.x'))
    ],
)
try:
    System(components=[account, typo]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the interaction `interest` binds the role `target` to `acount`, which is not an element or group
path of the system. The fix is the label of the element, `account`.

### In other fields

The systems of the [gallery](https://georgedouzas.github.io/scikit-complexity) are scripts. Each script defines a
`BaseSystem` subclass whose `_build_system` returns the `System` of its components, as the next section shows, and then
runs it. The [Lotka-Volterra
script](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py)
holds the prey and predators above without the lattice.

See its [API entry][skcomplex.systems.System].

## Element

An `Element` is a system of the states and constants of one thing or a group, so it also prepares and simulates on its
own. A ball held at a height of 10 metres has no law that changes its height, and a state that no law changes keeps its
start value.

```python
from skcomplex.systems import Element

ball = Element('ball', states={'x': 10.0}, constants={'m': 1.0})
trajectory = ball.prepare().simulate(horizon=1.0)
float(trajectory.get_values('ball.x')[-1])
```

The height stays at 10.0. The [elements page](elements.md) shows groups, agents, and elements on a space.

### Errors

An element holds elements only, and `prepare` raises a `ValidationError` for an interaction among its components.

```python continuation
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction

try:
    Element('ball', states={'x': 1.0}, components=[Interaction('gravity')]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads that the element `ball` holds the interaction `gravity`, and that a `System` holds components of
every kind.

See its [API entry][skcomplex.systems.Element].

## Interaction

An `Interaction` is a system of laws that change the values of elements. Alone it has no element to act on, so its run
is static and lists its constants.

```python
from skcomplex.systems import Interaction

field = Interaction('field', constants={'g': 9.81})
field.prepare().constants_
```

The constants are `('field.g',)`. The [interactions page](interactions.md) shows laws that act on elements.

An interaction may also hold states of its own, such as the strength of a synapse. On the edges of a network it holds
one value per edge, and its laws read it by its name alone.

```python
import networkx as nx
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import Element, Interaction, System


def strengthen(system):
    activity = system.get_value('neurons.x', at='source') * system.get_value('neurons.x', at='target')
    return [DynamicLaw(target=system.get_value('w', order=1), rate=activity)]


network = NetworkSpace(nx.path_graph(4))
neurons = Element('neurons', states={'x': [1.0, 1.0, 0.0, 0.0]}, space=network)
synapse = Interaction('synapse', states={'w': 0.0}, space=network.get_cells('edges'), laws=strengthen)
trajectory = System(components=[neurons, synapse]).prepare().simulate(horizon=1.0)
[round(float(w), 2) for w in trajectory.get_values('synapse.w')[-1]]
```

The trajectory names the strength `synapse.w`, and only the edge between the two active neurons grows, to 1.

### Errors

An interaction holds interactions only, and `prepare` raises a `ValidationError` for an element among its components.

```python continuation
from skcomplex.errors import ValidationError
from skcomplex.systems import Element

try:
    Interaction('forces', components=[Element('ball', states={'x': 1.0})]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads that the interaction `forces` holds the element `ball`, and that a `System` holds components of
every kind.

See its [API entry][skcomplex.systems.Interaction].

## BaseSystem

A `BaseSystem` is the base of a system class that builds its components from its params. The subclass takes them as
arguments of its `__init__` and stores each under the same name, as a scikit-learn estimator does, and its
`_build_system` returns the `System` of its components, which `prepare` keeps as `system_`. An outbreak grows
logistically in a town, at the rate `beta` among `population` people.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import BaseSystem, System


class OutbreakSystem(BaseSystem):
    def __init__(
        self,
        *,
        beta=0.3,
        population=1000.0,
        label='outbreak',
        random_state=None,
        observables=(),
        invariants=None,
        bindings=None,
        learning=None,
        learning_params=None,
        solver='auto',
        solver_params=None,
        backend='auto',
        backend_params=None,
    ):
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.beta = beta
        self.population = population

    def _build_system(self):
        infected = Element('infected', states={'x': 10.0})
        growth = lambda x: self.beta * x * (1 - x / self.population)
        laws = lambda s: [
            DynamicLaw(
                target=s.get_value('infected.x').diff(s.get_value('time')), rate=growth(s.get_value('infected.x'))
            )
        ]
        spread = Interaction('spread', laws=laws)
        return System(self.label, components=[infected, spread])


outbreak = OutbreakSystem()
trajectory = outbreak.prepare().simulate(horizon=np.arange(4) * 10.0)
outbreak.get_params(), trajectory.get_values('infected.x').round(1).tolist()
```

`simulate` takes the frames 0, 10, 20, and 30 from the horizon of the call. The infected number 168.7 after ten days,
803.0 after twenty, and 987.9 after thirty.

In physics a cup of coffee cools toward the temperature of the room by the law of Newton. The same pattern gives it the
cooling rate `k` and the room temperature as constants, and `set_params` changes one of them.

```python continuation
class CoolingSystem(BaseSystem):
    def __init__(
        self,
        *,
        k=0.1,
        room=20.0,
        label='cup',
        random_state=None,
        observables=(),
        invariants=None,
        bindings=None,
        learning=None,
        learning_params=None,
        solver='auto',
        solver_params=None,
        backend='auto',
        backend_params=None,
    ):
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.k = k
        self.room = room

    def _build_system(self):
        cup = Element('coffee', states={'T': 90.0})
        newton = lambda T: -self.k * (T - self.room)
        laws = lambda s: [
            DynamicLaw(target=s.get_value('coffee.T').diff(s.get_value('time')), rate=newton(s.get_value('coffee.T')))
        ]
        cooling = Interaction('cooling', laws=laws)
        return System(self.label, components=[cup, cooling])


cup = CoolingSystem()
minutes = np.arange(3) * 10.0
before = cup.prepare().simulate(horizon=minutes).get_values('coffee.T').round(1).tolist()
after = cup.set_params(k=0.05).prepare().simulate(horizon=minutes).get_values('coffee.T').round(1).tolist()
before, after
```

With $k = 0.1$ the coffee falls from 90 to 45.8 and 29.5 degrees, and with $k = 0.05$ it cools more slowly, to 62.5 and
45.8 degrees.

`prepare` calls `_build_system`, which builds the components from the current params, applies the observables, the
solver, and the backend of the system to them, and prepares them as `system_`. A param set after `prepare` asks for
`prepare` again before the next run, and `clone` copies the params, as for any scikit-learn estimator.

```python continuation
from sklearn.base import clone

copy = clone(cup)
copy.get_params(), type(copy.prepare().system_).__name__
```

The clone has the cooling rate 0.05 that `set_params` gave the cup, and its components form a `System`.

A system class nests inside a `System` through `components`, and its states are named by its path, such as
`outbreak/infected.x`. Its params are what calibration fits and what experiments sweep.

```python continuation
town = System('town', components=[OutbreakSystem()]).prepare()
town.simulate(horizon=np.arange(2) * 10.0).get_values('outbreak/infected.x').round(1).tolist()
```

The nested outbreak reaches 168.7 infected after ten days, as it does alone.

### Errors

A system simulates only once it is prepared, and again after a param changes, so a run raises a `NotPreparedError` that
names the param.

```python continuation
from skcomplex.errors import NotPreparedError

try:
    outbreak.set_params(beta=0.5).simulate(horizon=30)
except NotPreparedError as error:
    message = str(error)
message
```

The message says that the param `beta` of the system changed since it was prepared and asks to call `prepare()` again.

### In other fields

The outbreak above comes from epidemiology and the cooling from physics. Each script of the gallery writes its system
the same way, with a docstring that states its params and its references. To use one, copy its class into your own code,
as [Share a system](../share.md) shows for a class of your own.

See its [fact sheet](../../../components/systems.md#basesystem) and its [API entry][skcomplex.systems.BaseSystem].

## Params of a run

The params of a run go to the constructor, the history to `prepare(data)`, and the horizon and the drivers to
`simulate(horizon, data)`, as [Simulate](../simulate.md#params-of-a-run) explains. An outbreak runs for a month, in
frames ten days apart.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import BaseSystem, System


class OutbreakSystem(BaseSystem):
    def __init__(
        self,
        *,
        beta=0.3,
        label='outbreak',
        random_state=None,
        observables=(),
        invariants=None,
        bindings=None,
        learning=None,
        learning_params=None,
        solver='auto',
        solver_params=None,
        backend='auto',
        backend_params=None,
    ):
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.beta = beta

    def _build_system(self):
        infected = Element('infected', states={'x': 10.0})
        growth = lambda s: self.beta * s.target.x * (1 - s.target.x / 1000)
        spread = Interaction(
            'spread',
            roles={'target': 'infected'},
            laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=growth(s))],
        )
        return System(self.label, components=[infected, spread])


outbreak = OutbreakSystem().prepare()
outbreak.simulate(horizon=np.arange(4) * 10.0).times.tolist()
```

The run takes its frames from the horizon of the call, at 0, 10, 20, and 30.

A pendulum in mechanics runs with a fixed step of Runge and Kutta of order four. This pendulum class sets
`RungeKuttaSolver` as the default of its `solver` param, and `prepare` passes it to the system it builds.

```python continuation
from skcomplex.engine.solvers import RungeKuttaSolver

PENDULUM_SOLVER = RungeKuttaSolver(dt=0.01)


class PendulumSystem(BaseSystem):
    def __init__(
        self,
        *,
        length=1.0,
        label='pendulum',
        random_state=None,
        observables=(),
        invariants=None,
        bindings=None,
        learning=None,
        learning_params=None,
        solver=PENDULUM_SOLVER,
        solver_params=None,
        backend='auto',
        backend_params=None,
    ):
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.length = length

    def _build_system(self):
        bob = Element('bob', states={'theta': 0.1})
        gravity = Interaction(
            'gravity',
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('bob.theta').diff(s.get_value('time'), 2),
                    rate=-9.81 / self.length * s.get_value('bob.theta'),
                )
            ],
        )
        return System(self.label, components=[bob, gravity])


pendulum = PendulumSystem().prepare()
type(pendulum.solver_).__name__, pendulum.simulate(horizon=np.arange(3) * 3.0).get_values('bob.theta').round(3).tolist()
```

The period of a pendulum of one metre is about two seconds, so the angle is -0.1 radians after three seconds, on the far
side, and 0.1 again after six.

The horizon of `simulate` is a number or an array. A number is an end time, with frames at the default spacing of the
form, and an array gives the frame times.

```python continuation
spaced, given = outbreak.simulate(horizon=10), outbreak.simulate(horizon=[5.0, 10.0])
len(spaced.times), given.times.tolist()
```

The end time of 10 days gives frames 0.01 apart, the default spacing of ordinary differential equations over that time,
1001 of them. The array gives the frames 5 and 10 after the start at 0.

`prepare` takes the data of the history. A state given with no time starts the run, and the param `bindings` names the
system variable of a data variable whose name differs, with its role.

```python continuation
reported = OutbreakSystem(bindings={'cases': ('infected.x', 'start')}).prepare({'cases': 100.0})
reported.bindings_, reported.simulate(horizon=np.arange(4) * 10.0).get_values('infected.x').round(1).tolist()
```

The outbreak starts from 100 reported cases. [Simulate](../simulate.md#data-and-its-roles) shows data that drive a run,
observations that a run is nudged toward, and training data.

`random_state`, `observables`, `invariants`, `bindings`, `learning`, `learning_params`, `solver`, and `backend` are
params of a `BaseSystem`, so `set_params`, `clone`, and the experiments see them. The horizon and the data are arguments
of `prepare` and `simulate`, which the experiments pass on.

### Errors

A system that is not static runs only to the horizon of the call, so a call without one raises a `ValidationError`. A
static system, one that only solves objectives or constraints, runs without a horizon, to its one frame at the start
time.

```python continuation
from skcomplex.errors import ValidationError

try:
    outbreak.simulate()
except ValidationError as error:
    message = str(error)
message
```

The message says that the system `'outbreak'` runs to the horizon of the call and asks to pass one to `simulate`, an end
time such as `simulate(horizon=10)` or the frame times such as `simulate(horizon=np.linspace(0.0, 10.0, 101))`. The end
time and the spacing are not params of the constructor, so `OutbreakSystem(until=30)` raises a `TypeError`.

### In other fields

A field states the horizon of its model in the call, not in the class, such as a season of an epidemic that lasts sixty
days, in frames of twenty days.

```python continuation
season = np.arange(4) * 20.0
OutbreakSystem().prepare().simulate(horizon=season).times.tolist()
```

The season has frames at 0, 20, 40, and 60 days.

The params of a run belong to [`BaseSystem`](#basesystem), and the horizon and the data are arguments of its methods.
