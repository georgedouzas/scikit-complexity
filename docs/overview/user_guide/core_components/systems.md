# Systems

A system composes elements, interactions, nested systems, and a space into one model. Elements hold the values,
interactions set the laws that change them, and a space places the members of an element. A `System` takes these
components as settings, `prepare(data)` compiles them into one problem and takes the history, and
`simulate(horizon, data)` runs it, as the constructor, `fit`, and `predict` do for a scikit-learn estimator. A
`BaseSystem` builds its system from the parameters of a model, so users can set, sweep, and calibrate them. The call
to `simulate` gives the horizon, as `predict` takes the rows. [How the components fit](index.md) shows the families
together, and the [systems page](../../../components/systems.md) compares the system classes and holds their fact
sheets.

## System

A `System` holds the components of a model as they are given. Here prey grow and predators hunt them on every site of
a lattice of three by three sites, and prey move between neighbouring sites. The prey start unevenly, with more on the
first site and fewer on the third.

```python
import numpy as np
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System

prey = [1.5, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
habitats = Element('habitats', values={'prey': prey, 'predators': 0.5}, space=LatticeSpace((3, 3)))
births = Interaction(
    'births',
    roles={'target': 'habitats'},
    laws=lambda s: [DynamicLaw(target=s.target.prey.diff(s.t), rate=s.target.prey * (1.0 - s.target.predators))],
)
hunting = Interaction(
    'hunting',
    roles={'target': 'habitats'},
    laws=lambda s: [DynamicLaw(target=s.target.predators.diff(s.t), rate=s.target.predators * (s.target.prey - 1.0))],
)
dispersal = Interaction(
    'dispersal',
    roles={'target': 'habitats'},
    laws=lambda s: [DynamicLaw(target=s.target.prey.diff(s.t), rate=neighbors(s.target.other.prey - s.target.prey))],
)
ecosystem = System('ecosystem', elements=[habitats], interactions=[births, hunting, dispersal])
ecosystem.prepare().simulate(horizon=np.arange(3) * 2.0).get_values('habitats.prey').mean(axis=1).round(2).tolist()
```

The mean prey over the lattice rises to 1.65 and falls to 0.52, a cycle of Lotka and Volterra. The element on the
lattice holds one member per site, and its value `predators` starts at 0.5 on every site.

The same class holds a savings account. Interest of 5 percent a year grows the balance, and withdrawals of 120 a
year draw it down.

```python continuation
account = Element('account', values={'x': 1000.0})
interest = Interaction(
    'interest',
    roles={'target': 'account'},
    laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=0.05 * s.target.x)],
)
withdrawals = Interaction(
    'withdrawals',
    roles={'target': 'account'},
    laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=-120.0)],
)
savings = System('savings', elements=[account], interactions=[interest, withdrawals])
savings.prepare().simulate(horizon=np.arange(3) * 5.0).get_values('account.x').round(2).tolist()
```

The withdrawals exceed the interest, so the balance falls to 602.36 after five years and to 91.79 after ten.

**How the engine runs it.** `prepare` checks every component, binds the interactions to the elements their roles name,
and compiles the laws of every component into one problem. The kinds of the laws choose the form of the problem and its
default solver, and `prepare` sets the attributes it learns, such as `form_` and `solver_`.

```python continuation
ecosystem.form_, type(ecosystem.solver_).__name__
```

The rate laws of the ecosystem make ordinary differential equations, so `ScipyODESolver` integrates it.

**How it combines.** A system nests other systems through `systems`, and an interaction names an element of a nested
system by its path, such as `savings/account`. Here a family fund grows by 10 percent a year of the balance of the
nested account, a matching gift that the account itself does not pay.

```python continuation
fund = Element('fund', values={'x': 0.0})
deposit = Interaction(
    'deposit',
    roles={'target': 'fund', 'source': 'savings/account'},
    laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=0.1 * s.source.x)],
)
family = System('family', elements=[fund], systems=[savings], interactions=[deposit]).prepare()
trajectory = family.simulate(horizon=np.arange(3.0))
trajectory.get_values('savings/account.x').round(2).tolist(), trajectory.get_values('fund.x').round(2).tolist()
```

The account falls to 928.22 and 852.76 under its own laws, and the fund grows to 96.44 and 185.52. A nested system
may also be a `BaseSystem` subclass, which the system replaces by the system it builds.

**Limits and errors.** Every role must name an element of the system, and `prepare` raises a `RoleError`, a kind of
`ValidationError`, for a path that names none.

```python continuation
from skcomplex.errors import ValidationError

typo = Interaction(
    'interest',
    roles={'target': 'acount'},
    laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=0.05 * s.target.x)],
)
try:
    System(elements=[account], interactions=[typo]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the interaction `interest` binds the role `target` to `acount`, which is not an element or
group path of the system. The fix is the label of the element, `account`.

**A field realization.** The systems of the [gallery](https://georgedouzas.github.io/scikit-complexity) are scripts.
Each script defines a `BaseSystem` subclass whose `_build_system` returns the `System` of its components, as the next
section shows, and then runs it. The [Lotka-Volterra
script](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py)
holds the prey and predators above without the lattice.

See its [API entry][skcomplex.systems.System].

## BaseSystem

A `BaseSystem` is the base of a system class with model parameters. The subclass takes the parameters as arguments of
its `__init__` and stores each under the same name, as a scikit-learn estimator does, and its `_build_system` returns
the `System` of its components, which `prepare` keeps as `system_`. Here an outbreak grows logistically in a town, at
the rate `beta` among `population` people.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        infected = Element('infected', values={'x': 10.0})
        growth = lambda s: self.beta * s.target.x * (1 - s.target.x / self.population)
        spread = Interaction(
            'spread',
            roles={'target': 'infected'},
            laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=growth(s))],
        )
        return System(self.label, elements=[infected], interactions=[spread])


outbreak = OutbreakSystem()
trajectory = outbreak.prepare().simulate(horizon=np.arange(4) * 10.0)
outbreak.get_params(), trajectory.get_values('infected.x').round(1).tolist()
```

`simulate` takes the frames 0, 10, 20, and 30 from the horizon of the call. The infected number 168.7 after ten days,
803.0 after twenty, and 987.9 after thirty.

In physics a cup of coffee cools toward the temperature of the room by the law of Newton. The same pattern gives it a
cooling constant and a room temperature as parameters, and `set_params` changes one of them.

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
        cup = Element('coffee', values={'T': 90.0})
        newton = lambda s: -self.k * (s.target.T - self.room)
        cooling = Interaction(
            'cooling',
            roles={'target': 'coffee'},
            laws=lambda s: [DynamicLaw(target=s.target.T.diff(s.t), rate=newton(s))],
        )
        return System(self.label, elements=[cup], interactions=[cooling])


cup = CoolingSystem()
minutes = np.arange(3) * 10.0
before = cup.prepare().simulate(horizon=minutes).get_values('coffee.T').round(1).tolist()
after = cup.set_params(k=0.05).prepare().simulate(horizon=minutes).get_values('coffee.T').round(1).tolist()
before, after
```

With `k = 0.1` the coffee falls from 90 to 45.8 and 29.5 degrees, and with `k = 0.05` it cools more slowly, to 62.5 and
45.8 degrees.

**How the engine runs it.** `prepare` calls `_build_system`, which builds the components from the current parameters,
applies the observables, the solver, and the backend of the system to them, and prepares them as `system_`. A parameter
set after `prepare` asks for `prepare` again before the next run, and `clone` copies the parameters, as for any
scikit-learn estimator.

```python continuation
from sklearn.base import clone

copy = clone(cup)
copy.get_params(), type(copy.prepare().system_).__name__
```

The clone has the cooling constant 0.05 that `set_params` gave the cup, and its components form a `System`.

**How it combines.** A system class nests inside a `System` through `systems`, and its states are named by its path,
such as `outbreak/infected.x`. The parameters are what calibration fits and what experiments sweep.

```python continuation
town = System('town', systems=[OutbreakSystem()]).prepare()
town.simulate(horizon=np.arange(2) * 10.0).get_values('outbreak/infected.x').round(1).tolist()
```

The nested outbreak reaches 168.7 infected after ten days, as it does alone.

**Limits and errors.** A system simulates only once it is prepared, and again after a parameter changes, so a run
raises a `NotPreparedError` that names the parameter.

```python continuation
from skcomplex.errors import NotPreparedError

try:
    outbreak.set_params(beta=0.5).simulate(horizon=30)
except NotPreparedError as error:
    message = str(error)
message
```

The message says that the parameter `beta` of the system changed since it was prepared and asks to call `prepare()`
again.

**A field realization.** The subclasses above are field realizations, an outbreak of epidemiology and the cooling of
physics. Each script of the gallery writes its system the same way, with a docstring that states its parameters and its
references. To use one, copy its class into your own code, as [Share a system](../share.md) shows for a class of your
own.

See its [fact sheet](../../../components/systems.md#basesystem)
and its [API entry][skcomplex.systems.BaseSystem].

## Run settings

A system keeps each value of a run in one place. The constructor holds the settings, the parameters of the model,
`random_state`, `observables`, `invariants`, `bindings`, `learning`, `solver`, and `backend`. `prepare(data)` takes the
history, and `simulate(horizon, data)` takes the query, the frame times and the drivers over them. No system keeps a
horizon of its own, as no estimator keeps the rows that `predict` takes. An outbreak runs for a month, in frames ten
days apart.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        infected = Element('infected', values={'x': 10.0})
        growth = lambda s: self.beta * s.target.x * (1 - s.target.x / 1000)
        spread = Interaction(
            'spread',
            roles={'target': 'infected'},
            laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=growth(s))],
        )
        return System(self.label, elements=[infected], interactions=[spread])


outbreak = OutbreakSystem().prepare()
outbreak.simulate(horizon=np.arange(4) * 10.0).times.tolist()
```

The run takes its frames from the horizon of the call, at 0, 10, 20, and 30.

A pendulum in mechanics tunes its solver, a fixed step of Runge and Kutta of order four. It is the default of
the parameter `solver`, which `prepare` hands to the system of the components.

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
        bob = Element('bob', values={'theta': 0.1})
        gravity = Interaction(
            'gravity',
            roles={'target': 'bob'},
            laws=lambda s: [DynamicLaw(target=s.target.theta.diff(s.t, 2), rate=-9.81 / self.length * s.target.theta)],
        )
        return System(self.label, elements=[bob], interactions=[gravity])


pendulum = PendulumSystem().prepare()
type(pendulum.solver_).__name__, pendulum.simulate(horizon=np.arange(3) * 3.0).get_values('bob.theta').round(3).tolist()
```

The period of a pendulum of one metre is about two seconds, so the angle is -0.1 radians after three seconds, on the
far side, and 0.1 again after six.

**How the engine runs it.** The horizon of `simulate` is a number or an array. A number is an end time, with frames at
the default spacing of the form, and an array gives the frame times.

```python continuation
spaced, given = outbreak.simulate(horizon=10), outbreak.simulate(horizon=[5.0, 10.0])
len(spaced.times), given.times.tolist()
```

The end time of 10 days gives frames 0.01 apart, the default spacing of ordinary differential equations over that
time, 1001 of them. The array gives the frames 5 and 10 after the start at 0.

`prepare` takes the data of the history. A state given with no time starts the run, and the parameter `bindings` names
the system variable of a data variable whose name differs, with its role.

```python continuation
reported = OutbreakSystem(bindings={'cases': ('infected.x', 'start')}).prepare({'cases': 100.0})
reported.bindings_, reported.simulate(horizon=np.arange(4) * 10.0).get_values('infected.x').round(1).tolist()
```

The outbreak starts from 100 reported cases. The [simulate tutorial](../simulate.md#data-and-its-roles) shows data that
drive a run, observations that a run is nudged toward, and training data.

**How it combines.** The settings are the parameters `random_state`, `observables`, `invariants`, `bindings`,
`learning`, `learning_params`, `solver`, and `backend` of a `BaseSystem`, so `set_params`, `clone`, and the experiments
see them. The horizon and the data are arguments of `prepare` and `simulate`, which the experiments pass on.

**Limits and errors.** A system that is not static runs only to the horizon of the call, so a call without one raises
a `ValidationError`. A static system, one that only solves objectives or constraints, runs without a horizon, to its
one frame at the start time.

```python continuation
from skcomplex.errors import ValidationError

try:
    outbreak.simulate()
except ValidationError as error:
    message = str(error)
message
```

The message says that the system `'outbreak'` runs to the horizon of the call and asks to pass one to `simulate`, an
end time such as `simulate(horizon=10)` or the frame times such as `simulate(horizon=np.linspace(0.0, 10.0, 101))`.
The end time and the spacing are no settings of the constructor, so `OutbreakSystem(until=30)` raises a `TypeError`.

**A field realization.** A field states the horizon of its model in the call, not in the class, such as a season of
an epidemic that lasts sixty days, in frames of twenty days.

```python continuation
season = np.arange(4) * 20.0
OutbreakSystem().prepare().simulate(horizon=season).times.tolist()
```

The season has frames at 0, 20, 40, and 60 days.

The run settings are parameters of [`BaseSystem`](#basesystem) and arguments of its methods, not a class of their own.
