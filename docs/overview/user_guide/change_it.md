# Change it

You can change the params, the data, and the components of a system, and nest it inside a larger system. The running
example is the predator and prey model of Lotka (1925) and Volterra (1926). Its [gallery
script](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py)
holds it as a class of its own, and the blocks below write the same model from the components of the library.

## Changing a system

You can change a system in three ways: its params, the arguments of `prepare` and `simulate`, and its components.

### Params

`get_params` returns the start values of the states, the constants, and the other arguments of every component. An
interaction owns the constants of its laws, each an argument with a default, and an element holds the start values.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Growth(Interaction):
    def __init__(self, label, *, target: Role, r=1.1):
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x').diff(s.get_value('time')),
                rate=s.get_value('r') * s.get_value(f'{self.target}.x'),
            )
        ]


class Predation(Interaction):
    def __init__(self, label, *, prey: Role, predators: Role, a=0.4, b=0.1, d=0.4):
        super().__init__(label)
        self.prey = prey
        self.predators = predators
        self.a = a
        self.b = b
        self.d = d

    def _prepare(self, s):
        super()._prepare(s)
        x, y = s.get_value(f'{self.prey}.x'), s.get_value(f'{self.predators}.x')
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time')), rate=-s.get_value('a') * x * y),
            DynamicLaw(target=y.diff(s.get_value('time')), rate=s.get_value('b') * x * y - s.get_value('d') * y),
        ]


system = System(
    components=[
        Element('prey', states={'x': 40.0}),
        Element('predators', states={'x': 9.0}),
        Growth('growth', target='prey'),
        Predation('predation', prey='prey', predators='predators'),
    ],
)
{name: value for name, value in system.get_params().items() if name in ('growth__r', 'predation__a', 'predators__x')}
```

`get_params` lists every param by the label of its component and its own name, joined by two underscores, as a
scikit-learn `Pipeline` does. The prey grow at the rate `growth__r`, 1.1, and the predators start from 9. `set_params`
changes them, and `clone` first copies the system, so the original keeps its values.

```python continuation
from sklearn.base import clone

faster = clone(system).set_params(growth__r=1.5, predators__x=5.0)
trajectory = faster.prepare().simulate(horizon=np.arange(501) * 0.1)
trajectory.get_values('prey.x').max().round(), system.get_params()['growth__r']
```

With a faster growth and fewer predators at the start, the prey peak at 41, and the first system still grows its prey at
1.1.

### Components

The param `components` takes new components, such as a growth of the prey that is logistic with the capacity `K`.

```python continuation
class LogisticGrowth(Growth):
    def __init__(self, label, *, target: Role, r=1.1, K=200.0):
        super().__init__(label, target=target, r=r)
        self.K = K

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('r') * x * (1 - x / s.get_value('K')))
        ]


prey, predators, growth, predation = system.components
logistic = clone(system).set_params(components=[prey, predators, LogisticGrowth('growth', target='prey'), predation])
[type(component).__name__ for component in logistic.prepare().components]
```

The system now holds a `LogisticGrowth` in the place of the `Growth`, and the predation is unchanged. Changing the kind
of law changes the problem. Customers reach a help desk twice a minute, and each is served at the rate 0.25 a minute.
The same queue runs as random jumps of whole customers with the `jumps` of a
[`DynamicLaw`](core_components/laws.md#dynamiclaw), and as the rate equation of its mean with an ODE solver.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

arrivals = Interaction(
    'arrivals',
    constants={'rate': 2.0},
    laws=lambda s: [
        DynamicLaw(jumps={'arrival': {'frequency': s.get_value('rate'), 'change': {s.get_value('desk.n'): +1}}})
    ],
)
service = Interaction(
    'service',
    constants={'rate': 0.25},
    laws=lambda s: [
        DynamicLaw(
            jumps={
                'departure': {
                    'frequency': s.get_value('rate') * s.get_value('desk.n'),
                    'change': {s.get_value('desk.n'): -1},
                }
            }
        )
    ],
)
desk = Element('desk', states={'n': 0})
counted = System(components=[desk, arrivals, service], random_state=0)
mean = System(components=[desk, arrivals, service], solver='scipy_ode')
minutes = np.arange(61.0)
runs = [system.prepare().simulate(horizon=minutes).get_values('desk.n')[[10, 30, 60]] for system in (counted, mean)]
counted.prepare().get_tags().system_tags.randomness, runs[0].tolist(), runs[1].round(1).tolist()
```

The queue of jumps is `'stochastic'`, and its run with the seed 0 holds 6, 12, and 6 customers after 10, 30, and 60
minutes. The mean, which an ODE solver runs, holds 7.3, 8.0, and 8.0, as $8 (1 - e^{-t / 4})$ gives. The queue settles
around 8 customers, the arrival rate over the service rate, and a single run wanders around that mean.

### Horizon and start values

A system keeps no horizon. Every call to `simulate` gives one, an end time or the frame times, as `predict` takes the
rows. The data of `prepare` override the start values. The seed, the solver, and the backend are params of the system
itself, as the next section shows. The prey and the predators now share one interaction.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def hunting(s):
    x, y = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=1.1 * x - 0.4 * x * y),
        DynamicLaw(target=y.diff(s.get_value('time')), rate=0.1 * x * y - 0.4 * y),
    ]


predation = Interaction('predation', laws=hunting)
system = System(
    label='island',
    components=[Element('prey', states={'x': 40.0}), Element('predators', states={'x': 9.0}), predation],
)
times = system.prepare().simulate(horizon=50).times
float(times[-1]), float(times[1] - times[0])
```

The end time 50 gives a run that ends at time 50 with a frame every 0.05, the default spacing for at most 1000 steps.
The call below ends it at 20, records a frame every 0.5, and starts from 20 prey.

```python continuation
trajectory = system.prepare({'prey.x': 20.0}).simulate(horizon=np.arange(41) * 0.5)
trajectory.times[-1], trajectory.get_values('prey.x')[0]
```

The run ends at 20.0 and starts from 20.0 prey. Start data replace only the values they name, and the system keeps its
other start values.

### Choosing the solver

The [solver](glossary.md#solver) is a param too, which `set_params(solver=...)` gives the system before it is prepared.
`RungeKuttaSolver` integrates ordinary differential equations by the classical Runge-Kutta method with a fixed step.

```python continuation
from skcomplex.engine.solvers import RungeKuttaSolver

fixed = system.set_params(solver=RungeKuttaSolver(dt=0.01))
trajectory = fixed.prepare().simulate(horizon=np.arange(61) * 0.5)
trajectory.get_values('predators.x')[-1].round(3)
```

The predators end at 0.48 at time 30.

## Composing systems

A larger system can be built out of smaller ones, such as a landscape of a forest and a meadow whose elements an
interaction couples. A system holds nested systems in `components`, and an [interaction](glossary.md#interaction) reaches
an element of a nested system by a path separated by slashes. The [element](glossary.md#element) and the interaction
below are written from the base classes [`Element`](core_components/elements.md#element) and
[`Interaction`](core_components/interactions.md#interaction), as [Build a custom system](build_a_custom_system/index.md)
explains.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Population(Element):
    def __init__(self, label, n=1.0):
        super().__init__(label)
        self.n = n


class Predation(Interaction):
    def __init__(self, label, *, predator: Role, prey: Role, a=0.4, b=0.1):
        super().__init__(label)
        self.predator = predator
        self.prey = prey
        self.a = a
        self.b = b

    def _prepare(self, s):
        super()._prepare(s)
        contacts = s.get_value('predator').n * s.get_value(f'{self.prey}.n')
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.prey}.n').diff(s.get_value('time')), rate=-s.get_value('a') * contacts
            ),
            DynamicLaw(
                target=s.get_value(f'{self.predator}.n').diff(s.get_value('time')), rate=s.get_value('b') * contacts
            ),
        ]


landscape = System(
    components=[
        Predation('hunt', predator='forest/foxes', prey='meadow/rabbits', a=0.02, b=0.01),
        System('forest', components=[Population('foxes', n=5)]),
        System('meadow', components=[Population('rabbits', n=50)]),
    ],
)
trajectory = landscape.prepare().simulate(horizon=np.arange(101) * 0.1)
trajectory.get_values('meadow/rabbits.n')[-1].round(3), landscape.get_params()['hunt__a']
```

The rabbits fall from 50 to 0.735 in ten time units. The interaction `hunt` sits in the outer system and binds
`forest/foxes` and `meadow/rabbits` to its roles, the names under which it reads and changes them. States are named by
their path, such as `meadow/rabbits.n`, in the trajectory and in initial values. Params are named with double
underscores, such as `hunt__a`, in `get_params` and `set_params`, as in a scikit-learn `Pipeline`.

A system nests in the same way when it holds interactions of its own. The label of each nested system starts the paths
of its states, so two islands with the same model stay apart.

```python continuation
def hunting(s):
    x, y = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=1.1 * x - 0.4 * x * y),
        DynamicLaw(target=y.diff(s.get_value('time')), rate=0.1 * x * y - 0.4 * y),
    ]


def build_island(label, prey):
    predation = Interaction('predation', laws=hunting)
    populations = [Element('prey', states={'x': prey}), Element('predators', states={'x': 9.0})]
    return System(label, components=[*populations, predation])


islands = System(components=[build_island('north', 40.0), build_island('south', 10.0)])
trajectory = islands.prepare().simulate(horizon=np.arange(51) * 0.1)
[float(trajectory.get_values(f'{island}/predators.x').max().round(1)) for island in ('north', 'south')]
```

The predators peak at 17.5 on the northern island and at 9.8 on the southern one, which starts with fewer prey. To write
a model as a class whose params read like those of the model, subclass `BaseSystem`, as the section
[BaseSystem](core_components/systems.md#basesystem) shows.
