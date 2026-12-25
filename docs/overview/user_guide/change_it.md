# Change it

This page changes the parameters, the run settings, the data, and the components of a system, and nests it inside a
larger system. The running example is the predator and prey model of Lotka (1925) and Volterra (1926). Its [gallery
script](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py)
holds it as a class of its own, and this page writes the same model from the components of the library.

## Changing a system

A system changes in three places. The parameters of its components change the model, the settings of the system and the
arguments of `simulate` change how it runs, and its components can be replaced by others.

### Model parameters

This section changes the parameters of a model. An interaction owns the parameters of its laws, each an argument with a
default, and an element holds the start values.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        self.laws_ = [DynamicLaw(target=s.target.x, rate=s.r * s.target.x)]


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
        x, y = s.prey.x, s.predators.x
        self.laws_ = [DynamicLaw(target=x, rate=-s.a * x * y), DynamicLaw(target=y, rate=s.b * x * y - s.d * y)]


system = System(
    elements=[Element('prey', values={'x': 40.0}), Element('predators', values={'x': 9.0})],
    interactions=[Growth('growth', target='prey'), Predation('predation', prey='prey', predators='predators')],
)
{name: value for name, value in system.get_params().items() if name in ('growth__r', 'predation__a', 'predators__x')}
```

`get_params` lists every parameter by the label of its component and its own name, joined by two underscores, as a
scikit-learn `Pipeline` does. The prey grow at the rate `growth__r`, 1.1, and the predators start from 9. `set_params`
changes them, and `clone` first copies the system, so the original keeps its values.

```python continuation
from sklearn.base import clone

faster = clone(system).set_params(growth__r=1.5, predators__x=5.0)
trajectory = faster.prepare().simulate(horizon=np.arange(501) * 0.1)
trajectory.get_values('prey.x').max().round(), system.get_params()['growth__r']
```

With a faster growth and fewer predators at the start, the prey peak at 41, and the first system still grows its prey
at 1.1.

### Components

This section changes a system by more than a number. The parameter `interactions` takes new components, here a
growth of the prey that is logistic with the capacity `K`.

```python continuation
class LogisticGrowth(Growth):
    def __init__(self, label, *, target: Role, r=1.1, K=200.0):
        super().__init__(label, target=target, r=r)
        self.K = K

    def _prepare(self, s):
        super()._prepare(s)
        x = s.target.x
        self.laws_ = [DynamicLaw(target=x, rate=s.r * x * (1 - x / s.K))]


growth, predation = system.interactions
logistic = clone(system).set_params(interactions=[LogisticGrowth('growth', target='prey'), predation])
[type(interaction).__name__ for interaction in logistic.prepare().interactions]
```

The system now holds a `LogisticGrowth` in the place of the `Growth`, and the predation is unchanged. A change of the
kind of a law changes the problem too. The same epidemic runs as differential equations with a
[`RateLaw`](core_components/laws.md#ratelaw) and as random jumps of whole people with a
[`JumpLaw`](core_components/laws.md#jumplaw).

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

compartments = {'S': 990, 'I': 10, 'R': 0}
infection = Interaction(
    'infection',
    roles={'healthy': 'S', 'sick': 'I'},
    laws=lambda s: [
        DynamicLaw(
            jumps={'jump': {'frequency': 0.0003 * s.healthy.x * s.sick.x, 'change': {s.healthy.x: -1, s.sick.x: +1}}}
        )
    ],
)
recovery = Interaction(
    'recovery',
    roles={'sick': 'I', 'immune': 'R'},
    laws=lambda s: [
        DynamicLaw(jumps={'jump': {'frequency': 0.1 * s.sick.x, 'change': {s.sick.x: -1, s.immune.x: +1}}})
    ],
)
people = [Element(name, values={'x': count}) for name, count in compartments.items()]
epidemic = System(elements=people, interactions=[infection, recovery], random_state=0)
mean = System(elements=people, interactions=[infection, recovery], solver='scipy_ode')
days = np.arange(161.0)
peaks = [run.prepare().simulate(horizon=days).get_values('I.x').max().round() for run in (epidemic, mean)]
epidemic.prepare().get_tags().system_tags.randomness, peaks
```

The epidemic of jumps is `'stochastic'`, and its run with the seed 0 peaks at 252 infected people. The mean of the
jumps, which an ODE solver runs, peaks at 304.

### Run settings of a system

This section sets the horizon and the start values of one run. A system keeps no horizon: every call to `simulate`
gives one, an end time or the frame times, as `predict` takes the rows. The data of `prepare` override the start
values. The seed, the solver, and the backend are settings of the system itself, as the next section shows. The blocks
use the prey and predators written as one interaction.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def hunting(s):
    x, y = s.prey.x, s.predators.x
    return [DynamicLaw(target=x, rate=1.1 * x - 0.4 * x * y), DynamicLaw(target=y, rate=0.1 * x * y - 0.4 * y)]


predation = Interaction('predation', roles={'prey': 'prey', 'predators': 'predators'}, laws=hunting)
system = System(
    label='island',
    elements=[Element('prey', values={'x': 40.0}), Element('predators', values={'x': 9.0})],
    interactions=[predation],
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

The run ends at 20.0 and starts from 20.0 prey. Start data replace only the values they name, and the system keeps
its other start values.

### Simulating the system your own way

This section picks every setting of a run yourself, such as a fixed-step [solver](glossary.md#solver), which
`set_params(solver=...)` gives the system before it is prepared. `RungeKuttaSolver` integrates ordinary differential
equations by the classical Runge-Kutta method with a fixed step.

```python continuation
from skcomplex.engine.solvers import RungeKuttaSolver

fixed = system.set_params(solver=RungeKuttaSolver(dt=0.01))
trajectory = fixed.prepare().simulate(horizon=np.arange(61) * 0.5)
trajectory.get_values('predators.x')[-1].round(3)
```

The predators end at 0.48 at time 30. States and parameters are named by their dotted path, such as `prey.x`. The
section [Run settings](simulate.md#run-settings) of the simulation tutorial lists every run setting.

## Composing systems

This section builds a larger system out of smaller ones, a landscape of a forest and a meadow, and couples their
elements. A system holds nested systems in `systems`, and an [interaction](glossary.md#interaction) reaches an element
of a nested system by a path separated by slashes. The [element](glossary.md#element) and the interaction below are
written from the base classes [`Element`](core_components/elements.md#element) and
[`Interaction`](core_components/interactions.md#interaction), as the page
[Build a custom system](build_a_custom_system/index.md) explains.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
        contacts = s.predator.n * s.prey.n
        self.laws_ = [
            DynamicLaw(target=s.prey.n, rate=-s.a * contacts),
            DynamicLaw(target=s.predator.n, rate=s.b * contacts),
        ]


landscape = System(
    systems=[
        System('forest', elements=[Population('foxes', n=5)]),
        System('meadow', elements=[Population('rabbits', n=50)]),
    ],
    interactions=[Predation('hunt', predator='forest/foxes', prey='meadow/rabbits', a=0.02, b=0.01)],
)
trajectory = landscape.prepare().simulate(horizon=np.arange(101) * 0.1)
trajectory.get_values('meadow/rabbits.n')[-1].round(3), landscape.get_params()['hunt__a']
```

The rabbits fall from 50 to 0.735 in ten time units. The interaction `hunt` sits in the outer system and binds
`forest/foxes` and `meadow/rabbits` to its roles, the names under which it reads and changes them. States are named
by their path, such as `meadow/rabbits.n`, in the trajectory and in initial values. Parameters are named with double
underscores, such as `hunt__a`, in `get_params` and `set_params`, as in a scikit-learn `Pipeline`.

A system nests in the same way when it holds interactions of its own. The label of each nested system starts the paths
of its states, so two islands with the same model stay apart.

```python continuation
def hunting(s):
    x, y = s.prey.x, s.predators.x
    return [DynamicLaw(target=x, rate=1.1 * x - 0.4 * x * y), DynamicLaw(target=y, rate=0.1 * x * y - 0.4 * y)]


def build_island(label, prey):
    predation = Interaction('predation', roles={'prey': 'prey', 'predators': 'predators'}, laws=hunting)
    populations = [Element('prey', values={'x': prey}), Element('predators', values={'x': 9.0})]
    return System(label, elements=populations, interactions=[predation])


islands = System(systems=[build_island('north', 40.0), build_island('south', 10.0)])
trajectory = islands.prepare().simulate(horizon=np.arange(51) * 0.1)
[float(trajectory.get_values(f'{island}/predators.x').max().round(1)) for island in ('north', 'south')]
```

The predators peak at 17.5 on the northern island and at 9.8 on the southern one, which starts with fewer prey. To
write a model as a class whose parameters read like those of the model, subclass `BaseSystem`, as the section
[BaseSystem](core_components/systems.md#basesystem) shows.
