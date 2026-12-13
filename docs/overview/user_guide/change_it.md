# Change it

This page gives a ready-made system your own parameters, run settings, and data, and nests it inside a larger
system. The running example is `LotkaVolterraSystem`, the predator and prey model of Lotka (1925) and Volterra (1926).

## Changing a ready-made system

A ready-made system changes in three places. Its model parameters change the system itself, the arguments of
`simulate` change how it runs, and its components can leave the class and run as a system of your own.

### Model parameters

This section changes the parameters of a model. Every model parameter is an argument of the class with a default, and
`get_params` lists them.

```python
import numpy as np

from skcomplex.systems.biology.ecology import LotkaVolterraSystem

LotkaVolterraSystem().get_params()
```

The parameters are the initial populations `prey=40.0` and `predators=9.0`, the prey growth rate `r=1.1`, the
predation rates `a=0.4` and `b=0.1`, the predator death rate `d=0.4`, the capacity `K=None`, the label, and the
settings `solver` and `backend`. You pass new values by name to the class, as for any scikit-learn estimator.

```python continuation
trajectory = LotkaVolterraSystem(r=1.5, predators=5.0).prepare().simulate(horizon=np.arange(501) * 0.1)
trajectory.get_values('prey.x').max().round()
```

With a faster growth and fewer predators at the start, the prey peak at 41. `set_params` changes the parameters of an
existing system, and `prepare` builds its components from them.

```python continuation
logistic = LotkaVolterraSystem().set_params(K=200.0)
logistic.prepare().system_.interactions
```

The components are a `LogisticGrowthInteraction` with `K=200.0`, a `PredationInteraction`, and a `MortalityInteraction`.
`prepare` keeps them as `system_`, the [`System`](core_components/systems.md#system) of the elements and
interactions of the system.

A parameter can change more than a number. With a finite capacity `K`, `LotkaVolterraSystem` replaces the exponential
growth of the prey by logistic growth, as above. With `mode='jump'`, `SIRSystem` writes the epidemic as random
jumps of whole individuals. Its tags then change from rates to jumps, and `prepare` picks a solver of jump processes
instead of one of differential equations.

```python
import numpy as np

from skcomplex.systems.biology.epidemiology import SIRSystem

epidemic = SIRSystem(mode='jump', random_state=0)
tags = epidemic.prepare().get_tags().system_tags
tags.laws, tags.randomness, epidemic.prepare().simulate(horizon=np.arange(161.0)).get_values('I.x').max()
```

The laws are of the kind `'jump'`, the system is `'stochastic'`, and the run with the seed 0 peaks at 252 infected
people, against 304 for the deterministic model.

### Run settings of a ready-made system

This section sets the horizon and the start values of one run. A system keeps no horizon: every call to `simulate`
gives one, an end time or the frame times, as `predict` takes the rows. The data of `prepare` override the start
values. The seed, the solver, and the backend are settings of the system itself, as the next section shows.

```python
import numpy as np

from skcomplex.systems.biology.ecology import LotkaVolterraSystem

times = LotkaVolterraSystem().prepare().simulate(horizon=50).times
float(times[-1]), float(times[1] - times[0])
```

The end time 50 gives a run that ends at time 50 with a frame every 0.05, the default spacing for at most 1000 steps.
The call below ends it at 20, records a frame every 0.5, and starts from 20 prey.

```python continuation
trajectory = LotkaVolterraSystem().prepare({'prey.x': 20.0}).simulate(horizon=np.arange(41) * 0.5)
trajectory.times[-1], trajectory.get_values('prey.x')[0]
```

The run ends at 20.0 and starts from 20.0 prey. Start data replace only the values they name, and the system keeps
its other start values.

### Simulating the system your own way

This section picks every setting of a run yourself, such as a fixed-step [solver](glossary.md#solver), which
`set_params(solver=...)` gives the system before it is prepared. `RungeKuttaSolver` integrates ordinary differential equations by the classical Runge-Kutta method with a fixed step.

```python
import numpy as np

from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.systems.biology.ecology import LotkaVolterraSystem

system = LotkaVolterraSystem().set_params(solver=RungeKuttaSolver(dt=0.01))
trajectory = system.prepare().simulate(horizon=np.arange(61) * 0.5)
trajectory.get_values('predators.x')[-1].round(3)
```

The predators end at 0.48 at time 30. States and parameters are named by their dotted path, such as `prey.x` and
`predation.a`. The labels of the elements and interactions are those of the components in `system_` after `prepare`. The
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

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.systems import System
from skcomplex.core.types import Role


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
        self.laws_ = [RateLaw(s.prey.n, -s.a * contacts), RateLaw(s.predator.n, s.b * contacts)]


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

A ready-made system nests in the same way, through its components. Give each nested system its own label, since a system
class has the label `system` by default.

```python
import numpy as np

from skcomplex.core.systems import System
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.biology.epidemiology import SIRSystem

islands = System(systems=[LotkaVolterraSystem(label='island'), SIRSystem(label='town')])
trajectory = islands.prepare().simulate(horizon=np.arange(51) * 0.1)
trajectory.get_values('town/I.x')[-1].round(1)
```

The epidemic of the town reaches 26.4 infected people at time 5, while the island runs beside it. To change what a
ready-made system builds, rather than its values, subclass it, as the page [System classes](system_classes.md) shows.
