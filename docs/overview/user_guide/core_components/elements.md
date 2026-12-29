# Elements

An element is one of the entities a system is made of, such as a ball, a molecule, a person, or a firm. It holds values,
the properties that describe it, as the [overview](../../../index.md#overview) shows. The [elements
page](../../../components/elements.md) compares every element class and holds its fact sheet.

## Element

An `Element` holds values. A class of your own is a plain Python class whose arguments are its values, stored
unmodified, and `Element('label', states={...}, constants={...})` holds values without a class. An amount of rabbits grows through an
interaction at the rate $r x$.

```python
import numpy as np

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import CellSpace
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.systems import System
from skcomplex.types import Role


class Amount(Element):
    def __init__(self, label, *, x=1.0):
        super().__init__(label)
        self.x = x


class Growth(Interaction):
    def __init__(self, label, *, target: Role, r=0.5):
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('r') * x)]


rabbits = System(
    components=[Amount('rabbits', x=40.0), Growth('growth', target='rabbits')])
rabbits.prepare().simulate(horizon=np.arange(2.0)).get_values('rabbits.x').round(1).tolist()
```

The rabbits grow from 40 to 65.9 in one unit of time, which is $40 e^{0.5}$. The same classes are a bank deposit that
earns interest at 5 percent.

```python continuation
deposit = System(
    components=[Amount('deposit', x=250.0), Growth('interest', target='deposit', r=0.05)],
)
deposit.prepare().simulate(horizon=np.arange(2.0)).get_values('deposit.x').round(2).tolist()
```

An element holds no laws. `prepare` collects the laws of the interactions and reads which values they change. Those
values are the states, and the others are the constants. The kind of a value comes from its Python type hint or its
value, so `1.0` is real, `1` an integer, and `'S'` a category.

```python continuation
deposit.states_, deposit.constants_
```

The balance `deposit.x` is the state, and the rate `interest.r` is a constant.

The laws of several interactions on one value add up. `n_members` among the constants makes `N` members of one element, and `space=` puts
one member on every site of a space, so one class covers one member, a group, and a field. The members of a group whose
values an interaction changes by a law with an update, one member at a time, are [agents](../glossary.md#agent).

### Errors

The allowed values of a value are written in `Annotated`, such as a size that is never negative, and `prepare` raises a
`ValidationError` that names a value outside them.

```python continuation
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.all__sagemath_symbolics import RealSet

from skcomplex.errors import ValidationError


class Herd(Element):
    def __init__(self, label, *, x: Annotated[float, RealSet.closed_open(0, oo)] = 1.0):
        super().__init__(label)
        self.x = x


try:
    System(components=[Herd('herd', x=-5.0), Growth('growth', target='herd')]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "herd.x = -5.0 is not in its domain [0, +oo)." The fix is a starting size of zero or more.

### In other fields

The gallery writes its elements as classes that name the values of one field, such as a capacitor whose value is a
voltage and whose capacitance belongs to it alone.

```python continuation
class Capacitor(Element):
    def __init__(self, label, *, v=0.0, C=1e-3):
        super().__init__(label)
        self.v = v
        self.C = C


Capacitor('c1', v=5.0).get_params()
```

### Members on the links of a network

`space=` puts one member of an element on every node of a network, and `space=network.get_cells('edges')` puts one on
every link instead, such as the width of every road between three cities. An interaction on the same view reads the
member of each link with `at='edge'`, beside the two ends with `at='source'` and `at='target'`.

```python
import numpy as np
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


class Exchange(Interaction):
    def __init__(self, label, *, space=None):
        super().__init__(label, space=space)

    def _prepare(self, s):
        super()._prepare(s)
        source, target = s.get_value('cities.x', at='source'), s.get_value('cities.x', at='target')
        flow = s.get_value('links.w', at='edge') * (source - target)
        self.laws_ = [
            DynamicLaw(target=target.diff(s.get_value('time')), rate=flow),
            DynamicLaw(target=source.diff(s.get_value('time')), rate=-flow),
        ]


roads = NetworkSpace(nx.path_graph(3))
cities = Element('cities', states={'x': [90.0, 0.0, 0.0]}, space=roads)
links = Element('links', constants={'w': [2.0, 0.5]}, space=roads.get_cells('edges'))
system = System(components=[cities, links, Exchange('exchange', space=roads.get_cells('edges'))]).prepare()
system.simulate(horizon=np.arange(3) * 0.5).get_values('cities.x')[-1].round(1).tolist()
```

After one unit of time the three cities hold 41.3, 36.4, and 12.3, since the wide first road carries four times the flow
of the second. `space=network.get_cells('hyperedges')` puts one member on every hyperedge of a network, which an
interaction on that view reads with `at='hyperedge'`, beside the members at `'member'` and `'others'` of the hyperedge.

### Groups that grow

A group has no capacity to give. When laws add members, the engine doubles the rows of the group as a Python list grows
and goes on from the step where the group filled, so a network may start with one node and the trajectory holds one
unbroken run. A network grows to 500 nodes by preferential attachment, each new node linking to a node drawn by its
degree plus one.

```python continuation
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import CellSpace


def attach(s):
    jump = {
        'probability': 1.0,
        'change': {edge(s.get_value('nodes', at='created'), s.get_value('nodes', at='j')): 1},
        'weight': s.get_value('nodes.degree', at='j') + 1,
    }
    return [DynamicLaw(jumps={'attach': jump})]


nodes = Element('nodes', states={'k': 0.0}, space=NetworkSpace(nx.empty_graph(1)))
growth = Interaction('attach', space=CellSpace(kind='pairs'), laws=attach)
web = System(components=[nodes, growth], random_state=0).prepare()
grown = web.simulate(horizon=499).get_network(-1).get_graph()
grown.number_of_nodes(), max(degree for _, degree in grown.degree())
```

The network holds 500 nodes, and its largest hub has 24 links, far more than a network whose new nodes link uniformly
would give.

See its [fact sheet](../../../components/elements.md#element) and its [API
entry][skcomplex.systems.Element].

## Quantity

A `Quantity` says what a value holds, such as money, water, or energy. It is written in `Annotated` beside the allowed
values of the value. The total of a quantity changes only through flows in and out of the system, so the conservation
monitor checks the total at every frame, and a plain rate law that changes the value is rejected. A flow is a labelled
`DynamicLaw` with a `rate` whose target maps each value to the sign of its change, and a flow out of the system names
only the value it leaves. A tank drains into the ground, and the monitor follows the water that is left.

```python
import numpy as np

from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.all__sagemath_symbolics import RealSet

from skcomplex.systems import Element
from skcomplex.types import Quantity
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.systems import System
from skcomplex.types import Role


class Tank(Element):
    def __init__(self, label, level: Annotated[float, RealSet.closed_open(0, oo), Quantity('water')] = 10.0):
        super().__init__(label)
        self.level = level


class Drain(Interaction):
    def __init__(self, label, *, target: Role = 'tank', k: float = 0.5):
        super().__init__(label)
        self.target = target
        self.k = k

    def _prepare(self, s):
        super()._prepare(s)
        level = s.get_value(f'{self.target}.level')
        self.laws_ = [DynamicLaw(target={level: -1}, rate=s.get_value('k') * level, label='drained')]


monitor = ConservationObserver()
tank = System(components=[Tank('tank'), Drain('drain')]).prepare()
tank.simulate(observers=[monitor], horizon=np.arange(3.0))
round(monitor.totals_['water'], 3)
```

About 3.679 of the 10 units of water are left after two units of time. A value given through `states=` or `constants=` has no quantity,
since it has no annotation.

See its [API entry][skcomplex.types.Quantity].

## Period

A `Period` says that a value wraps around, such as an angle or a phase. It is written in `Annotated`, as
`theta: Annotated[float, Period(2 * pi)]`, and the value is brought back within one period around zero after every step.
The analyses read a periodic value as a phase, or as a heading when its element moves in a space, so no further argument
is needed. A clock turns at one radian per unit of time, and its hand stays on the circle.

```python
import numpy as np
import math
from typing import Annotated

from skcomplex.systems import Element
from skcomplex.types import Period
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Clock(Element):
    def __init__(self, label, theta: Annotated[float, Period(2 * math.pi)] = 0.0, omega: float = 1.0):
        super().__init__(label)
        self.theta = theta
        self.omega = omega


class Turn(Interaction):
    def __init__(self, label, *, target: Role = 'clock'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.theta').diff(s.get_value('time')),
                rate=s.get_value(f'{self.target}.omega'),
            )
        ]


clock = System(components=[Clock('clock'), Turn('turn')]).prepare()
clock.simulate(horizon=np.arange(6.0)).get_values('clock.theta').round(3).tolist()
```

The angle grows to 3.0, then goes on at -2.283 instead of 4.0, the same point of the circle. Two values of an angle that
differ by a whole turn are one value, so the alignment of a group of such clocks reads them as phases.

```python continuation
from skcomplex.analysis import alignment

clocks = System(components=[Clock('clock'), Turn('turn')]).prepare()
alignment(clocks.simulate(horizon=np.arange(6.0)), kind='mean-phase').phase.round(3).tolist()
```

The mean phase follows the hand around the circle. A period must be a positive number, so `Period(0)` is rejected when
the system is prepared.

See its [API entry][skcomplex.types.Period].

## Member

A `Member` says that a value names a member of another group, such as the firm a worker works for or the bank of a
customer. It is written in `Annotated`, as `employer: Annotated[int, Member('firms')] = -1`. The value is the index of
the member in its group when the system starts, and -1 names none. During the run the value holds the id of that member,
and an update function reads the member with `agent.get_referenced('employer')`. When a member of the group is removed,
every value that names it becomes -1. Four workers name their firms, and the first firm closes in the first step.

```python
from typing import Annotated

from skcomplex.systems import Element
from skcomplex.types import Member
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Worker(Element):
    def __init__(self, label, employer: Annotated[object, Member('firms')] = -1, n_members=None):
        super().__init__(label)
        self.n_members = n_members
        self.employer = employer


class Closing(Interaction):
    def __init__(self, label, *, target: Role = 'workers', firms: Role = 'firms'):
        super().__init__(label)
        self.target = target
        self.firms = firms

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s, update=self.close)]

    def close(self, system):
        if system.count('firms') == 2:
            system.get_agents('firms')[0].remove()


workers = Worker('workers', employer=[0, 1, 0, -1], n_members=4)
firms = Element('firms', states={'wage': [1.0, 1.2], 'n_members': 2})
trajectory = System(components=[workers, firms, Closing('closing')]).prepare().simulate(horizon=1)
[trajectory.get_agents('workers', step).values['employer'].tolist() for step in (0, 1)]
```

The firms have the ids 5 and 6, so the workers start with the employers 5, 6, 5, and -1. After the first firm closes,
its two workers have the employer -1, and the worker of the second firm keeps it.

See its [API entry][skcomplex.types.Member].

## Tensor

A `Tensor` says that a value holds the entries of a square matrix of one symmetry, such as the order tensor of a liquid
crystal. It is written in `Annotated`, as `Q: Annotated[object, Tensor('traceless')] = 0.0`. The value holds only the
independent entries, $Q_{xx}$ and $Q_{xy}$ for a traceless matrix in two dimensions, and the matrix has one row per
dimension of the space of the element. Laws read the value as a Sage matrix. The order of every site of a small lattice
relaxes until $\operatorname{tr}(Q^2)$ is one half.

```python
from typing import Annotated

import numpy as np

from skcomplex.systems import Element
from skcomplex.types import Tensor
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Crystal(Element):
    def __init__(self, label, Q: Annotated[object, Tensor('traceless')] = 0.0, space=None):
        super().__init__(label, space=space)
        self.Q = Q


class Ordering(Interaction):
    def __init__(self, label, *, target: Role = 'crystal'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        Q = s.get_value(f'{self.target}.Q')
        self.laws_ = [DynamicLaw(target=Q, rate=-((Q * Q).trace() - 0.5) * Q)]


crystal = Crystal('crystal', Q=np.tile([0.2, 0.1], (4, 1)), space=LatticeSpace((2, 2)))
ordered = System(components=[crystal, Ordering('ordering')]).prepare()
trajectory = ordered.simulate(horizon=np.arange(3) * 10.0)
trajectory.get_values('crystal.Q')[-1].round(3).tolist()
```

Every site keeps its axis, the ratio of its two entries, and reaches the order where $2 (Q_{xx}^2 + Q_{xy}^2)$ is one
half. A symmetry other than `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'` is rejected when the system is
prepared.

See its [API entry][skcomplex.types.Tensor].

## BaseElement

`BaseElement` is the abstract base of every element. A new kind of element that stores its members in a way of its own
derives from it. Every other element derives from `Element`.

```python
from skcomplex.components.elements import BaseElement
from skcomplex.systems import Element

issubclass(Element, BaseElement)
```

See its [fact sheet](../../../components/elements.md#baseelement) and its [API
entry][skcomplex.components.elements.BaseElement].
