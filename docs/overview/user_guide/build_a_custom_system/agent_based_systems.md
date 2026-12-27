# Agent-based systems

The behaviour of individual agents can be written as plain Python. An agent is one member of a group element, such as
one walker of a crowd or one cell of a tissue. Its behaviour is an update function, a Python function that reads and
changes one agent at every step, and an interaction gives the function to the members of the group it binds. Update
functions move agents, let them give birth and die, and let them read each other on a grid, a network, or a continuous
space.

## Agents with update functions

A thousand walkers take random steps along a line. The walkers are one
[`Element`](../core_components/elements.md#element) with `n_members=1000`, each with its own position `x`. The
interaction `Walk` binds the walkers through its role `target`, and its `_prepare` sets the law
`DynamicLaw(target=s.target, update=self.move)`. An update whose target is a group and whose value is a function is an
update function, and every walker runs `move(agent, system)` once per step.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Walk(Interaction):
    def __init__(self, label, *, target: Role = 'walkers', step=1.0):
        super().__init__(label)
        self.target = target
        self.step = step

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.move)]

    def move(self, agent, system):
        agent.x += self.step * system.random_state.normal()


walkers = Element('walkers', values={'x': 0.0}, n_members=1000)
system = System(elements=[walkers], interactions=[Walk('walk')], random_state=0).prepare()
x = system.simulate(horizon=100).get_agents('walkers', 100).values['x']
system.states_, system.form_, round(float(x.var()))
```

The states are `('walkers.x',)`, the form is an agent-based system, and the variance of the positions after 100 steps
is 98, close to the number of steps, as a random walk spreads.

The update function reads and sets the values of its agent as attributes, such as `agent.x`. It may change any value,
so every value of a group with update functions is a state, recorded in the trajectory. A value the element does not
have raises Python's own `AttributeError`. The function reads the constants of its interaction as attributes, such as
`self.step`, and `system.random_state` is the random generator of the run, seeded by `random_state`. An element
without `n_members` whose interaction gives it an update function is a group of one agent.

`prepare` picks `MesaSolver` for a system with update functions. Mesa is the Python library of agent-based modelling
that runs the steps, one per unit of time. `trajectory.get_agents(group, frame)` returns the ids and values of the
agents of a group at a frame, and the trajectory records the number of members of every group as `<group>.count`.

## Births and deaths

An update function adds a member with `agent.create(**values)` and removes its own agent with `agent.remove()`. In a
Galton-Watson branching process every individual has a random number of offspring with mean $m$ and then dies, so
generation $n$ has $n_0 m^n$ individuals on average. Here 20 individuals start, with $m = 1.5$.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Branching(Interaction):
    def __init__(self, label, *, target: Role = 'population', m=1.0):
        super().__init__(label)
        self.target = target
        self.m = m

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.reproduce)]

    def reproduce(self, agent, system):
        for _ in range(system.random_state.poisson(self.m)):
            agent.create(generation=agent.generation + 1)
        agent.remove()


population = Element('population', values={'generation': 0}, n_members=20)
system = System(elements=[population], interactions=[Branching('branching', m=1.5)], random_state=0).prepare()
system.simulate(horizon=4).get_values('population.count').tolist()
```

The generations have 20, 25, 36, 47, and 64 individuals, against the mean sizes 20, 30, 45, 68, and 101. One run of a
branching process strays far from its mean. The offspring created in a step act from the next step on, so each step is
one generation.

Other births and deaths take a few lines of the same kind. An agent dies with the probability `p` when
`system.random_state.random() < p` leads to `agent.remove()`. A cell that divides and shares its mass halves
`agent.mass` and calls `agent.create(mass=agent.mass)`. An offspring inherits a trait as
`agent.create(trait=agent.trait)`, and a mutation adds a draw to it. `system.create(group)` adds a member without a
parent to a group bound to a role of the interaction, such as an arrival.

## Agents in a space

Agents live on a [`LatticeSpace`](../core_components/spaces.md#latticespace), a
[`NetworkSpace`](../core_components/spaces.md#networkspace), or a
[`ContinuousSpace`](../core_components/spaces.md#continuousspace) given to the system. Here 50 foragers wander a
torus of 30 by 30 cells, gain a Poisson number of units of food with mean 0.8 per step, lose 1, split when they hold
more than 10, and starve when they hold none.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Forage(Interaction):
    def __init__(self, label, *, target: Role = 'foragers', hunger=1.0):
        super().__init__(label)
        self.target = target
        self.hunger = hunger

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.forage)]

    def forage(self, agent, system):
        cells = agent.get_neighbor_cells()
        agent.move_to(cells[int(system.random_state.integers(len(cells)))])
        agent.food += system.random_state.poisson(0.8) - self.hunger
        if agent.food <= 0:
            agent.remove()
        elif agent.food > 10:
            agent.food /= 2
            agent.create(food=agent.food)


system = System(
    elements=[Element('foragers', values={'food': 5.0}, n_members=50)],
    interactions=[Forage('forage')],
    space=LatticeSpace((30, 30), boundary='periodic'),
    random_state=0,
)
int(system.prepare().simulate(horizon=20).get_values('foragers.count')[-1])
```

Of the 50 foragers, 17 are alive after 20 steps, since most of them lose more food than they find.

An agent acts on its place through its own methods.

| Method or attribute | What it gives |
| --- | --- |
| `agent.get_neighbor_cells()`, `agent.get_neighbors()`, `agent.get_agents_here()` | The cells and agents around it |
| `agent.move_to(location)` | Moves it and sets its values to the new place |
| `agent.get_displacement_to(other)` | The vector to another agent or a location, the shortest one on a torus |
| `agent.get_distance_to(other)` | The length of that vector, or the number of hops on a network |
| `agent.location`, `agent.id` | Its cell, node, or position, and its unique id |

## Positions of agents

The values of an agent named after the axes of its space are its location. On a
[`ContinuousSpace`](../core_components/spaces.md#continuousspace) of two dimensions they are `x` and `y`, and on a
[`LatticeSpace`](../core_components/spaces.md#latticespace) they are the coordinates of a cell, `x` along the first
axis and `y` along the second. On a [`NetworkSpace`](../core_components/spaces.md#networkspace) the one axis is
`node`, so `values={'node': ['Paris', 'Rome']}` puts two agents at those nodes. The agent starts where its values say,
and an update function that changes them moves it. Here two
walkers start at given points of a box of 50 by 50 and drift one unit to the right per step.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Drift(Interaction):
    def __init__(self, label, *, target: Role = 'walkers', step=1.0):
        super().__init__(label)
        self.target = target
        self.step = step

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.move)]

    def move(self, agent, system):
        agent.x += self.step


plane = ContinuousSpace(extent=[50.0, 50.0])
walkers = Element('walkers', values={'x': [22.7, 5.0], 'y': [1.5, 30.0]}, n_members=2, space=plane)
trajectory = System(elements=[walkers], interactions=[Drift('drift')], random_state=0).prepare().simulate(horizon=3)
[trajectory.get_agents('walkers', step).locations.round(1).tolist() for step in (0, 3)]
```

The walkers start at `(22.7, 1.5)` and `(5.0, 30.0)` and end three units to the right, at `(25.7, 1.5)` and
`(8.0, 30.0)`.

On a periodic space an agent that leaves one side enters the other, and its values wrap with it, so a car at cell 9
of a ring of 10 cells that moves one cell is at cell 0 with `x = 0`. An agent whose group has no values named after
the axes starts at a random place, and on a network with no more agents than nodes, at a node of its own.

## Updates of the whole system

An update function may also act on the whole system once per step, such as a matching of riders and drivers or a
frost that strikes a whole field. Its law is `DynamicLaw(target=s, update=act)`, whose target is the namespace of the
interaction itself, and the function takes the system alone, `act(system)`. It runs once per step after the update
functions of the agents. Here three plants of a field grow faster by one unit per step up to three, and with
probability 0.3 a step brings a frost that stops the growth of every plant.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Growth(Interaction):
    def __init__(self, label, *, target: Role = 'plants'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.grow)]

    def grow(self, plant, system):
        plant.height += plant.rate
        plant.rate = min(plant.rate + 1, 3)


class Frost(Interaction):
    def __init__(self, label, *, plants: Role = 'plants', p=0.3):
        super().__init__(label)
        self.plants = plants
        self.p = p

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s, update=self.freeze)]

    def freeze(self, system):
        if system.random_state.random() < self.p:
            for plant in system.get_agents('plants'):
                plant.rate = 0


plants = Element('plants', values={'height': [0, 10, 20], 'rate': 0}, n_members=3)
field = System(elements=[plants], interactions=[Growth('growth'), Frost('frost')], random_state=0).prepare()
trajectory = field.simulate(horizon=6)
[trajectory.get_agents('plants', step).values['height'].tolist() for step in range(7)]
```

Frost strikes in the first, fourth, and fifth steps, so the plants, which start at the heights 0, 10, and 20, end only
three units taller, at 3, 13, and 23. Every plant grows alike, since the frost is one event of the whole field and not
a draw of each plant.

## Activation and phases

How agents take turns is an argument of the solver, given to the system as `solver=MesaSolver(activation=...)`.

| Activation | Order of the agents in a step |
| --- | --- |
| `'random-sequential'` | Every agent once, in a new random order, the default |
| `'sequential'` | Every agent once, in the order of creation |
| `'synchronous'` | Every agent reads the values of the start of the step, and its changes apply at the end |
| `'by-type'` | Group after group, each in random order |

A step can run in named phases. The solver takes them in `phases`, a dict from each phase's name to its settings, and a
law joins a phase when the phase lists its `label` under `laws`, such as
`DynamicLaw(target=s.target, update=self.quote, label='quote')` with `phases={'quote': {'laws': ['quote']}}`. Here
20 traders quote bids in the phase `quote`, and then a clerk, a group of one agent, reads the best bid in the phase
`settle` and sets a fee of one percent of it. The clerk reads the traders through the role `traders` of its
interaction, with `system.get_agents('traders')`.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import MesaSolver
from skcomplex.systems import System
from skcomplex.types import Role


class Quote(Interaction):
    def __init__(self, label, *, target: Role = 'traders'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.quote, label='quote')]

    def quote(self, trader, system):
        trader.bid = system.random_state.uniform(0, trader.value)


class Settle(Interaction):
    def __init__(self, label, *, target: Role = 'clerk', traders: Role = 'traders'):
        super().__init__(label)
        self.target = target
        self.traders = traders

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.settle, label='settle')]

    def settle(self, clerk, system):
        clerk.best = max(trader.bid for trader in system.get_agents('traders'))
        clerk.fee = 0.01 * clerk.best


traders = Element('traders', values={'value': np.random.default_rng(0).uniform(0.5, 2, 20), 'bid': 0.0}, n_members=20)
clerk = Element('clerk', values={'best': 0.0, 'fee': 0.0})
market = System(
    elements=[traders, clerk],
    interactions=[Quote('quote'), Settle('settle')],
    solver=MesaSolver(phases={'quote': {'laws': ['quote']}, 'settle': {'laws': ['settle']}}),
    random_state=0,
)
trajectory = market.prepare().simulate(horizon=3)
[round(float(trajectory.get_agents('clerk', step).values['best'][0]), 3) for step in (1, 2, 3)]
```

The best bids of the three steps are 1.537, 1.77, and 1.529, and the fee of every step is one percent of its best bid.

A phase `{name: {'activation': activation, 'repeat': repeat}}` runs its agents with its own activation, for `repeat`
rounds, such as the rounds of a trading day. Laws that no phase lists run in the phase `'default'`, which runs first.

`system.get_agents(role)` and `system.count(role)` read the agents of a group bound to a role of the interaction, so an
update function works unchanged inside a nested system. `pairs(left, right, system.random_state)` of
`skcomplex.components.laws.utils` pairs the agents of one or two groups inside an update function, such as buyers and
sellers that a clerk matches.

## Porting Mesa models

A Mesa model is ported piece by piece. The attributes of its agent class become the values of a group element, its
`step` method becomes an update function, and the attributes of its `Model` become constants of the interaction. Here
ten coins flip ten times each with the bias 0.5.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Flip(Interaction):
    def __init__(self, label, *, target: Role = 'coins', bias=0.5):
        super().__init__(label)
        self.target = target
        self.bias = bias

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s.target, update=self.flip)]

    def flip(self, coin, system):
        coin.heads += int(system.random_state.random() < self.bias)


coins = System(
    elements=[Element('coins', values={'heads': 0}, n_members=10)],
    interactions=[Flip('flip')],
    random_state=0,
).prepare()
int(coins.simulate(horizon=10).get_agents('coins', 10).values['heads'].sum())
```

The ten coins show 54 heads in 100 flips. The bias is a constant of the interaction, so its param `flip__bias`
changes it, as `coins.set_params(flip__bias=0.9).prepare()` does.
