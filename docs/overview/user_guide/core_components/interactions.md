# Interactions

An interaction changes the states of elements. It binds elements through roles, such as `target` and `source`, reads
their states, and sets in `laws_` the laws, the equations or rules that a solver runs. It holds no state of its own. An element
holds the states, a space says which members neighbour each other, and a system composes elements, interactions, and a
space into one model. [How the components fit](index.md) shows the families together, and the [interactions
page](../../../components/interactions.md) compares every interaction class and holds its fact sheet.

## Interaction

An `Interaction` is the base of an interaction class of your own. The class takes each role and constant as an
argument of its `__init__`, a role typed `Role` and a constant typed by its number, and sets its laws in `_prepare`
when the system binds it. Here susceptible people become infected at a rate proportional to the product of the two
compartments, the mass action of epidemiology.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class ConversionInteraction(Interaction):
    def __init__(self, label, *, target: Role, source: Role, a: float = 0.01):
        super().__init__(label)
        self.target = target
        self.source = source
        self.a = a

    def _prepare(self, context):
        super()._prepare(context)
        target, source = context.target.x, context.source.x
        flow = context.a * target * source
        self.laws_ = [
            DynamicLaw(target=target.diff(context.t), rate=-flow),
            DynamicLaw(target=source.diff(context.t), rate=flow),
        ]


people = [Element('susceptible', values={'x': 99.0}), Element('infected', values={'x': 1.0})]
infection = ConversionInteraction('infection', target='susceptible', source='infected', a=0.01)
epidemic = System(elements=people, interactions=[infection]).prepare()
epidemic.simulate(horizon=np.arange(3) * 5.0).get_values('infected.x').round(1).tolist()
```

The infected grow from 1 to 60.0 after five days and to 99.6 after ten. This is the logistic curve of a simple
epidemic, in which every person ends infected.

The same class describes autocatalysis in chemistry, where a molecule of `B` turns a molecule of `A` into a second
`B`, as in the reaction `A + B -> 2B`.

```python continuation
species = [Element('A', values={'x': 2.0}), Element('B', values={'x': 0.1})]
autocatalysis = ConversionInteraction('autocatalysis', target='A', source='B', a=1.0)
reactor = System(elements=species, interactions=[autocatalysis]).prepare()
reactor.simulate(horizon=np.arange(3) * 2.0).get_values('B.x').round(3).tolist()
```

The concentration of `B` rises from 0.1 to 1.615 and then to 2.091, close to the total of 2.1 that the reaction
conserves.

**How the engine runs it.** `prepare` reads the type hints to find the roles and constants. When the system prepares,
it binds a copy of the interaction and calls `_prepare` with a namespace whose attribute `target` holds the states of
the element that role binds as functions of the time `t`, and whose attribute `a` is the symbol of the constant, so
the constant stays symbolic. Rate laws on one state add up, and the system of ordinary differential equations goes to
`ScipyODESolver`.

```python continuation
epidemic.equations_['infected.x'], sorted(infection.get_requirements().roles)
```

The equation of the infected is `infection.a*infected.x*susceptible.x`, and the interaction binds the roles `source`
and `target`.

**How it combines.** A role binds an element, or an element of many members. When it binds many members, the laws run
once for every member, as arrays. An interaction of this kind sits beside the others of a system, and its laws add to
the rates they give to the same state.

**Limits and errors.** The laws run once per bound element or member, so an interaction that runs along the edges of
a network or between close members takes `along=` or `within=`. Every role must name an element of the system, and
`prepare` raises a `RoleError` otherwise.

```python continuation
from skcomplex.errors import RoleError

wrong = ConversionInteraction('infection', target='susceptible', source='sick')
try:
    System(elements=people, interactions=[wrong]).prepare()
except RoleError as error:
    message = str(error)
message
```

The message says that the role `source` is bound to `'sick'`, which is not the path of an element or a group. The fix
is the path `'infected'`.

**A field realization.** A field names the roles in its own words, such as foxes that eat rabbits and turn a part of
them into new foxes.

```python continuation
class PredationInteraction(Interaction):
    def __init__(self, label, *, prey: Role, predator: Role, a: float = 0.02, b: float = 0.01):
        super().__init__(label)
        self.prey = prey
        self.predator = predator
        self.a = a
        self.b = b

    def _prepare(self, context):
        super()._prepare(context)
        prey, predator = context.prey.x, context.predator.x
        meetings = prey * predator
        self.laws_ = [
            DynamicLaw(target=prey.diff(context.t), rate=-context.a * meetings),
            DynamicLaw(target=predator.diff(context.t), rate=context.b * meetings),
        ]


PredationInteraction('hunting', prey='rabbits', predator='foxes').get_params()
```

Its params are the two roles, the label, and the rates `a` and `b`.

**A rule without a class.** A rule used once needs no class. `roles` binds each role to an element, `constants` holds
its model constants, and `laws` is a function of the namespace that returns the laws. Here a ball falls under the
gravity `g`.

```python continuation
gravity = Interaction(
    'gravity',
    roles={'target': 'ball'},
    constants={'g': 9.81},
    laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t, 2), rate=-s.g)],
)
fall = System(elements=[Element('ball', values={'x': 10.0})], interactions=[gravity]).prepare()
round(float(fall.simulate(horizon=np.arange(2.0)).get_values('ball.x')[-1]), 3)
```

The ball falls from 10 to 5.095 in one second, as `x = 10 - g t^2 / 2` says. The namespace `s` holds every state as
a function of the time `s.t`, so `s.target.x.diff(s.t, 2)` is the acceleration of the ball, and every entry of
`constants` as a constant, so `s.g` is the gravity. The system names it `gravity__g`, as it names the arguments of a
subclass, so `set_params(gravity__g=1.62)` drops the ball on the Moon.

**Constants per member.** A model may give every member of a group its own value of a constant, such as one growth
rate per species. The interaction holds it as one array, and `PerMember` of `skcomplex.types`, written in
`Annotated` beside the allowed values, names the role whose group it follows. A law that runs over the members of that
group reads `s.r` as the rate of its own member, and a number gives every member the same rate.

```python continuation
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.types import PerMember


Rate = Annotated[object, PerMember('target'), RealSet.closed_open(0, oo)]


class SpeciesGrowthInteraction(Interaction):
    def __init__(self, label, *, target: Role, r: Rate = 1.0):
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context):
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.target.x, rate=context.r * context.target.x)]


species = Element('species', values={'x': np.ones(3)}, n_members=3)
growth = SpeciesGrowthInteraction('growth', target='species', r=[0.0, 0.5, 1.0])
community = System(elements=[species], interactions=[growth]).prepare()
community.simulate(horizon=np.arange(2.0)).get_values('species.x')[-1].round(2).tolist(), community.constants_
```

After one unit of time the three species have grown to 1.0, 1.65 and 2.72, the exponentials of their rates. The
system compiles the rates once, as `growth.r[i]`, so `set_params(growth__r=...)`, a sweep, or a calibration moves
them together, and a rate below zero raises a `ValidationError`, as the allowed values say.

A rule of agents reads the value of one agent with `system.get_constant('r', agent)`, and an observable of the group
reads it as `s.growth.r`. The value of an agent is the entry at its place among the members its group starts with, so
an agent that a rule creates during the run has none, and reading one for it raises a `SimulationError`.

A member may hold a vector, such as the weights of the inputs of a neuron or the centre of a trap. An array of one row
per member gives every member its row, which a law reads as `s.v`, a vector like a vector state, and a rule of agents
as an array. `prepare` checks that the array has one row per member of the group. A rule without a class marks an
entry of `constants` as a value per member with `per_member`, which maps the name of the entry to the role whose members
it follows, and the entry then compiles as a `PerMember` argument does.

```python continuation
drift = Interaction(
    'drift',
    roles={'target': 'particles'},
    constants={'v': [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]},
    per_member={'v': 'target'},
    laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.v[0] + 2 * s.v[1])],
)
particles = Element('particles', values={'x': np.zeros(3)}, n_members=3)
moving = System(elements=[particles], interactions=[drift]).prepare()
moving.simulate(horizon=np.arange(2.0)).get_values('particles.x')[-1].round(2).tolist(), moving.constants_
```

Each particle moves by `v_0 + 2 v_1` of its own row, to 1, 2 and 3, and the system compiles the rows once, as
`drift.v[i, 0]` and `drift.v[i, 1]`. `get_params` still lists the entry in `drift__constants`, and
`set_params(drift__v=...)` moves every row. The general interactions that take `constants`, such as `ChoiceInteraction`,
take `per_member` too.

**Random groups and neighbourhoods.** `along='partition'` with `along_params={'size': k}` binds random groups of `k`
members drawn at every step, which [Random groups](#random-groups) shows. `along='neighborhoods'` gives every member of a group on a lattice or a
network one group with the members around it, so a member belongs to its own group and to the groups of its neighbours,
and its updates from all of them add up. In the public goods game of Szabó and Hauert every player pays 1 into each
group it belongs to when it cooperates, and each pot, tripled, is shared among the members of its group.

```python continuation
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.spaces import LatticeSpace

play = Interaction(
    'play',
    among='players',
    along='neighborhoods',
    laws=lambda s: [
        DynamicLaw(
            target=s.member.payoff,
            update=3.0 * reduction(s.members.strategy, over=s.members) / reduction(1, kind='count', over=s.members)
            - s.member.strategy,
        ),
    ],
)
players = Element(
    'players',
    values={'strategy': [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0], 'payoff': 0.0},
    space=LatticeSpace((3, 3), metric='manhattan', boundary='fixed'),
)
game = System(elements=[players], interactions=[play]).prepare()
game.simulate(horizon=1).get_values('players.payoff')[-1].round(2).tolist()
```

The cooperator in the corner belongs to three groups and earns 1, 0.5, and 1.25 from them, 2.75 in all, while the
defector in the middle earns 7.35 from five groups without paying anything.

See its [fact sheet](../../../components/interactions.md#interaction)
and its [API entry][skcomplex.components.interactions.Interaction].

## Random groups

`along='partition'` binds an interaction to random groups. With `along_params={'size': k}` it shuffles the members of
the group `among` at every step and cuts them into groups of `k`, the members left over forming one smaller group. The laws
run once for every member of every group and read `s.member`, the member they change, `s.others`, the other members of
its group, and `s.members`, every member of the group, which reductions read with `over=s.members`. In Galam's model of
opinion, citizens discuss in groups of three and every group adopts the opinion of its majority.

```python continuation
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction, where

talks = Interaction(
    'talks',
    among='citizens',
    along='partition',
    along_params={'size': 3},
    laws=lambda s: [
        DynamicLaw(
            target=s.member.opinion, update=where(reduction(s.members.opinion, kind='mean', over=s.members) > 0.5, 1, 0)
        )
    ],
)
citizens = Element('citizens', values={'opinion': [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]}, n_members=9)
debate = System(elements=[citizens], interactions=[talks], random_state=0).prepare()
debate.simulate(horizon=4).get_values('citizens.opinion').sum(axis=1).tolist()
```

The four citizens of opinion 1 lose one of their own in the first round of discussions, and three remain after the next
three rounds. The groups come from the random stream of the run, so one seed gives the same groups every time. Players
of a public goods game and animals that meet in random encounters form groups in the same way.

See the [API entry][skcomplex.components.interactions.Interaction] of `Interaction`.

## BaseInteraction

`BaseInteraction` is the abstract base of every interaction. A new kind of interaction that runs its laws in a way of
its own derives from it. Every other interaction of your own derives from `Interaction` or from one of the classes
above.

```python
from skcomplex.components.interactions import BaseInteraction, Interaction

issubclass(Interaction, BaseInteraction)
```

`Interaction` is a subclass of `BaseInteraction`.

See its [fact sheet](../../../components/interactions.md#baseinteraction)
and its [API entry][skcomplex.components.interactions.BaseInteraction].
