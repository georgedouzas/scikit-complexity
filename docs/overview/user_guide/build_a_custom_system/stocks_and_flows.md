# Stocks and flows

This page builds stocks that change only through flows, as in system dynamics, checks that what flows is conserved, and
finds the feedback loops that drive them. A stock is an amount that accumulates, such as the people of a town or the
water in a bath, and a flow is a rate at which an amount enters or leaves a stock. In the library a stock is a value
tagged with a quantity, such as `Annotated[float, Quantity('people')]`, and a flow is one law whose target maps each
stock to the sign of its change, such as `DynamicLaw(target={s.alive: -1, s.dead: +1}, rate=f, label='deaths')`.

## Stocks and their flows

This section builds a population whose only changes are births and deaths. An
[`Interaction`](../core_components/interactions.md#interaction) returns one
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) per flow, whose target maps each stock to the sign of its change and
whose label names the flow. A flow from outside the system only enters a stock, and a flow out of it only leaves one.
The population is an [`Element`](../core_components/elements.md#element) with ten people of the quantity `people`, and
the interaction holds a birth rate of 3 percent a year and a death rate of 1 percent. The birth rate falls to zero
between 100 and 200 people through `series(x, points, values)`, a table function that is piecewise linear between its
points and flat outside them.

```python
from typing import Annotated

import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import series
from skcomplex.systems import System
from skcomplex.types import Observable, Quantity


class Population(Element):
    def __init__(self, label, n: Annotated[float, Quantity('people')] = 0.0):
        super().__init__(label)
        self.n = n


def birth_rate(n, b):
    return b * n * series(n, (0, 100, 200), (1.0, 1.0, 0.0))


def observed_birth_rate(s):
    return birth_rate(s.crowd.n, s.flows.b)


def turnover(s):
    n = s.target.n
    return [
        DynamicLaw(target={n: +1}, rate=birth_rate(n, s.b), label='births'),
        DynamicLaw(target={n: -1}, rate=s.d * n, label='deaths'),
    ]


flows = Interaction('flows', roles={'target': 'crowd'}, params={'b': 0.03, 'd': 0.01}, laws=turnover)
crowd = System(elements=[Population('crowd', n=10.0)], interactions=[flows]).prepare()
observed = [Observable('birth_rate', observed_birth_rate)]
trajectory = crowd.set_params(observables=observed).prepare().simulate(horizon=np.arange(11.0))
round(float(trajectory.get_values('crowd.births')[-1]), 3), round(float(trajectory.get_values('crowd.deaths')[-1]), 3)
```

After ten years the births run at 0.366 people a year and the deaths at 0.122. A flow between two stocks maps both, such
as `DynamicLaw(target={s.alive: -1, s.dead: +1}, rate=f, label='deaths')`. The trajectory records every flow `f` under
its label, after the element of its stocks, such as `crowd.births`, or after the interaction when its stocks belong to
several elements. The gallery shares an interaction that takes the flows as a table, the [flow
interaction][flowinteraction] of its general realizations.

An intermediate expression, such as the birth rate, is a function that the laws call. `Observable(label, function)`
records it from the namespace of the system, which holds the values of every element under its label, such as
`s.crowd.n`, and the parameters of every interaction under its label, such as `s.flows.b`.

```python continuation
round(float(trajectory.get_values('birth_rate')[-1]), 3)
```

The observable `birth_rate` reads 0.366 at ten years, the same value as the flow `crowd.births`.

## Conservation

This section checks that the stocks change only through flows and shows how much of each quantity enters from
outside. A rate or update law outside flows that changes a tagged state raises `ConservationError` when the system
compiles. The analysis `symbolic(system, kind='conservation')` returns the net inflow of every quantity from the
environment, after checking that the internal flows cancel.

```python continuation
from skcomplex.analysis import loops, symbolic
from skcomplex.engine.runtime import ConservationObserver

symbolic(crowd, kind='conservation').inflows
```

The inflow of `people` is the birth rate times the population, `b_flows*n_crowd` times the table of the birth rate,
minus the deaths `d_flows*n_crowd`. The compiler accumulates this inflow in the hidden state `__boundary.<quantity>`,
and the observer `ConservationObserver` checks at every frame that each total changed only by it. The analysis
`loops(trajectory, kind='flow-matrix', kind_params={'frame': frame})` gives the transaction-flow matrix of a frame of a
trajectory, with one row per flow and one column per holder.

```python continuation
monitored = crowd.simulate(np.arange(11.0), observers=[ConservationObserver()])
loops(monitored, kind='flow-matrix').matrix.sum(axis=1).tolist()
```

The rows of the matrix sum to `[0.0, 0.0]`, since every flow leaves one holder and enters another, the environment
included. A flow with only one stock is booked against the column `environment`.

`distributed_delay(value, time, order, conserved=True)` is a material delay of any order. It is a chain of hidden
stocks in series, and it returns their outflow. With `conserved=False` it is an information smoothing. It adds hidden
stocks `<element path>.<kind>_delay<order>_<index>` to the rate laws of single elements and interactions, and they
start in equilibrium with their input. The `DELAY1` and `DELAY3` functions of system dynamics are
`distributed_delay(value, time, 1)` and `distributed_delay(value, time, 3)`, and `SMOOTH` is
`distributed_delay(value, time, conserved=False)`.

## Feedback loops

This section finds the feedback loops of a system and ranks them over a run. A feedback loop is a closed chain of
dependencies, through which a change in a state comes back to it. It is reinforcing when the change returns with the
same sign and balancing when it returns with the opposite sign. `loops(system)` derives the signed dependency graph of
a system from its laws and lists its feedback loops with their polarity.

```python continuation
feedback = loops(crowd)
[(polarity, ' -> '.join(nodes)) for nodes, polarity in zip(feedback.loops, feedback.polarities, strict=True)]
```

The population has a reinforcing loop through its births, `crowd.n -> crowd.births`, and a balancing loop through
its deaths.
`loops(trajectory, kind='dominance')` ranks the loops by their gains at every frame of a trajectory.

```python continuation
dominance = loops(trajectory, kind='dominance')
dominance.polarities[int(dominance.dominant[-1])]
```

The reinforcing loop dominates at the last frame, since the births still outrun the deaths at ten years.

An edge of the graph goes from one state to another when the rate of the second depends on the first, with the sign of
the entry of the Jacobian. In systems that declare flows, the edges also go through the flows, the rate laws whose
targets map stocks to signs. They go from a state to every flow it drives, and from a flow to the stock it maps to `+1`
with sign `+` and to the stock it maps to `-1` with sign `-`.

The graph is that of any system with a vector field or a map, not only of stocks and flows. At one prey and one
predator, prey growth closes a reinforcing self-loop, predator death a balancing one, and predation a balancing loop
through both populations.

```python continuation
def hunt(s):
    x, y = s.prey.x, s.predators.x
    return [DynamicLaw(target=x, rate=s.r * x - s.a * x * y), DynamicLaw(target=y, rate=s.b * x * y - s.d * y)]


rates = {'r': 1.1, 'a': 0.4, 'b': 0.1, 'd': 0.4}
hunting = Interaction('hunting', roles={'prey': 'prey', 'predators': 'predators'}, params=rates, laws=hunt)
animals = [Element('prey', values={'x': 10.0}), Element('predators', values={'x': 5.0})]
predation = loops(System(elements=animals, interactions=[hunting]), kind_params={'state': [1.0, 1.0]})
dict(zip(predation.loops, predation.polarities, strict=True))
```

The loops read `('prey.x',)` reinforcing, `('predators.x',)` balancing, and `('predators.x', 'prey.x')` balancing.

## Conserved quantities between agents

This section moves money and claims between agents so that the totals stay constant, and lets the run check it. Agents
move conserved quantities between each other inside rules. `transfer(source, sink, amount, state)` moves an amount
between two agents at once. A negative holding is an amount owed, and the total holdings stay constant. Here three
traders, an [`Element`](../core_components/elements.md#element) with `n_members=3`, each hold 10 units of cash, and at
every step each one lends a unit to the first trader in exchange for a claim, through a rule, the `update` of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose value is a function. A run checks that an expression keeps
its first value with the parameter `invariants={name: tolerance}` of the system, where the name is an observable of the
run, here the total net worth.

```python
from typing import Annotated

from skcomplex.types import Observable
from skcomplex.components.elements import Element
from skcomplex.types import Quantity
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import transfer
from skcomplex.systems import System


def net_worth(agent):
    return agent.cash + agent.claims - agent.equity


def lend(agent, system):
    borrower = system.get_agents('traders')[0]
    if borrower != agent:
        transfer(agent, borrower, 1.0, 'cash')
        transfer(borrower, agent, 1.0, 'claims')


class Trader(Element):
    def __init__(
        self,
        label,
        cash: Annotated[float, Quantity('money')] = 10.0,
        claims: Annotated[float, Quantity('claims')] = 0.0,
        equity=10.0,
        n_members=None,
    ):
        super().__init__(label, n_members=n_members)
        self.cash = cash
        self.claims = claims
        self.equity = equity


lending = Interaction('lending', roles={'target': 'traders'}, laws=lambda s: [DynamicLaw(target=s.target, update=lend)])
balance = Observable('net_worth', net_worth, group='traders', kind='sum')
market = System(elements=[Trader('traders', n_members=3)], interactions=[lending]).prepare()
traders = market.set_params(observables=[balance], invariants={'net_worth': 1e-9}).prepare().simulate(horizon=3)
float(traders.get_agents('traders', 3).values['cash'].sum())
```

The cash of the three traders still sums to 30.0 after three steps, and the net worth keeps its first value within
`1e-9`. At every frame the run compares the observable with its value at the first frame. It raises
`ConservationError`, naming the observable and the first frame that breaks it. Removing an agent that still holds a
tagged state also raises `ConservationError`, until its holdings are settled with transfers.

## Translating systems

This section turns a Vensim or Stella file into a system that runs and that the analyses read.
`SystemDynamicsTranslator(path)` reads a Vensim (`.mdl`) or XMILE (`.xmile`, `.xml`, `.stmx`) file and writes the
source of a system module. PySD reads the file. The translator writes `source_` from the abstract model of PySD, and
`settings_` from the control section of the file. The source is saved and imported like any module. The file below
holds a population with births and deaths.

```python fixture:extra_exchange
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np

from skcomplex.analysis import loops
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.engine.translators import SystemDynamicsTranslator

text = """
Population = INTEG(Births - Deaths, 100) ~ People ~ |
Births = Population * Birth Fraction ~ People/Year ~ |
Deaths = Population / Lifetime ~ People/Year ~ |
Birth Fraction = 0.03 ~ 1/Year ~ |
Lifetime = 70 ~ Years ~ |
Doubling Share = Population / 200 ~ Dmnl ~ |
INITIAL TIME = 0 ~ Years ~ |
FINAL TIME = 100 ~ Years ~ |
TIME STEP = 0.25 ~ Years ~ |
SAVEPER = 1 ~ Years ~ |
"""
folder = Path(tempfile.mkdtemp())
(folder / 'people.mdl').write_text(text)
translator = SystemDynamicsTranslator(folder / 'people.mdl').prepare().apply()
(folder / 'translated_people.py').write_text(translator.source_)
sys.path.insert(0, str(folder))
module = importlib.import_module('translated_people')
translator.settings_.until, module.DT
```

The run lasts 100 years with steps of 0.25 years, as the control section of the file says. The births and deaths of
the population are its only flows, so the module defines two things.

- The system class `PeopleSystem`, named after the file, a subclass of
  [`BaseSystem`](../core_components/systems.md#basesystem). Its keyword arguments are the constants, with the values
  of the file as defaults. It builds an element that holds the stocks and the constants, and an interaction `flows`
  with one labelled rate law per flow. Its default observables are one per auxiliary.
- The constants `START`, `UNTIL`, `DT`, `SAVE_EVERY`, and `HORIZON`, the frame times of the run of the file, which
  span its length in frames of the saving interval.

The class runs like any system, with its constants as model parameters, to the horizon of the file.

```python continuation fixture:extra_exchange
system = module.PeopleSystem(birth_fraction=0.04)
trajectory = system.prepare().simulate(horizon=module.HORIZON)
trajectory.get_values('people.births')[0], trajectory.get_values('people.doubling_share')[0]
```

With a birth fraction of 0.04, the births start at 4.0 people a year and the doubling share at 0.5, a population of
100 against the 200 of its definition. The loops of the translated system are those of the population above.

```python continuation fixture:extra_exchange
loops(system).polarities
```

The block returns `['reinforcing', 'balancing']`, the births and the deaths. The model parameters of the class are the
constants of the file.

```python continuation fixture:extra_exchange
from skcomplex.systems import BaseSystem

issubclass(module.PeopleSystem, BaseSystem), list(system.get_params())
```

The block returns `True` and the parameters `birth_fraction`, `label`, and `lifetime`, with settings such as `backend`
and `solver`. A file whose stocks also change outside flow variables gets one more interaction per remaining rate.

Time in the module runs from zero, and `Time` in the file becomes `t + START`. The variables of the file become these.

- A flow variable that leaves one stock and enters another is a flow between them, named after the variable, in the
  one interaction of the flows, labelled `flows`, whose laws follow the table `FLOWS` of the module. A flow
  variable of one stock is a flow with the environment, with only the stock it enters or leaves. The trajectory
  reports each flow as `<element>.<flow>`.
- The rest of the net rate of a stock is the `rate` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) of an
  interaction. When it has the form `(goal - stock) / time` or `(goal - stock) * rate`, its rate is
  `(goal - stock) / time` of a goal function and a time function.
- An auxiliary is a private function `_name(s, t)` of the module that the laws call, and an `Observable` under its
  snake-case name. The observable reads the element, and the trajectory records it under the element, such as
  `people.doubling_share`.
- A lookup is a `series` of its input through its points. The built-in functions are `where`, `step`, `ramp`, `pulse`,
  `pulse_train`, `distributed_delay` for the delays and smoothings, `delayed`, `minimum`, `maximum`, `clip`, and the
  uniform and normal draws of `draw`.
- A system whose stocks are all subscripted over one range is an `Element` with `n_members=`, one member per
  subscript. `SUM` over the range is `reduction`, and a read of one subscript is a `reduction` over that member.

The default solver finds the exact solution. Vensim and Stella integrate with Euler steps by default. A run with
`solver=RungeKuttaSolver(method='euler', dt=module.DT)` and frames at every step of `module.DT` reproduces their run
step by step. A run with the default solver
differs from it by the Euler error of the time step of the file.

```python continuation fixture:extra_exchange
steps = np.arange(round(module.UNTIL / module.DT) + 1) * module.DT
stepped = system.set_params(solver=RungeKuttaSolver(method='euler', dt=module.DT)).prepare().simulate(horizon=steps)
final = stepped.get_values('people.population')[-1]
round(float(final), 3)
```

The Euler run ends with 1297.726 people after 100 years.

One `ValidationError` lists every construct that does not translate, with its variable. These are `GAME`, `ALLOCATE`,
the vector functions, `TREND`, `FORECAST`, `SAMPLE IF TRUE`, data read from spreadsheets, macros, variables subscripted
over more than one range, systems that mix subscripted and unsubscripted stocks, delays and smoothings whose initial
value differs from their input, and `DELAY FIXED` of anything other than a stock.

The library sets these limits on what a translated module does.

- The core takes random draws only in update and renewal laws. A module with a random function translates, but raises
  `IncompatibleLawsError` when its system is prepared.
- A run cannot record an auxiliary that reads `DELAY FIXED`, or a delay that no law reads, so `observables` leaves it
  out.
- A trajectory records the flow of one member from the values of that member. So in a group, a flow variable that
  reads `SUM` or one named subscript stays in the rate of its stock, without a flow, and its value stays an observable.

These scripts of the gallery build systems on flows.

- Engineering processes: the [bathtub][bathtub], [rice milling][rice-milling], [solid waste][solid-waste], [food
  relief][food-relief], and [irrigation][irrigation].
- Markets: the [car dealer][car-dealer], the [commodity cycle][commodity-cycle], and the [beer game][beer-game].
- Innovation: the [diffusion of Bass][bass-diffusion].
- Macroeconomics: the [stock-flow consistent economy][stock-flow-consistent-economy].
- Organizations: [success to the successful][success-to-the-successful], [shifting the burden][shifting-the-burden],
  and [escalation][escalation].

[bass-diffusion]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/innovation/plot_bass_diffusion.py
[bathtub]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/processes/plot_bathtub.py
[beer-game]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/markets/plot_beer_game.py
[car-dealer]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/markets/plot_car_dealer.py
[commodity-cycle]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/markets/plot_commodity_cycle.py
[escalation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/organizations/plot_escalation.py
[flowinteraction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#flowinteraction
[food-relief]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/processes/plot_food_relief.py
[irrigation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/processes/plot_irrigation.py
[rice-milling]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/processes/plot_rice_milling.py
[shifting-the-burden]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/organizations/plot_shifting_the_burden.py
[solid-waste]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/processes/plot_solid_waste.py
[stock-flow-consistent-economy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/macroeconomics/plot_stock_flow_consistent_economy.py
[success-to-the-successful]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/organizations/plot_success_to_the_successful.py
