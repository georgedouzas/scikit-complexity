# Stocks and flows

In system dynamics a stock is an amount that accumulates, such as the people of a town or the water in a bath, and a
flow is a rate at which an amount enters or leaves a stock. A stock is a value tagged with a quantity, such as
`Annotated[float, Quantity('people')]`, and a flow is one law whose target maps each stock to the sign of its change.

## Stocks and their flows

A population changes only through births and deaths. Each flow is one
[`DynamicLaw`](../core_components/laws.md#dynamiclaw), whose target maps each stock to the sign of its change and whose
label names the flow. A flow from outside the system only enters a stock, and a flow out of it only leaves one.
The population is an [`Element`](../core_components/elements.md#element) with ten people of the quantity `people`, and
the interaction holds a birth rate of 3 percent a year and a death rate of 1 percent. The birth rate falls to zero
between 100 and 200 people through `series(x, points, values)`, a table function that is piecewise linear between its
points and flat outside them.

```python
from typing import Annotated

import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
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
    n = s.get_value('crowd.n')
    return [
        DynamicLaw(target={n: +1}, rate=birth_rate(n, s.get_value('b')), label='births'),
        DynamicLaw(target={n: -1}, rate=s.get_value('d') * n, label='deaths'),
    ]


flows = Interaction('flows', constants={'b': 0.03, 'd': 0.01}, laws=turnover)
crowd = System(components=[Population('crowd', n=10.0), flows]).prepare()
observed = [Observable('birth_rate', observed_birth_rate)]
trajectory = crowd.set_params(observables=observed).prepare().simulate(horizon=np.arange(11.0))
round(float(trajectory.get_values('crowd.births')[-1]), 3), round(float(trajectory.get_values('crowd.deaths')[-1]), 3)
```

After ten years the births run at 0.366 people a year and the deaths at 0.122. A flow between two stocks maps both, such
as `DynamicLaw(target={s.get_value('crowd.alive'): -1, s.get_value('crowd.dead'): +1}, rate=f, label='deaths')`. The
trajectory records every flow `f` under its label, after the element of its stocks, such as `crowd.births`, or after the
interaction when its stocks belong to several elements. The gallery shares an interaction that takes the flows as a
table, the
[flow interaction][flowinteraction].

An intermediate expression, such as the birth rate, is a function that the laws call. `Observable(label, function)`
records it from the namespace of the system, which holds the values of every element under its label, such as
`s.crowd.n`, and the constants of every interaction under its label, such as `s.flows.b`.

```python continuation
round(float(trajectory.get_values('birth_rate')[-1]), 3)
```

The observable `birth_rate` reads 0.366 at ten years, the same value as the flow `crowd.births`.

## Conservation

Tagged stocks change only through flows. A rate or update law that changes a tagged state without being a flow raises
`ConservationError` when the system is prepared. The analysis `symbolic(system, kind='conservation')` returns the net
inflow of every quantity from the environment, after checking that the internal flows cancel.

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

A feedback loop is a closed chain of
dependencies, through which a change in a state comes back to it. It is reinforcing when the change returns with the
same sign and balancing when it returns with the opposite sign. `loops(system)` derives the signed dependency graph of
a system from its laws and lists its feedback loops with their polarity.

```python continuation
feedback = loops(crowd)
[(polarity, ' -> '.join(nodes)) for nodes, polarity in zip(feedback.loops, feedback.polarities, strict=True)]
```

The population has a reinforcing loop through its births, `crowd.n -> crowd.births`, and a balancing loop through
its deaths. `loops(trajectory, kind='dominance')` ranks the loops by their gains at every frame of a trajectory.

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
    x, y = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('r') * x - s.get_value('a') * x * y),
        DynamicLaw(target=y.diff(s.get_value('time')), rate=s.get_value('b') * x * y - s.get_value('d') * y),
    ]


rates = {'r': 1.1, 'a': 0.4, 'b': 0.1, 'd': 0.4}
hunting = Interaction('hunting', constants=rates, laws=hunt)
animals = [Element('prey', states={'x': 10.0}), Element('predators', states={'x': 5.0})]
predation = loops(System(components=[*animals, hunting]), kind_params={'state': [1.0, 1.0]})
dict(zip(predation.loops, predation.polarities, strict=True))
```

The loops read `('prey.x',)` reinforcing, `('predators.x',)` balancing, and `('predators.x', 'prey.x')` balancing.

## Conserved quantities between agents

Agents move conserved quantities, such as money, between each other. `transfer(source, sink, amount, state)` takes an
amount from one agent and gives it to another in one move, so the total holdings stay constant, and a negative holding
is an amount owed. Three traders, an [`Element`](../core_components/elements.md#element) with `constants={'n_members': 3}`, each hold
10 units of cash. At every step each one lends a unit to the first trader in exchange for a claim. The lending is the
`update` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw), here an update function of each agent.

```python
from typing import Annotated

from skcomplex.types import Observable
from skcomplex.systems import Element
from skcomplex.types import Quantity
from skcomplex.systems import Interaction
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
        super().__init__(label)
        self.n_members = n_members
        self.cash = cash
        self.claims = claims
        self.equity = equity


lending = Interaction('lending', laws=lambda s: [DynamicLaw(target=s.get_value('traders'), update=lend)])
market = System(components=[Trader('traders', n_members=3), lending]).prepare()
traders = market.simulate(horizon=3)
float(traders.get_agents('traders', 3).values['cash'].sum())
```

The cash of the three traders still sums to 30.0 after three steps. The param `invariants={name: tolerance}` of a
system makes the run check that an observable keeps its first value, here the total net worth of the traders.

```python continuation
balance = Observable('net_worth', net_worth, group='traders', kind='sum')
checked = market.set_params(observables=[balance], invariants={'net_worth': 1e-9}).prepare().simulate(horizon=3)
float(checked.get_values('net_worth')[-1])
```

Each trader starts with a net worth of $10 + 0 - 10 = 0$, cash plus claims less equity, and the total stays 0.0, its
first value, within `1e-9`. At every frame the run compares the observable with its value at the first frame, and it
raises `ConservationError` with the observable and the first frame that breaks it. Removing an agent that still holds
a tagged state also raises `ConservationError`, until its holdings are settled with transfers.

## Translating systems

A Vensim or Stella file turns into a system that runs and that the analyses read. `SystemDynamicsTranslator(path)`
reads a Vensim (`.mdl`) or XMILE (`.xmile`, `.xml`, `.stmx`) file and writes the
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

The run lasts 100 years with steps of 0.25 years, as the control section of the file says. The module defines the
system class `PeopleSystem`, named after the file, a subclass of
[`BaseSystem`](../core_components/systems.md#basesystem). Its keyword arguments are the constants of the file, with the
values of the file as defaults. It builds an element that holds the stocks and the constants, and an interaction
`flows` with one labelled rate law per flow, here the births and the deaths. Its default observables are one per
auxiliary. The module also defines `START`, `UNTIL`, `DT`, `SAVE_EVERY`, and `HORIZON`, the frame times of the run of
the file at its saving interval.

The class runs like any system, here with a higher birth fraction, to the horizon of the file.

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

The births close a reinforcing loop and the deaths a balancing one. The params of the class are the constants of the
file.

```python continuation fixture:extra_exchange
from skcomplex.systems import BaseSystem

issubclass(module.PeopleSystem, BaseSystem), list(system.get_params())
```

The class is a `BaseSystem`, and its params are `birth_fraction`, `label`, and `lifetime`, with others such as
`backend` and `solver`. A file whose stocks also change outside flow variables gets one more interaction per remaining
rate.

Time in the module runs from zero, and `Time` in the file becomes `t + START`. The variables of the file translate as
the table shows, and the trajectory reports each flow as `<element>.<flow>`.

| In the file | In the module |
| --- | --- |
| A flow variable between two stocks | A flow between them, named after the variable, in the interaction `flows`, whose laws follow the table `FLOWS` of the module |
| A flow variable of one stock | A flow with the environment |
| The rest of the net rate of a stock | The `rate` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw), as `(goal - stock) / time` of a goal function and a time function when it has the form `(goal - stock) / time` or `(goal - stock) * rate` |
| An auxiliary | A private function `_name(s, t)` that the laws call, and an `Observable` under its snake-case name, such as `people.doubling_share` |
| A lookup | A `series` of its input through its points |
| A built-in function | `where`, `step`, `ramp`, `pulse`, `pulse_train`, `distributed_delay`, `delayed`, `minimum`, `maximum`, `clip`, or `draw` |
| Stocks all subscripted over one range | An `Element` with `n_members` among its constants, one member per subscript, with `reduction` for `SUM` and for a read of one subscript |

The default solver finds the exact solution. Vensim and Stella integrate with Euler steps by default. A run with
`solver=RungeKuttaSolver(method='euler', dt=module.DT)` and frames at every step of `module.DT` reproduces their run
step by step. A run with the default solver differs from it by the Euler error of the time step of the file.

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

Random draws happen only in update laws and in jumps on a clock of waiting times, so a module with a random function
translates but raises `IncompatibleLawsError` when its system is prepared. An auxiliary that reads `DELAY FIXED`, and a
delay that no law reads, are left out of `observables`, since a run cannot record them. A trajectory records the flow
of one member from the values of that member, so in a group a flow variable that reads `SUM` or one named subscript
stays in the rate of its stock, and its value stays an observable.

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
