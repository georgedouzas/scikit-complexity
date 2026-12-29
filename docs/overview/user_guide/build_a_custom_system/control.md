# Control

A control input is a constant of an element that something outside the laws sets during a run. Data can drive it, or
an optimal control solver can compute it for an objective. A feedback controller closes the loop with the `update` of a
law, which makes the input a state. Its bounds are its allowed values, written in `Annotated`, such as
`power: Annotated[float, RealSet.closed(0, 1)]`.

## Control inputs

A heater warms a room at the rate $p - T$, where $T$ is the temperature `T` and $p$ the `power`, a control input between
0 and 1. The interaction `warming` sets a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose rate reads the
power like any constant. `prepare` raises a `ValidationError` for an initial value outside the bounds.

```python
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import RealSet

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import System


class Heater(Element):
    def __init__(self, label, T=0.0, power: Annotated[float, RealSet.closed(0, 1)] = 0.0):
        super().__init__(label)
        self.T = T
        self.power = power


def warm(s):
    return [
        DynamicLaw(
            target=s.get_value('heater.T').diff(s.get_value('time')),
            rate=s.get_value('heater.power') - s.get_value('heater.T'),
        )
    ]


warming = Interaction('warming', laws=warm)
try:
    System(components=[Heater('heater', power=2.0), warming]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "heater.power = 2.0 is not in its domain [0, 1]", and the fix is an initial value inside the bounds.
Drive data of `simulate` supply the value of a control input as the run goes, the value of the last data time at or
before every frame. The data below switch the heater on at time 1.

```python continuation
room = System(components=[Heater('heater'), warming]).prepare()
heated = room.simulate(np.arange(7) * 0.5, data={'heater.power': ([1.0], [1.0])})
heated.get_values('heater.power').tolist()
```

The recorded power is 0.0 at the times 0 and 0.5 and 1.0 from time 1 on. Laws read a control input like a constant, and
trajectories record it like a state. Without data, a solver, or a controller, it keeps its initial value.

## Objectives and optimal control

An optimal control minimises a cost over a run. The cost is a run objective, a `StaticLaw` whose objective adds up
`integral` and `final` terms and whose `over` names the controls it steers, `StaticLaw(objective=integral(cost),
over=[s.get_value('plant.u')])`, and the bounds of a control are the allowed values of its element. A control is a value
that no dynamic law changes. The plant $x' = u$ starts at $x = 1$, and the cost integrates $(x^2 + u^2) / 2$ over one
time unit, so the control must pull the state to zero without spending too much effort.
`OptimalControlSolver(method='pontryagin')` solves the problem by the maximum principle of Pontryagin.

```python
import numpy as np

from typing import Annotated

from sage.all__sagemath_symbolics import RealSet

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import integral
from skcomplex.engine.solvers import OptimalControlSolver
from skcomplex.systems import System


class PlantElement(Element):
    def __init__(self, label, x=1.0, u: Annotated[float, RealSet.closed(-10, 10)] = 0.0):
        super().__init__(label)
        self.x = x
        self.u = u


def regulate(s):
    plant = s.get_value('plant')
    cost = StaticLaw(objective=integral((plant.x**2 + plant.u**2) / 2), over=[plant.u])
    return [DynamicLaw(target=plant.x.diff(s.get_value('time')), rate=plant.u), cost]


regulator = Interaction('regulator', laws=regulate)
plant = System(
    components=[PlantElement('plant'), regulator],
    solver=OptimalControlSolver(method='pontryagin'),
)
optimal = plant.prepare().simulate(horizon=np.arange(11) * 0.1)
solution = OptimalControlSolver(method='pontryagin').prepare(optimal.problem).solution_
round(float(optimal.get_values('plant.u')[0]), 3), round(float(solution.cost), 4)
```

The optimal control starts at -0.762, and the cost of the run is 0.3808. Both match the exact solution of this problem,
$u(0) = -\tanh 1$ and a cost of $\tanh(1) / 2$. `OptimalControlSolver`, the solver a system with controls takes by
default, solves the same problem by direct transcription.

```python continuation
transcribed = (
    plant.set_params(solver=OptimalControlSolver(method_params={'nodes': 21})).prepare().simulate(np.arange(11) * 0.1)
)
round(float(transcribed.get_values('plant.u')[0]), 3)
```

Collocation on 21 nodes gives the initial control -0.761, within 0.001 of the Pontryagin solution.

A run objective has two terms. `integral(L)` holds the running cost $L$, integrated over the run. `final(Phi)` holds the
terminal cost at the end time of the run, such as the value of the capital an economy leaves,
`StaticLaw(objective=integral(-utility) + final(-value), over=[s.get_value('economy.c')])`. The run minimises the
integral of the running cost plus the terminal cost, so a profit to maximise is minimised with its sign changed.
`integral` and `final` belong to the objective of a `StaticLaw` alone, and a run objective needs continuous time.

`OptimalControlSolver(method='pontryagin')` builds the Hamiltonian $H = L + \lambda \cdot f$ of the running cost $L$ and
the rates $f$. It derives the costate equations $\lambda' = -\partial H / \partial x$ and the stationarity condition
$\partial H / \partial u = 0$ symbolically, and projects the controls onto their bounds. Where $H$ is linear in a
control, it takes a bound. It solves the two-point problem by a forward-backward sweep.

`OptimalControlSolver(method_params={'nodes': ..., 'scheme': ...})` transcribes the problem with the `'hermite-simpson'`
or `'trapezoidal'` scheme, and solves it with the `minimize` of SciPy, with the Jacobians derived symbolically.
Collocation solves bang-bang controls, singular arcs, and saddle paths on which the sweep diverges.

Both solve the problem over the whole run when it starts. A solver prepared on the `problem` of a trajectory, with the
same end time, holds in its `solution_` the solution on its grid, its cost, and, for
`OptimalControlSolver(method='pontryagin')`, the costates.

Every solver declares what it supports. The optimal control solvers run in continuous time without a space, with rate,
constraint, and objective laws, real and angle states, and elements. `OptimalControlSolver(method='pontryagin')` also
applies boundary laws after every step of its sweep, and `OptimalControlSolver` keeps the states of nonnegative domains
nonnegative instead.

| Solver | Laws | Method |
| --- | --- | --- |
| `OptimalControlSolver(method='pontryagin')` | rate, constraint, objective, boundary | symbolic costates and a forward-backward sweep |
| `OptimalControlSolver` | rate, constraint, objective | direct transcription solved by SLSQP or trust-constr |

`simulate` raises a `SolverError` when a system with noise, jumps, or updates runs with an optimal control solver, when
it runs in discrete time, or when it has no run objective.

```python continuation
from skcomplex.errors import SolverError


def push(s):
    return [DynamicLaw(target=s.get_value('plant.x').diff(s.get_value('time')), rate=s.get_value('plant.u'))]


drift = Interaction('drift', laws=push)
try:
    System(
        components=[PlantElement('plant'), drift],
        solver=OptimalControlSolver(method='pontryagin'),
    ).prepare().simulate(horizon=1.0)
except SolverError as error:
    message = str(error)
message
```

The message reads "OptimalControlSolver needs a run objective", and the fix is to state the cost with a `StaticLaw`
whose objective holds `integral` or `final`, such as
`StaticLaw(objective=integral(x**2 + u**2), over=[u])`, with `x` and `u` read as `s.get_value('plant.x')` and
`s.get_value('plant.u')`.

## Feedback controllers

You write a feedback controller as an [`Interaction`](../core_components/interactions.md#interaction). Its control input
is a plain value of the plant, and it sets that value with the `update` of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) beside the rates. The update makes the input a state that holds
within each solver step, so the plant declares nothing. A thermostat with the gain $k$ sets the power of a heater to
$k (T^* - T)$ from the gap between the setpoint $T^*$ and the temperature $T$ of the room.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def thermostat(s):
    room = s.get_value('room')
    return [
        DynamicLaw(target=room.T.diff(s.get_value('time')), rate=room.power - room.T),
        DynamicLaw(target=room.power, update=s.get_value('gain') * (s.get_value('setpoint') - room.T)),
    ]


constants = {'gain': 9.0, 'setpoint': 1.0}
controller = Interaction('thermostat', constants=constants, laws=thermostat)
room = Element('room', states={'T': 0.0, 'power': 0.0})
heating = System(components=[room, controller], solver='runge_kutta', solver_params={'dt': 0.01})
heating.prepare().simulate(horizon=np.arange(4.0)).get_values('room.T').round(3).tolist()
```

The room warms from 0 to 0.9 within one unit of time and stays there, below the setpoint 1. A proportional controller
leaves this offset, $T^*/(1 + k)$, and an integral term removes it. A proportional-integral-derivative controller sets
the input to $k_p e + k_i \int e \, dt - k_d y'$, from the error $e = T^* - y$ of a measured state $y$, and adds a
`DynamicLaw` whose target is the integral of the error on an element of its own. A state feedback controller sets it to
$-K x$.

The update sets the control after every solver step, so a fixed-step solver with small steps makes the controller close
to a continuous one. The [inverted pendulum][pid-inverted-pendulum] and the [regulated oscillator][lqr-oscillator] of
the gallery are built this way.

## Linear analysis

Near an operating point a system behaves like a linear one, which you can check for control and observation and steer
with a linear-quadratic regulator. A system is controllable when its inputs can steer every state, and observable when
its outputs reveal every state. The analysis `linearization(system, controls=..., outputs=..., at=...)` finds the
state-space matrices `A`, `B`, `C`, and `D` of a system under continuous time near an operating point, from its symbolic
Jacobians. The controls are named by their dotted names. They are constants that no law of the plant changes, such as
the force `cart.force` below. A force pushes a cart along a rail, and its position is the output.

```python
from skcomplex.analysis import linearization
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Push(Interaction):
    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        cart, t = s.get_value(self.target), s.get_value('time')
        self.laws_ = [DynamicLaw(target=cart.x.diff(t, 2), rate=cart.force)]


cart = System(components=[Element('cart', states={'x': 0.0}, constants={'force': 0.0}), Push('push', target='cart')])
linear = linearization(
    cart,
    controls=['cart.force'],
    outputs=['cart.x'],
    state_weights=[[1, 0], [0, 1]],
    control_weights=[[1]],
)
linear.states, linear.controllability, linear.observability
```

The controllability and the observability are both 2, the ranks of the Kalman matrices, so the force steers both states
and the position reveals both. With the weights `state_weights` and `control_weights`, the result holds the gain of the
linear-quadratic regulator, from the solution of the Riccati equation by SciPy.

```python continuation
linear.gain.round(3).tolist()
```

The gain is `[[1.0, 1.732]]`, which is $[1, \sqrt{3}]$, so the regulator pushes with the force $-x - 1.732 x'$. The
states are `cart.x` and `cart.x'`, named with a prime for the derivative as in trajectories.

These scripts of the gallery compute optimal controls: the [harvest of a stock][optimal-harvesting], the [consumption of
an economy][optimal-consumption], the [vaccination against an epidemic][sir-vaccination], and the
[chemotherapy][optimal-chemotherapy] and [immunotherapy][optimal-immunotherapy] of a tumour.

[lqr-oscillator]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/control/plot_lqr_oscillator.py
[optimal-chemotherapy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/oncology/plot_optimal_chemotherapy.py
[optimal-consumption]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/macroeconomics/plot_optimal_consumption.py
[optimal-harvesting]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/resources/plot_optimal_harvesting.py
[optimal-immunotherapy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/oncology/plot_optimal_immunotherapy.py
[pid-inverted-pendulum]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/control/plot_pid_inverted_pendulum.py
[sir-vaccination]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/epidemiology/plot_sir_vaccination.py
