# Control

This page steers a system with a control input. It drives the input by data, computes the optimal control for an
objective, or closes the loop with a feedback controller. A control input is a value of an element that no law
changes but that drive data, a solver, or a controller set during a run. Its bounds are its allowed values, written in
`Annotated`, such as `power: Annotated[float, RealSet.closed(0, 1)]`.

## Control inputs

This section declares a control input and drives it by data. A heater warms a room at the rate `power - T`, and
its power is a control input between 0 and 1. The interaction `warming` sets a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose rate reads the power like any parameter. `prepare` raises a
`ValidationError` for an initial value outside the bounds.

```python
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import System


class Heater(Element):
    def __init__(self, label, T=0.0, power: Annotated[float, RealSet.closed(0, 1)] = 0.0):
        super().__init__(label)
        self.T = T
        self.power = power


def warm(s):
    return [DynamicLaw(target=s.target.T, rate=s.target.power - s.target.T)]


warming = Interaction('warming', roles={'target': 'heater'}, laws=warm)
try:
    System(elements=[Heater('heater', power=2.0)], interactions=[warming]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message reads "heater.power = 2.0 is not in its domain [0, 1]", and the fix is an initial value inside the
bounds. Drive data of `simulate` supply the value of a control input as the run goes, the value of the last data time
at or before every frame. Here they switch the heater on at time 1.

```python continuation
room = System(elements=[Heater('heater')], interactions=[warming]).prepare()
heated = room.simulate(np.arange(7) * 0.5, data={'heater.power': ([1.0], [1.0])})
heated.get_values('heater.power').tolist()
```

The recorded power is 0.0 at the times 0 and 0.5 and 1.0 from time 1 on. Laws read a control input like a parameter,
and trajectories record it like a state. Drive data, an optimal control solver, or a feedback controller supply its
value. Without one it keeps its initial value.

## Objectives and optimal control

This section finds the control that minimises a cost over a run. The cost is a run objective, a `StaticLaw` whose
objective adds up `integral` and `final` terms and whose `over` names the controls it steers,
`StaticLaw(objective=integral(cost), over=[s.plant.u])`, and the bounds of a control are the allowed values of its
element. A control is a value that no dynamic law changes.
The plant `x' = u` starts at `x = 1`, and the cost integrates `(x^2 + u^2) / 2` over one time unit, so the control
must pull the state to zero without spending too much effort. `OptimalControlSolver(method='pontryagin')` solves the
problem by the maximum principle of Pontryagin.

```python
import numpy as np

from typing import Annotated

from sage.all__sagemath_symbolics import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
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
    plant = s.target
    cost = StaticLaw(objective=integral((plant.x**2 + plant.u**2) / 2), over=[plant.u])
    return [DynamicLaw(target=plant.x, rate=plant.u), cost]


regulator = Interaction('regulator', roles={'target': 'plant'}, laws=regulate)
plant = System(
    elements=[PlantElement('plant')],
    interactions=[regulator],
    solver=OptimalControlSolver(method='pontryagin'),
)
optimal = plant.prepare().simulate(horizon=np.arange(11) * 0.1)
solution = OptimalControlSolver(method='pontryagin').prepare(optimal.problem).solution_
round(float(optimal.get_values('plant.u')[0]), 3), round(float(solution.cost), 4)
```

The optimal control starts at -0.762, and the cost of the run is 0.3808. Both match the exact solution of this problem,
`u(0) = -tanh(1)` and a cost of `tanh(1) / 2`. `OptimalControlSolver`, the solver a system with controls takes by
default, solves the same problem by direct transcription.

```python continuation
transcribed = (
    plant.set_params(solver=OptimalControlSolver(method_params={'nodes': 21})).prepare().simulate(np.arange(11) * 0.1)
)
round(float(transcribed.get_values('plant.u')[0]), 3)
```

Collocation on 21 nodes gives the initial control -0.761, within 0.001 of the sweep. A run objective has two parts.

- `integral(L)` holds the running cost `L`, integrated over the run.
- `final(Phi)` holds the terminal cost at the end time of the run, such as the value of the capital an economy leaves,
  `StaticLaw(objective=integral(-utility) + final(-value), over=[s.target.c])`.

`integral` and `final` belong to the objective of a `StaticLaw` alone, and a run objective needs continuous time.

The run minimises the integral of the running cost plus the terminal cost. A cost to maximise, such as a profit, is
minimised with its sign changed.

Two solvers optimise the objective over the controls of the system.

- `OptimalControlSolver(method='pontryagin')` builds the Hamiltonian `H = L + λ · f` of the running cost `L` and the
  rates `f`. It derives the costate equations `λ' = -∂H/∂x` and the stationarity condition `∂H/∂u = 0` symbolically,
  and projects the controls onto their bounds. Where `H` is linear in a control, it takes a bound. It solves the
  two-point problem by a forward-backward sweep.
- `OptimalControlSolver(method_params={'nodes': ..., 'scheme': ...})` transcribes the problem with the
  `'hermite-simpson'` or `'trapezoidal'` scheme, and solves it with the `minimize` of SciPy, with the Jacobians
  derived symbolically. Collocation solves bang-bang controls, singular arcs, and saddle paths on which the sweep
  diverges.

Both solve the problem over the whole run when it starts. A solver prepared on the `problem` of a trajectory, with the
same end time, holds in its `solution_` the solution on its grid, its cost, and, for
`OptimalControlSolver(method='pontryagin')`, the costates.

Every solver declares what it supports. The optimal control solvers declare continuous time, no space, rate,
constraint, and objective laws, real and angle states, and elements. `OptimalControlSolver(method='pontryagin')` also
applies boundary laws after every step of its sweep, and `OptimalControlSolver` keeps the states of nonnegative
domains nonnegative instead.

| Solver | Laws | Method |
| --- | --- | --- |
| `OptimalControlSolver(method='pontryagin')` | rate, constraint, objective, boundary | symbolic costates and a forward-backward sweep |
| `OptimalControlSolver` | rate, constraint, objective | direct transcription solved by SLSQP or trust-constr |

`simulate` raises a `SolverError` for each of these cases.

- A system with noise, jumps, or updates runs with an optimal control solver.
- A system has no run objective.
- A system runs under discrete time, since an objective needs static or continuous time.

```python continuation
from skcomplex.errors import SolverError

drift = Interaction('drift', roles={'target': 'plant'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.target.u)])
try:
    System(
        elements=[PlantElement('plant')],
        interactions=[drift],
        solver=OptimalControlSolver(method='pontryagin'),
    ).prepare().simulate(horizon=1.0)
except SolverError as error:
    message = str(error)
message
```

The message reads "OptimalControlSolver needs a run objective", and the fix is to state the cost with a `StaticLaw`
whose objective holds `integral` or `final`, such as `StaticLaw(objective=integral(s.plant.x**2 + s.plant.u**2),
over=[s.plant.u])`.

## Feedback controllers

This section closes the loop with a controller of your own. The core holds no feedback controller, because a
controller is an [`Interaction`](../core_components/interactions.md#interaction) that you write.

- Its control input is a plain value of the plant, such as the `force` of
  `Element('cart', values={'x': 0.0, 'force': 0.0})`, and it sets that value with the `update` of a
  [`DynamicLaw`](../core_components/laws.md#dynamiclaw) beside the rates, such as
  `DynamicLaw(target=s.plant.force, update=-K * x)`. A value that such an update sets after each solver step is a state
  that holds within the step, so the plant declares nothing.
- A proportional-integral-derivative controller sets it to `kp e + ki ∫ e dt - kd y'`, from the error `e = setpoint - y`
  of a measured state. It adds a `DynamicLaw` with the integral of the error as its target on an element of its own.
- A state feedback controller sets it to `-K x`.

The update sets the control after every solver step. So a fixed-step solver with small steps makes the controller
close to a continuous one. The [inverted pendulum][pid-inverted-pendulum] and the [regulated oscillator][lqr-oscillator]
of the gallery are built this way.

## Linear analysis

This section linearises a system near an operating point, checks that it can be controlled and observed, and designs a
linear-quadratic regulator. A system is controllable when its inputs can steer every state, and observable when its
outputs reveal every state. The analysis `linearization(system, controls=..., outputs=..., at=...)` finds the
state-space matrices `A`, `B`, `C`, and `D` of a system under continuous time near an operating point, from its
symbolic Jacobians. The controls are named by their dotted names. They are parameters that no law of the plant changes,
such as the force `cart.force` below, or adaptive parameters. A cart on a rail, pushed by a force, serves as the system,
and its position is the output.

```python
from skcomplex.analysis import linearization
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Push(Interaction):
    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, context):
        super()._prepare(context)
        cart, t = context.target, context.t
        self.laws_ = [DynamicLaw(target=cart.x.diff(t, 2), rate=cart.force)]


cart = System(elements=[Element('cart', values={'x': 0.0, 'force': 0.0})], interactions=[Push('push', target='cart')])
linear = linearization(
    cart,
    controls=['cart.force'],
    outputs=['cart.x'],
    state_weights=[[1, 0], [0, 1]],
    control_weights=[[1]],
)
linear.states, linear.controllability, linear.observability
```

The controllability and the observability are both 2, the ranks of the Kalman matrices, so the force steers both
states and the position reveals both. With the weights `state_weights` and `control_weights`, the result holds the
gain of the linear-quadratic regulator, from the solution of the Riccati equation by SciPy.

```python continuation
linear.gain.round(3).tolist()
```

The gain is `[[1.0, 1.732]]`, which is `[1, sqrt(3)]`, so the regulator pushes with the force `-x - 1.732 x'`. The
states are `cart.x` and `cart.x'`, named with a prime for the derivative as in trajectories.

These scripts of the gallery compute optimal controls: the [harvest of a stock][optimal-harvesting], the [consumption
of an economy][optimal-consumption], the [vaccination against an epidemic][sir-vaccination], and the
[chemotherapy][optimal-chemotherapy] and [immunotherapy][optimal-immunotherapy] of a tumour.

[lqr-oscillator]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/control/plot_lqr_oscillator.py
[optimal-chemotherapy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/oncology/plot_optimal_chemotherapy.py
[optimal-consumption]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/macroeconomics/plot_optimal_consumption.py
[optimal-harvesting]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/resources/plot_optimal_harvesting.py
[optimal-immunotherapy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/oncology/plot_optimal_immunotherapy.py
[pid-inverted-pendulum]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/control/plot_pid_inverted_pendulum.py
[sir-vaccination]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/epidemiology/plot_sir_vaccination.py
