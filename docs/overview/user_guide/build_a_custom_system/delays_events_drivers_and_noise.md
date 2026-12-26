# Delays, events, drivers, and noise

This page makes laws read the past, change states at discrete events, follow inputs that switch in time, and take
noise in the convention of your field. Each section holds the values in an
[`Element`](../core_components/elements.md#element) and writes the laws in an
[`Interaction`](../core_components/interactions.md#interaction), whose laws read every state as a function of the time
`t`.

## Delays

Here a law reads a state as it was some time ago, as in a feedback that acts with a lag. `x(t=t - tau)`, written in
Sage, is the state `x` at `t - tau`. The Mackey and Glass model of blood cell
production feeds back the cell count of 17 days before through a [`DynamicLaw`](../core_components/laws.md#dynamiclaw).

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class MackeyGlass(Interaction):
    def __init__(self, label, *, target: Role, beta=0.2, gamma=0.1, n=10.0, tau=17.0):
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.gamma = gamma
        self.n = n
        self.tau = tau

    def _prepare(self, s):
        super()._prepare(s)
        x = s.target.x
        past = x(t=s.t - s.tau)
        self.laws_ = [DynamicLaw(target=x, rate=s.beta * past / (1 + past**s.n) - s.gamma * x)]


cells = System(
    elements=[Element('cells', values={'x': 0.5})],
    interactions=[MackeyGlass('feedback', target='cells')],
)
round(float(cells.prepare().simulate(horizon=300).get_values('cells.x')[-1]), 3)
```

The count is 1.004 at the day 300. With this delay the model is chaotic, so the value depends on the history before the
start.

- The delay is a constant or depends on the state.
- The solvers keep a history of dense output and step no further than the smallest delay, by the method of steps.
- Before the start, the history is the initial value.

## Events

Here a law changes states at the moment a condition is met, such as a ball that bounces off the floor. An event of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw), `{'when': guard, 'reset': ..., 'direction': ..., 'stop': ...}`, fires when
the guard crosses zero. The ball falls from the height 1 and keeps 0.8 of its speed `h'` at each impact.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def bouncing(s):
    h, g, e = s.target.h, 9.81, 0.8
    speed = h.diff(s.t)
    return [
        DynamicLaw(target=h.diff(s.t, 2), rate=-g),
        DynamicLaw(events={'impact': {'when': h, 'reset': {speed: -e * speed}, 'direction': -1}}),
    ]


fall = Interaction('fall', roles={'target': 'ball'}, laws=bouncing)
ball = System(elements=[Element('ball', values={'h': 1.0})], interactions=[fall])
trajectory = ball.prepare().simulate(horizon=3)
[round(event.time, 6) for event in trajectory.events]
```

The first impact comes at 0.451524, the time `sqrt(2 / 9.81)` of a fall from the height 1. The later impacts come at
1.173961, 1.751912, 2.214272, 2.58416, and 2.880071, closer together as the bounces shrink.

- The guard fires upward for `direction=1`, downward for `-1`, and either way for `0`.
- The solver locates the crossing on its interpolant to the precision of the root finder. It applies the reset to every
  named state at once, and restarts from there.
- A terminal event ends the run at the crossing.
- Every frame carries the events since the previous one. The trajectory keeps them all, with their times and the states
  before and after the reset.
- A guard that fires again right after its reset raises an error that names the chattering event.

## Drivers

Here a system follows an input that switches or bends in time, such as a step, a ramp, or measured data. `step`,
`ramp`, `pulse`, `pulse_train`, and `series` from `skcomplex.components.laws.utils` are inputs of the time `s.t`.
A first-order filter receives a unit step at the time 5.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import step
from skcomplex.systems import System


def respond(s):
    y = s.target.y
    return [DynamicLaw(target=y, rate=-s.target.k * y + step(s.t, 5.0))]


lowpass = Element('filter', values={'y': 0.0, 'k': 1.0})
system = System(
    elements=[lowpass],
    interactions=[Interaction('response', roles={'target': 'filter'}, laws=respond)],
)
filtered = system.prepare().simulate(horizon=np.arange(21) * 0.5)
round(float(filtered.get_values('filter.y')[-1]), 4)
```

The output is 0.9933 at the time 10, which is `1 - exp(-5)`, the response five time units after the step.

`series` interpolates data with `'linear'` or `'previous'` interpolation. The compiler finds the times where the inputs
jump or bend, including the periodic edges of pulse trains. The solvers stop at every one and evaluate the inputs on the
correct side of it, so a step response is exact to the solver tolerance.

## Noise conventions

Here a noise law is read in the convention of your field. A convention fixes where in a step the amplitude of the
noise is evaluated: at the start for Itô, at the midpoint for Stratonovich, and at the end for anti-Itô. A
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) with `noise_params={'convention': 'stratonovich'}` or `'anti-ito'` declares how it is
read. The example grows an asset at the rate 0.5 with a noise of amplitude `0.8 x`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import SDESolver
from skcomplex.systems import System


def grow(s):
    x = s.target.x
    return [
        DynamicLaw(target=x, rate=s.target.mu * x),
        DynamicLaw(target=x, noise=s.target.sigma * x, noise_params={'convention': 'stratonovich'}),
    ]


asset = Element('asset', values={'x': 1.0, 'mu': 0.5, 'sigma': 0.8})
growing = Interaction('growth', roles={'target': 'asset'}, laws=grow)
growth = System(elements=[asset], interactions=[growing], solver=SDESolver(method='milstein', dt=0.01), random_state=0)
round(float(growth.prepare().simulate(horizon=1).states[-1][0]), 3)
```

The asset is worth 4.235 after one time unit on this draw. The compiler adds the drift correction `α g ∂g/∂x`, with
`α = 1/2` for Stratonovich and `1` for anti-Itô. So every SDE [solver](../glossary.md#solver) integrates the equivalent
Itô equation.

- `SDESolver` has strong order 1/2.
- `SDESolver(method='milstein')`, in Platen's derivative-free form, has strong order 1 for diagonal noise.
- `SDESolver(method='heun')` averages the drift over every step.

## Shared and correlated noise

Here several states share one source of noise, or sources that move together, such as the prices of two related assets.
The key `process` of `noise_params` names the Wiener process a law draws. The interaction below takes two processes with
the correlation 0.8 as an argument.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import SDESolver
from skcomplex.systems import System
from skcomplex.types import Role, WienerProcess


class CorrelatedNoise(Interaction):
    def __init__(self, label, *, first: Role, second: Role, noise: WienerProcess):
        super().__init__(label)
        self.first = first
        self.second = second
        self.noise = noise

    def _prepare(self, s):
        super()._prepare(s)
        first, second = s.noise.dW[0], s.noise.dW[1]
        self.laws_ = [
            DynamicLaw(target=s.first.n, noise=1.0, noise_params={'process': first}),
            DynamicLaw(target=s.second.n, noise=1.0, noise_params={'process': second}),
        ]


processes = ('market', 2, [[1.0, 0.8], [0.8, 1.0]])
market = System(
    elements=[Element('a', values={'n': 0.0}), Element('b', values={'n': 0.0})],
    interactions=[CorrelatedNoise('drive', first='a', second='b', noise=processes)],
    solver=SDESolver(dt=1.0),
    random_state=0,
)
trajectory = market.prepare().simulate(horizon=np.arange(2001.0))
round(float(np.corrcoef(np.diff(trajectory.get_values('a.n')), np.diff(trajectory.get_values('b.n')))[0, 1]), 1)
```

The measured correlation of the increments is the 0.8 of the covariance.

- Without a process, every element and every group member takes its own independent process.
- Laws of one element, or of one member, that name the same label share one increment. So a reaction can drive every
  species it changes with one process.
- A tuple `(label, dimension, covariance)`, bound to an argument typed `WienerProcess` of `skcomplex.types`,
  declares processes whose increments over a step `h` have the covariance `h C`.
- Wiener processes are no element. An interaction takes them as an argument, and its noise laws name process `k`
  with `s.<argument>.dW[k]`, which every element, and every member of a group, can share.
- Interactions of one system that bind processes of one label share them and their correlations.
- The covariance is fixed when the system compiles. NumPy factors it once, so the steppers scale standard normal
  increments drawn from the run's random generator.

The Stratonovich and anti-Itô corrections of each law use the full diffusion matrix and the covariance. So a state that
several laws drive, and laws that share a process, are corrected exactly. Laws that share a process declare one
convention. Validation reports:

- laws of different conventions on one process,
- a Stratonovich or anti-Itô amplitude that reads a state another element drives through its process,
- a covariance that is not symmetric positive semidefinite,
- a handle `dW` used anywhere but as the process of a noise law.

## Conserved noise

Here thermal noise enters a field without changing its total, as in System B and active field theories.
`DynamicLaw(target=target, noise=value, noise_params={'conserved': True})` on a state of a field on a lattice adds the
divergence of a random flux, `div(value eta)`. The field is an [`Element`](../core_components/elements.md#element) on a
[`LatticeSpace`](../core_components/spaces.md#latticespace) of 16 by 16 sites.

```python
from sage.all__sagemath_symbolics import sqrt

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import SDESolver
from skcomplex.systems import System


def diffuse(s):
    rho, D, T = s.target.rho, 1.0, 0.1
    return [
        DynamicLaw(target=rho, rate=D * laplacian(rho)),
        DynamicLaw(target=rho, noise=sqrt(2 * T), noise_params={'conserved': True}),
    ]


gas = Element('gas', values={'rho': 1.0}, space=LatticeSpace((16, 16)))
diffusion = Interaction('diffusion', roles={'target': 'gas'}, laws=diffuse)
system = System(elements=[gas], interactions=[diffusion], solver=SDESolver(dt=0.01), random_state=0)
density = system.prepare().simulate(horizon=5).get_values('gas.rho')
round(float(density[-1].sum()), 6), bool(density[-1].std() > 0)
```

The block returns `(256.0, True)`. The density fluctuates, and its total stays at 256, one per site.

- Every link between neighbouring sites draws one Wiener process. Site `i` gains `value / h` times the increment of the
  link from its previous neighbour and loses the same amount on the link to its next one, along every dimension of
  spacing `h`.
- The total of the field then changes only by its rate laws, exactly to rounding.
- The links that leave a lattice through a zero-flux or fixed edge carry no process.
- The value is a number or an expression of constants, the same on every link, and the field uses finite differences
  on a square lattice.
- Validation reports a conserved noise law on any other state with the code `noise-unsupported`.

## Which solvers support what

This section matches a solver to the noise of a system. Solvers and backends declare the noise structures they draw.

- `'diagonal'` is one process per state.
- `'shared'` is a process that drives several states.
- `'correlated'` is Wiener processes `(label, dimension, covariance)` with a covariance.
- `'conserved'` is the link processes of conserved noise.

`SDESolver`, `SDESolver(method='heun')`, and the NumPy and Numba backends support all four.
`SDESolver(method='milstein')`, whose derivative-free correction holds for diagonal noise only, and `LammpsSolver`
support diagonal noise. Validation reports a system with shared, correlated, or conserved noise for them before
compiling it. The [solvers page](../../../components/solvers.md) lists their supported tags.

The solvers of SciPy, RK4, Euler-Maruyama, Milstein, and Heun integrate delays, events, and drivers. Velocity Verlet,
Gillespie, and map iteration reject delays and events, with an error that names the solvers to use.

## Systems of the gallery with delays and events

This section lists scripts of the gallery to start from. Each uses delays, events, drivers, or noise.

- Delays: the [Mackey-Glass][mackey-glass] and [Hutchinson][hutchinson] equations, and the [Kuramoto
  oscillators][kuramoto] with a delay `tau`.
- Events: the [integrate-and-fire][integrate-and-fire] and [Izhikevich][izhikevich] neurons, the [bouncing
  ball][bouncing-ball], [Newton's cradle][newtons-cradle], and the [circular billiard][circular-billiard].
- Drivers and noise: [stochastic resonance][stochastic-resonance] and a [Brownian particle near a
  wall][brownian-near-wall].
- Correlated or conserved noise: two assets driven by [correlated geometric Brownian
  motions][correlated-geometric-brownian-motion], and the conserved noise of [active System B][active-system-b] and of
  [Cahn-Hilliard][cahn-hilliard] with a `temperature`.
- Chemical Langevin equations: the [chemical Langevin network][chemical-langevin-network].

The bouncing ball needs only a few lines. The ball falls from the height 1, and every impact on the floor reverses its
velocity and scales it by `e = 0.8`.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def bounce(s):
    height = s.target.h
    velocity = height.diff(s.t)
    impact = DynamicLaw(events={'impact': {'when': height, 'reset': {velocity: -s.e * velocity}, 'direction': -1}})
    return [DynamicLaw(target=height.diff(s.t, 2), rate=-s.g), impact]


ball = Element('ball', values={'h': 1.0})
bouncing = Interaction('bouncing', roles={'target': 'ball'}, constants={'g': 9.81, 'e': 0.8}, laws=bounce)
len(System(elements=[ball], interactions=[bouncing]).prepare().simulate(horizon=3).events)
```

The trajectory records the impacts as events, 6 of them in 3 units of time.

[active-system-b]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/active_matter/plot_active_system_b.py
[bouncing-ball]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/mechanics/plot_bouncing_ball.py
[brownian-near-wall]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/soft_matter/plot_brownian_near_wall.py
[cahn-hilliard]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/pattern_formation/plot_cahn_hilliard.py
[chemical-langevin-network]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/kinetics/plot_chemical_langevin_network.py
[circular-billiard]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/mechanics/plot_circular_billiard.py
[correlated-geometric-brownian-motion]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/finance/plot_correlated_geometric_brownian_motion.py
[hutchinson]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_hutchinson.py
[integrate-and-fire]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/neuroscience/plot_integrate_and_fire.py
[izhikevich]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/neuroscience/plot_izhikevich.py
[kuramoto]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/synchronization/plot_kuramoto.py
[mackey-glass]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/physiology/plot_mackey_glass.py
[newtons-cradle]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/mechanics/plot_newtons_cradle.py
[stochastic-resonance]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/soft_matter/plot_stochastic_resonance.py
