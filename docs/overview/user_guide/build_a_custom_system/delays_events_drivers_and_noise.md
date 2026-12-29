# Delays, events, drivers, and noise

## Delays

A law can read a state as it was some time ago, as in a feedback that acts with a lag. `x(t=t - tau)`, written in
Sage, is the state `x` at the time $t - \tau$. The Mackey and Glass model of blood cell production feeds back the cell
count of 17 days before.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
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
        x = s.get_value(f'{self.target}.x')
        past = x(t=s.get_value('time') - s.get_value('tau'))
        self.laws_ = [
            DynamicLaw(
                target=x.diff(s.get_value('time')),
                rate=s.get_value('beta') * past / (1 + past ** s.get_value('n')) - s.get_value('gamma') * x,
            )
        ]


cells = System(
    components=[Element('cells', states={'x': 0.5}), MackeyGlass('feedback', target='cells')],
)
round(float(cells.prepare().simulate(horizon=300).get_values('cells.x')[-1]), 3)
```

The count is 1.004 on day 300. With this delay the model is chaotic, so the value depends on the history before the
start. Before the start the history is the initial value. The delay can be a constant or depend on the state, and the
solvers keep a dense history and step no further than the smallest delay, by the method of steps.

## Events

A law can change states at the moment a condition is met, such as a ball that bounces off the floor. An event of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw), `{'when': guard, 'reset': ..., 'direction': ..., 'stop': ...}`,
fires when the guard crosses zero. The ball falls from the height 1 and keeps the share `e` of its speed `h'` at each
impact.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def bounce(s):
    h = s.get_value('ball.h')
    speed = h.diff(s.get_value('time'))
    return [
        DynamicLaw(target=h.diff(s.get_value('time'), 2), rate=-s.get_value('g')),
        DynamicLaw(events={'impact': {'when': h, 'reset': {speed: -s.get_value('e') * speed}, 'direction': -1}}),
    ]


fall = Interaction('fall', constants={'g': 9.81, 'e': 0.8}, laws=bounce)
ball = System(components=[Element('ball', states={'h': 1.0}), fall])
trajectory = ball.prepare().simulate(horizon=3)
[round(event.time, 6) for event in trajectory.events]
```

The first impact comes at 0.451524, the time $\sqrt{2 / 9.81}$ of a fall from the height 1. The later impacts come at
1.173961, 1.751912, 2.214272, 2.58416, and 2.880071, closer together as the bounces shrink.

The guard fires upward for `direction=1`, downward for `-1`, and either way for `0`. The solver locates the crossing
on its interpolant, applies the reset to every named state at once, and restarts from there. An event with `'stop':
True` ends the run at the crossing. A guard that fires again right after its reset raises an error that names the
chattering event.

A reset can also set a state to a fixed value. In the leaky integrate-and-fire neuron of Lapicque the membrane voltage
$v$ charges towards the input $I$ with the time constant $\tau$, so $\tau v' = I - v$. When it reaches the threshold
1 the neuron spikes, and the voltage drops back to 0.

```python continuation
def fire(s):
    v = s.get_value('neuron.v')
    return [
        DynamicLaw(target=v.diff(s.get_value('time')), rate=(s.get_value('I') - v) / s.get_value('tau')),
        DynamicLaw(events={'spike': {'when': v - s.get_value('threshold'), 'reset': {v: 0.0}, 'direction': 1}}),
    ]


membrane = Interaction(
    'membrane',
    constants={'I': 1.5, 'tau': 10.0, 'threshold': 1.0},
    laws=fire,
)
neuron = System(components=[Element('neuron', states={'v': 0.0}), membrane])
spikes = neuron.prepare().simulate(horizon=50).events
[round(event.time, 3) for event in spikes], spikes[0].before.tolist(), spikes[0].after.tolist()
```

The neuron spikes at 10.986, 21.972, 32.958, and 43.945, every $\tau \ln \frac{I}{I - 1} = 10 \ln 3$. Every frame
carries the events since the previous one, and the trajectory keeps them all with their times and the states before
and after the reset, here a voltage of 1 before the first spike and 0 after it.

## Drivers

A system can follow an input that switches or bends in time, such as a step, a ramp, or measured data. `step`, `ramp`,
`pulse`, `pulse_train`, and `series` from `skcomplex.components.laws.utils` are inputs of the time
`s.get_value('time')`. Here a first-order filter receives a unit step at the time 5.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import step
from skcomplex.systems import System


def respond(s):
    y = s.get_value('filter.y')
    return [DynamicLaw(target=y.diff(s.get_value('time')), rate=-s.get_value('k') * y + step(s.get_value('time'), 5.0))]


response = Interaction('response', constants={'k': 1.0}, laws=respond)
system = System(components=[Element('filter', states={'y': 0.0}), response])
filtered = system.prepare().simulate(horizon=np.arange(21) * 0.5)
round(float(filtered.get_values('filter.y')[-1]), 4)
```

The output is 0.9933 at the time 10, which is $1 - e^{-5}$, the response five time units after the step.

`series` interpolates data with `'linear'` or `'previous'` interpolation. The compiler finds the times where the inputs
jump or bend, including the periodic edges of pulse trains. The solvers stop at every one and evaluate the inputs on the
correct side of it, so a step response is exact to the solver tolerance.

## Noise conventions

A noise law can be read in the convention of your field. A convention fixes where in a step the amplitude of the noise
is evaluated: at the start for Itô, at the midpoint for Stratonovich, and at the end for anti-Itô. A
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) with `noise_params={'convention': 'stratonovich'}` or
`'anti-ito'` declares how it is read.

The convention matters when the amplitude depends on the state. Ion channels that open and close at random make the
membrane voltage $v$ of a cell noisy in proportion to its distance from the reversal potential $E$, so
$dv = -v / \tau \, dt + \sigma (E - v) \, dW$. Here 10000 cells relax towards 0 under this noise.

```python continuation
from skcomplex.engine.solvers import SDESolver
from skcomplex.types import Role


class ChannelNoise(Interaction):
    def __init__(self, label, *, target: Role, tau=1.0, sigma=0.5, E=1.0, convention='stratonovich'):
        super().__init__(label)
        self.target = target
        self.tau = tau
        self.sigma = sigma
        self.E = E
        self.convention = convention

    def _prepare(self, s):
        super()._prepare(s)
        v = s.get_value(f'{self.target}.v')
        noise, convention = s.get_value('sigma') * (s.get_value('E') - v), {'convention': self.convention}
        self.laws_ = [
            DynamicLaw(
                target=v.diff(s.get_value('time')), rate=-v / s.get_value('tau'), noise=noise, noise_params=convention
            )
        ]


cells = Element('cells', states={'v': 0.0}, constants={'n_members': 10000})
tissue = System(
    components=[cells, ChannelNoise('channels', target='cells')],
    solver=SDESolver(method='milstein', dt=0.01),
    random_state=0,
)
means = []
for convention in ('stratonovich', 'ito'):
    run = tissue.set_params(channels__convention=convention).prepare().simulate(horizon=[0.0, 10.0])
    means.append(round(float(run.get_values('cells.v')[-1].mean()), 3))
means
```

The mean voltage settles at -0.146 when the noise is read as Stratonovich and at -0.003 when it is read as Itô. The
compiler adds the drift correction $\alpha g \, \partial g / \partial v$, with $\alpha = 1/2$ for Stratonovich and
$\alpha = 1$ for anti-Itô, so every SDE [solver](../glossary.md#solver) integrates the equivalent Itô equation. Here
the correction is $-\sigma^2 (E - v) / 2$, which moves the mean to $-\sigma^2 E / (2 / \tau - \sigma^2) = -1/7$, while
the Itô mean decays to 0.

The steppers differ in their order of convergence.

| Solver | Strong order |
| --- | --- |
| `SDESolver` | 1/2 |
| `SDESolver(method='milstein')` | 1 for diagonal noise, in the derivative-free form of Platen |
| `SDESolver(method='heun')` | 1/2, with the drift averaged over every step |

## Shared and correlated noise

Several states can share one source of noise, or take sources that move together, such as two beads that the same
turbulent flow pushes. The key `process` of `noise_params` names the Wiener process a law draws. A tuple
`(label, dimension, covariance)`, bound to an argument typed `WienerProcess` of `skcomplex.types`, declares processes
whose increments over a step $h$ have the covariance $h C$. A Wiener process is not an element. An interaction takes it
as an argument, and its noise laws name the process `k` with `s.<argument>.dW[k]`.

```python
import numpy as np
from sage.all__sagemath_symbolics import sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import SDESolver
from skcomplex.systems import System
from skcomplex.types import Role, WienerProcess


class SharedFlow(Interaction):
    def __init__(self, label, *, first: Role, second: Role, flow: WienerProcess, D=0.5):
        super().__init__(label)
        self.first = first
        self.second = second
        self.flow = flow
        self.D = D

    def _prepare(self, s):
        super()._prepare(s)
        first, second = s.get_value('flow').dW[0], s.get_value('flow').dW[1]
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.first}.x'), noise=sqrt(2 * s.get_value('D')), noise_params={'process': first}
            ),
            DynamicLaw(
                target=s.get_value(f'{self.second}.x'),
                noise=sqrt(2 * s.get_value('D')),
                noise_params={'process': second},
            ),
        ]


flow = ('flow', 2, [[1.0, 0.8], [0.8, 1.0]])
beads = System(
    components=[
        Element('left', states={'x': 0.0}),
        Element('right', states={'x': 0.0}),
        SharedFlow('fluid', first='left', second='right', flow=flow),
    ],
    solver=SDESolver(dt=1.0),
    random_state=0,
)
trajectory = beads.prepare().simulate(horizon=np.arange(2001.0))
left, right = np.diff(trajectory.get_values('left.x')), np.diff(trajectory.get_values('right.x'))
round(float(np.corrcoef(left, right)[0, 1]), 2), round(float(left.var()), 2)
```

The steps of the two beads correlate by 0.8, the correlation of the covariance, and their variance is 0.97, close to
$2 D h = 1$.

Without a process, every element and every group member takes its own independent process. Laws of one element, or
of one member, that name the same process share one increment, so a reaction can drive every species it changes with
one process. Interactions of one system that bind processes of one label share them and their correlations. The
covariance is fixed when the system compiles, and NumPy factors it once.

The Stratonovich and anti-Itô corrections use the full diffusion matrix and the covariance, so a state that several
laws drive, and laws that share a process, are corrected exactly. Laws that share a process declare one convention.
`prepare` rejects laws of different conventions on one process, a Stratonovich or anti-Itô amplitude that reads a
state another element drives through its process, a covariance that is not symmetric positive semidefinite, and a
handle `dW` used anywhere but as the process of a noise law.

## Conserved noise

Thermal noise can enter a field without changing its total, as in System B and in active field theories.
`DynamicLaw(target=rho, noise=value, noise_params={'conserved': True})` on a state of a field on a lattice adds the
divergence of a random flux, $\nabla \cdot (g \, \eta)$ for the amplitude $g$. Here a gas fills a
[`LatticeSpace`](../core_components/spaces.md#latticespace) of 16 by 16 sites.

```python
from sage.all__sagemath_symbolics import sqrt

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import SDESolver
from skcomplex.systems import System


def diffuse(s):
    rho = s.get_value('gas.rho')
    return [
        DynamicLaw(target=rho.diff(s.get_value('time')), rate=s.get_value('D') * laplacian(rho)),
        DynamicLaw(target=rho, noise=sqrt(2 * s.get_value('T')), noise_params={'conserved': True}),
    ]


gas = Element('gas', states={'rho': 1.0}, space=LatticeSpace((16, 16)))
diffusion = Interaction('diffusion', constants={'D': 1.0, 'T': 0.1}, laws=diffuse)
system = System(components=[gas, diffusion], solver=SDESolver(dt=0.01), random_state=0)
density = system.prepare().simulate(horizon=5).get_values('gas.rho')
round(float(density[-1].sum()), 6), bool(density[-1].std() > 0)
```

The density fluctuates from site to site, and its total stays at 256, one per site.

Every link between neighbouring sites draws one Wiener process. Site `i` gains $g / h$ times the increment of the link
from its previous neighbour and loses the same amount on the link to its next one, along every dimension of spacing
$h$. So the total changes only by the rate laws, exactly to rounding. Links that leave the lattice through a zero-flux
or fixed edge carry no process. The amplitude is a number or an expression of constants, the same on every link, and
the field uses finite differences on a square lattice. `prepare` reports a conserved noise law on any other state with
the code `noise-unsupported`.

## Which solvers support what

Solvers and backends declare the noise structures they draw.

| Structure | What it is |
| --- | --- |
| `'diagonal'` | One process per state |
| `'shared'` | A process that drives several states |
| `'correlated'` | Wiener processes `(label, dimension, covariance)` with a covariance |
| `'conserved'` | The link processes of conserved noise |

`SDESolver`, `SDESolver(method='heun')`, and the NumPy and Numba backends support all four.
`SDESolver(method='milstein')`, whose derivative-free correction holds for diagonal noise only, and `LammpsSolver`
support diagonal noise. `prepare` reports a system with shared, correlated, or conserved noise for them before
compiling it. The [solvers page](../../../components/solvers.md) lists their supported tags.

The solvers of SciPy, RK4, Euler-Maruyama, Milstein, and Heun integrate delays, events, and drivers. Velocity Verlet,
Gillespie, and map iteration reject delays and events, with an error that names the solvers to use.

## Systems of the gallery with delays and events

- Delays: the [Mackey-Glass][mackey-glass] and [Hutchinson][hutchinson] equations, and the [Kuramoto
  oscillators][kuramoto] with a delay `tau`.
- Events: the [integrate-and-fire][integrate-and-fire] and [Izhikevich][izhikevich] neurons, the [bouncing
  ball][bouncing-ball], [Newton's cradle][newtons-cradle], and the [circular billiard][circular-billiard].
- Drivers and noise: [stochastic resonance][stochastic-resonance] and a [Brownian particle near a
  wall][brownian-near-wall].
- Correlated or conserved noise: two assets driven by [correlated geometric Brownian
  motions][correlated-geometric-brownian-motion], and the conserved noise of [active System B+][active-system-b] and of
  [Cahn-Hilliard][cahn-hilliard] with a `temperature`.
- Chemical Langevin equations: the [chemical Langevin network][chemical-langevin-network].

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
