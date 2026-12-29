# Analyse a system

The hare and lynx model of the [build tutorial](build_a_custom_system/index.md) and its pelt records come first.
`applicable_analyses` finds the analyses that apply, and the equations, the fixed points, and the cycle of the model
follow, then the equations learned back from data. The second half covers analyses for other kinds of
[system](glossary.md#system), such as a [chaotic](glossary.md#chaos) flow, a lattice, a flock, or a network, each with a
small example of its own.

## How an analysis works

Every analysis is a function, as the metrics of scikit-learn are. It takes the source first, a system, a
[trajectory](glossary.md#trajectory), or plain arrays of measured data, then its options as keyword arguments, and
returns a frozen result whose fields hold what it measured. Below, `x` stands for the source, so
`distribution(x, kind='gini')` is the Gini coefficient of the values of `x`.

The running example is the predator and prey model with the rates that Carpenter (2018) estimated from the pelt records
of the Hudson's Bay Company, run for a hundred years from the records of 1900.

```python
from skcomplex.analysis import applicable_analyses
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Predation(Interaction):
    def __init__(self, label, *, prey: Role, predators: Role, r=0.55, a=0.028, b=0.024, d=0.80):
        super().__init__(label)
        self.prey = prey
        self.predators = predators
        self.r = r
        self.a = a
        self.b = b
        self.d = d

    def _prepare(self, s):
        super()._prepare(s)
        x, y = s.get_value(f'{self.prey}.x'), s.get_value(f'{self.predators}.x')
        self.laws_ = [
            DynamicLaw(target=x.diff(s.get_value('time')), rate=s.get_value('r') * x - s.get_value('a') * x * y),
            DynamicLaw(target=y.diff(s.get_value('time')), rate=s.get_value('b') * x * y - s.get_value('d') * y),
        ]


system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Predation('predation', prey='prey', predators='predators'),
    ],
)
trajectory = system.prepare().simulate(horizon=100)
found = applicable_analyses(trajectory)
found.kinds, found.readings['series'], len(found.analyses['series']) > 10
```

[applicable_analyses][skcomplex.analysis.applicable_analyses] reads the [kinds of data](glossary.md#kind-of-data) a
source holds and lists the analyses that apply to each. The trajectory holds one kind, `series`, read as "a series of
values, or the columns of an array as series", and many analyses apply under it, such as `spectrum`, `recurrence`, and
`entropy`. The analyses of the equations, such as `symbolic`, `stability`, and `lyapunov`, take the system itself. They
check its [tags](glossary.md#tag) first, so they refuse a system they cannot read.

```python continuation
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import TagError


def get_events(s):
    x, y = s.get_value('hares.x'), s.get_value('lynx.x')
    births, hunting = DynamicLaw(jumps={'jump': {'frequency': 0.55 * x, 'change': {x: +1}}}), DynamicLaw(
        jumps={'jump': {'frequency': 0.028 * x * y, 'change': {x: -1}}}
    )
    feeding, deaths = DynamicLaw(jumps={'jump': {'frequency': 0.024 * x * y, 'change': {y: +1}}}), DynamicLaw(
        jumps={'jump': {'frequency': 0.80 * y, 'change': {y: -1}}}
    )
    return [births, hunting, feeding, deaths]


jumps = System(
    components=[
        Element('hares', states={'x': 30}),
        Element('lynx', states={'x': 4}),
        Interaction('events', laws=get_events),
    ],
)
try:
    lyapunov(jumps, kind_params={'until': 20})
except TagError as error:
    message = str(error)
message
```

The same model as random events, as the tutorial [Simulate](simulate.md#random-runs) runs it, is
[stochastic](glossary.md#stochastic). The message says that `lyapunov` needs the randomness `deterministic`, but the
system has the randomness `stochastic`. A [Lyapunov exponent](glossary.md#lyapunov-exponent) measures how fast nearby
paths separate, which is defined for a [deterministic](glossary.md#deterministic) flow. The fix is the deterministic
model, or an analysis of the series of a random run.

## The equations

[symbolic][skcomplex.analysis.symbolic] reads the equations a system stands for. It works on the symbolic
[laws](glossary.md#law), so it needs no run.

```python continuation
from skcomplex.analysis import symbolic

symbolic(system).equations
```

The result holds one equation per [state](glossary.md#state), as Sage relations. The prey change at the rate
$r_{predation} x_{prey} - a_{predation} x_{prey} x_{predators}$, and the predators at
$b_{predation} x_{prey} x_{predators} - d_{predation} x_{predators}$. These are the equations of Lotka and Volterra,
with each constant named after the component that holds it.

The kind `'solve'` solves the equations exactly where a closed form exists. The Lotka and Volterra equations have none,
so a harmonic oscillator shows it, a particle on a spring whose acceleration is $-4 x$.

```python continuation
from skcomplex.analysis import symbolic
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import System


def trap(s):
    return [DynamicLaw(target=s.get_value('p.x').diff(s.get_value('time'), 2), rate=-4.0 * s.get_value('p.x'))]


oscillator = System(
    components=[Element('p', states={'x': [1.0]}), Interaction('trap', laws=trap)],
    space=ContinuousSpace(n_dim=1),
)
equation = symbolic(oscillator).equations['p.x[0]']
equation, symbolic(oscillator, kind='solve', kind_params={'use_initial_state': True}).solutions['p.x[0]']
```

The equation is $x_{p,0}''(t) = -4 x_{p,0}(t)$, and its solution from the initial position 1 is $x_{p,0}(t) = \cos 2t$.
The default kind, `'equations'`, returns the equations as Sage relations. The kind `'solve'` solves an ODE system
exactly where Maxima can, with `desolve` for one equation and `desolve_system` for linear systems with constant
coefficients. With `kind_params={'use_initial_state': True}` the initial state of the system gives the initial
conditions at $t = 0$, and without it the solution keeps its integration constants.

## Fixed points and stability

A [fixed point](glossary.md#fixed-point) is a state where every rate is zero, so a system that starts there stays there.
Its stability says whether nearby states move toward it, away from it, or around it.
[stability][skcomplex.analysis.stability] finds the fixed points of the symbolic equations and classifies them.

```python continuation
from skcomplex.analysis import stability

fixed = stability(system)
fixed.fixed_points, fixed.classifications, [values.round(3).tolist() for values in fixed.eigenvalues]
```

The model has two fixed points. At zero hares and zero lynx it is a saddle. The eigenvalues of its
[Jacobian](glossary.md#jacobian), the matrix of the derivatives of the rates, are 0.55 and -0.8, so a few hares grow
away from it, while a few lynx alone die out. At $d / b$ hares and $r / a$ lynx, 33.3 and 19.6 thousand with the fitted
rates, it is a centre. Its eigenvalues $\pm 0.663i$ have no real part, so the populations circle it and neither grow nor
shrink on average.

The imaginary part 0.663 is an angular frequency. Small cycles around the centre last $2\pi / 0.663$, about 9.5 years.
The result also holds the Jacobian, the nullclines, where one rate is zero, and the divergence of the vector field. The
fixed points come sorted by their values, so the order is the same in every run. `stability` returns only the real fixed
points. Points given through `points` are analysed as given.

A plain equation needs one element and one law. The normal form $\frac{dm}{dt} = a m - b m^3$ of a pitchfork bifurcation
is such a system.

```python continuation
from skcomplex.analysis import stability

bifurcation = Interaction(
    'bifurcation',
    constants={'a': 1.0, 'b': 1.0},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('state.m').diff(s.get_value('time')),
            rate=s.get_value('a') * s.get_value('state.m') - s.get_value('b') * s.get_value('state.m') ** 3,
        )
    ],
)
pitchfork = System(components=[Element('state', states={'m': 0.1}), bifurcation])
normal = stability(pitchfork)
[str(point['state.m']) for point in normal.fixed_points], normal.classifications
```

The origin is unstable and the two branches $\pm\sqrt{a / b}$ are stable, as for the magnetisation of a magnet below its
critical temperature.

A state that the rates read only through periodic functions, such as a phase, has its fixed points listed over one
period. A state is periodic when its declaration gives a period, or when every rate is unchanged by a shift of $2\pi$.
The [Adler
equation](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/nonlinear_oscillators/plot_adler_equation.py)
$\frac{d\varphi}{dt} = \Delta\omega + \varepsilon \sin\varphi$ gives the phase difference of an oscillator and its
drive. Sage solves $\Delta\omega + \varepsilon \sin\varphi = 0$ for its principal branch alone, and `stability` adds the
other branch of the period.

```python continuation
from sage.all__sagemath_symbolics import sin

from skcomplex.analysis import stability

locking = Interaction(
    'locking',
    constants={'detuning': 0.5, 'epsilon': 1.0},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('difference.phi').diff(s.get_value('time')),
            rate=s.get_value('detuning') + s.get_value('epsilon') * sin(s.get_value('difference.phi')),
        )
    ],
)
locked = stability(System(components=[Element('difference', states={'phi': 0.0}), locking]))
[str(point['difference.phi']) for point in locked.fixed_points], locked.classifications
```

The phase difference locks at $\pi + \arcsin(\Delta\omega / \varepsilon)$, $7\pi / 6$ here, a stable node, while
$-\arcsin(\Delta\omega / \varepsilon)$ is unstable. Points that differ by whole periods are reported once. When
$|\Delta\omega| > \varepsilon$ there is no fixed point, and the phases drift.

A group on a fixed network is written out one equation per member, with every sum, mean, or count over the neighbours
written out too, so the Jacobian holds the coupling. A point gives a group state by its name, with one value per member.
Four [tipping
elements](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/climate/plot_tipping_cascade_network.py)
on a path, the first forced past its fold, sit at a stable state close to a fold.

```python continuation
from skcomplex.types import PerMember
import networkx as nx
import numpy as np

from skcomplex.analysis import stability
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace


def get_folds(s):
    x = s.get_value('elements.x')
    push = neighbors(s.get_value('d') * (s.get_value('elements.other').x + 1))
    return [DynamicLaw(target=x.diff(s.get_value('time')), rate=x - x**3 + (4 / 27) ** 0.5 * s.get_value('c') + push)]


tipping = Interaction(
    'tipping',
    constants={'c': PerMember('elements', [1.2, 0.0, 0.0, 0.0]), 'd': 0.17},
    laws=get_folds,
)
elements = Element('elements', states={'x': -1.0}, space=NetworkSpace(nx.path_graph(4)))
cascade = System(components=[elements, tipping])
near_fold = stability(cascade, kind_params={'points': [{'elements.x': [1.199, -0.633, -0.967, -0.997]}]})
near_fold.classifications, np.sort(near_fold.eigenvalues[0].real).round(3).tolist()
```

The Jacobian is $\mathrm{diag}(1 - 3 x_i^2) + d A$, with $A$ the adjacency of the path. Its largest eigenvalue, -0.175,
is close to zero, so a little more forcing would tip the cascade. A maximum or minimum over the neighbours has no
explicit sum, and `stability` raises an `AnalysisError` that names it.

## Chaos and long-term behaviour

The Lyapunov exponents measure how fast two nearby paths separate. A positive exponent means chaos, a negative one
contraction, and zero a direction along which paths neither separate nor approach.

```python continuation
lyapunov(system, kind_params={'until': 200}).exponents.round(2).tolist()
```

Both exponents of the pelt model are zero to two decimals, 0.0 and -0.0, as for every closed orbit: the cycles neither
attract nor repel. `lyapunov` integrates the tangent dynamics, compiled with Numba. A chaotic flow and a map that
doubles its period show the other readings.

```python continuation
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.experiments import orbit_diagram


def get_convection(s):
    x, y, z = s.get_value('lorenz.x'), s.get_value('lorenz.y'), s.get_value('lorenz.z')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=10 * (y - x)),
        DynamicLaw(target=y.diff(s.get_value('time')), rate=x * (28 - z) - y),
        DynamicLaw(target=z.diff(s.get_value('time')), rate=x * y - 8 / 3 * z),
    ]


lorenz = System(
    components=[
        Element('lorenz', states={'x': 1.0, 'y': 1.0, 'z': 1.0}),
        Interaction('flow', laws=get_convection),
    ],
)
exponents = lyapunov(lorenz, kind_params={'until': 200}).exponents.round(2).tolist()
growth = Interaction(
    'logistic',
    constants={'r': 3.7},
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('map.x'), update=s.get_value('r') * s.get_value('map.x') * (1 - s.get_value('map.x'))
        )
    ],
)
logistic_map = System(components=[Element('map', states={'x': 0.3}), growth])
periods = orbit_diagram(logistic_map, 'logistic.r', [2.9, 3.2, 3.5], 'map.x', transient=500, keep=32).periods
exponents, periods.tolist()
```

The Lorenz system has the exponents 0.91, -0.01, and -14.57. The positive one makes it chaotic, and the second is zero
up to the error of a finite run. The logistic map $x \mapsto r x (1 - x)$ settles on a cycle of period 1, 2, and 4 at
$r$ of 2.9, 3.2, and 3.5, the start of its cascade of period doublings. The experiments `orbit_diagram` and
`basin_stability` run a system over constants or initial conditions, as the tutorial [Run
experiments](run_experiments.md) shows.

### Rotation numbers

`rotation_number` gives the mean frequency of a phase, the slope of the unwrapped phase against time, and its winding
number, the turns per unit time or per iteration. The sine circle map
$\theta \mapsto \theta + \Omega - \frac{K}{2\pi} \sin 2\pi\theta \pmod 1$ locks its winding number to rational values
over intervals of $\Omega$, the Arnold tongues.

```python continuation
from sage.all__sagemath_symbolics import pi

from skcomplex.analysis import rotation_number
from skcomplex.components.laws.utils import mod


def turn(s):
    theta = s.get_value('map.theta')
    return [
        DynamicLaw(
            target=theta,
            update=mod(theta + s.get_value('Omega') - s.get_value('K') / (2 * pi) * sin(2 * pi * theta), 1),
        )
    ]


rotation = Interaction('rotation', constants={'Omega': 0.25, 'K': 0.9}, laws=turn)
circle_map = System(components=[Element('map', states={'theta': 0.1}), rotation])
windings = []
for Omega in (0.1, 0.3, 0.5):
    circle = circle_map.set_params(rotation__Omega=Omega).prepare().simulate(horizon=1000)
    settings = {'period': 1.0, 'expected_step': Omega}
    windings.append(rotation_number(circle, variables=['map.theta'], kind_params=settings).winding_numbers[0])
np.round(windings, 3).tolist()
```

The map locks at the winding numbers 0 and 1/2 for $\Omega$ of 0.1 and 0.5, and winds 0.276 turns per iteration for
$\Omega$ of 0.3, between those two tongues. The angle wraps around the period 1, which `period` gives, and
`expected_step` tells the unwrapping that the map turns by about $\Omega$ per iteration. The kind `'phase'` reads the
period of a phase state from the state itself, $2\pi$ for the phases of a Kuramoto population, one frequency per
oscillator. The kind `'plane'` measures the angle of a pair $(x, v)$, such as a state and its derivative, around its
mean, clockwise, so an oscillator turning in its phase plane has a positive frequency.

### Master stability function

Identical systems coupled on a network synchronise when the synchronised orbit is stable against differences
between the copies. The master stability function of Pecora and Carroll (1998), the kind `'master-stability'` of
`lyapunov`, gives the largest exponent of those differences for every value $\alpha$ of the coupling strength times an
eigenvalue of the Laplacian of the network. Here Rössler flows are coupled through `x` on a ring of six.

```python continuation
def get_band(s):
    x, y, z = s.get_value('rossler.x'), s.get_value('rossler.y'), s.get_value('rossler.z')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=-y - z),
        DynamicLaw(target=y.diff(s.get_value('time')), rate=x + 0.2 * y),
        DynamicLaw(target=z.diff(s.get_value('time')), rate=0.2 + z * (x - 5.7)),
    ]


rossler = System(
    components=[
        Element('rossler', states={'x': 1.0, 'y': 1.0, 'z': 1.0}),
        Interaction('flow', laws=get_band),
    ],
)
alphas = 0.4 * nx.laplacian_spectrum(nx.cycle_graph(6))[1:]
settings = {'coupling': ['rossler.x'], 'alphas': alphas, 'until': 200, 'transient': 20}
master = lyapunov(rossler, kind='master-stability', kind_params=settings)
master.alphas.round(1).tolist(), bool((master.exponents < 0).all())
```

All five nonzero eigenvalues of the ring, times the coupling 0.4, fall where the function is negative, so the ring
synchronises. The function of the Rössler flow is negative only on a bounded interval of $\alpha$, so a much stronger
coupling desynchronises the ring again. Exponents near zero need long runs, since their error falls as one over the
square root of `until`.

## Sections

A section reduces a flow to a map by keeping the states at chosen moments. A [Poincaré section](glossary.md#section)
keeps the moments when a state crosses a value in a direction, here the hares crossing the 33.33 thousand of the centre.

```python continuation
from skcomplex.analysis import section

crossings = section(system, kind='poincare', kind_params={'state': 'prey.x', 'value': 33.33, 'until': 100})
gaps = crossings.times[1:] - crossings.times[:-1]
crossings.states.round(2)[0].tolist(), gaps.round(2)[:3].tolist()
```

Every crossing falls on the same point, 33.33 thousand hares and 3.96 thousand lynx, so the orbit is closed. The time
between crossings is the period of the cycle, 10.57 years, longer than the 9.5 years of small cycles because this cycle
is large. A stroboscopic section samples a periodically forced system once per period of the force, as for the Duffing
oscillator $x'' = -0.3 x' + x - x^3 + 0.5 \cos 1.2t$, a spring with a cubic force driven at the angular frequency 1.2.

```python continuation
import math

import numpy as np
from sage.all__sagemath_symbolics import cos

from skcomplex.analysis import section


def get_spring(s):
    x, t = s.get_value('duffing.x'), s.get_value('time')
    return [
        DynamicLaw(
            target=x.diff(t, 2),
            rate=-s.get_value('delta') * x.diff(t)
            - s.get_value('alpha') * x
            - s.get_value('beta') * x**3
            + s.get_value('gamma') * cos(s.get_value('omega') * t),
        )
    ]


constants = {'delta': 0.3, 'alpha': -1.0, 'beta': 1.0, 'gamma': 0.5, 'omega': 1.2}
duffing = System(
    components=[
        Element('duffing', states={'x': 1.0, "x'": 0.0}),
        Interaction('spring', constants=constants, laws=get_spring),
    ],
)
points = section(duffing, kind='stroboscopic', kind_params={'period': 2 * math.pi / 1.2, 'n_points': 200})
len(np.unique(np.round(points.states, 4), axis=0))
```

The 200 sampled states are all distinct, so the forced oscillator does not settle on a periodic orbit.
`section(x, kind='poincare')` finds the crossings like an event, and `section(x, kind='stroboscopic')` samples once
per period.

## Series of a run and of the records

The series analyses read the columns of a trajectory or of an array of data alike, so the model and the records
answer the same question. Here the question is the length of the cycle.

```python continuation
import numpy as np

from skcomplex.analysis import spectrum

hares = np.array(
    [30.0, 47.2, 70.2, 77.4, 36.3, 20.6, 18.1, 21.4, 22.0, 25.4, 27.1]
    + [40.3, 57.0, 76.6, 52.3, 19.5, 11.2, 7.6, 14.6, 16.2, 24.7]
)
lynx = np.array(
    [4.0, 6.1, 9.8, 35.2, 59.4, 41.7, 19.0, 13.0, 8.3, 9.1, 7.4]
    + [8.0, 12.3, 19.5, 45.7, 51.1, 29.7, 15.8, 9.7, 10.1, 8.6]
)
records = np.column_stack([hares, lynx])
model = spectrum(system.prepare().simulate(horizon=np.arange(2001) * 0.1), kind_params={'dt': 0.1})
data = spectrum(records, kind_params={'dt': 1.0})
[round(float(1 / result.frequencies[result.power[0].argmax()]), 2) for result in (model, data)]
```

The records are the pelts of 1900 to 1920, in thousands, from the source that [Simulate](simulate.md#the-first-run)
gives.

`spectrum` returns the power spectral density of every series, the share of its variance at each frequency, by Welch's
method. Its `dt` is the time between samples. The period of the strongest frequency is 10.24 years for the model and
10.5 years for the records. Both are coarse, because a spectrum resolves frequencies no finer than one over the length
of the series, which is twenty years for the records.

Two more series analyses describe the shape of the cycle.

```python continuation fixture:extra_analysis
from skcomplex.analysis import embedding, entropy, recurrence

prey = system.prepare().simulate(horizon=np.arange(1001) * 0.1).get_values('prey.x')
delayed = embedding(prey)
order = entropy(prey, kind='permutation', kind_params={'dimension': 4}).entropy
delayed.delay, delayed.dimension, round(recurrence(delayed.points).determinism, 2), order.round(2).tolist()
```

`embedding` rebuilds a cycle from one series by delay coordinates, the value now and the values some samples back, and
chooses the delay of 3 samples and the dimension 2. `recurrence` finds the pairs of times at which the rebuilt states
lie close. Its determinism, the share of [recurrences](glossary.md#recurrence) that form diagonal lines, is 0.99, close
to 1 for a periodic series. `entropy(x, kind='permutation')` counts the orders of four consecutive values. Its
normalized value, 0.28, is low, because a smooth cycle repeats few orders, while noise would give a value near 1.

[signatures][skcomplex.analysis.signatures] computes one default analysis per kind of data of a trajectory, with
its curves, axis labels, title, and measured values. The gallery draws it for every example that names no analysis of
its own.

```python continuation fixture:extra_analysis
from skcomplex.analysis import signatures

[(item.kind.value, item.title, item.xscale, list(item.values)) for item in signatures(trajectory).signatures]
```

The model has one signature, the power spectrum on a logarithmic axis, with the autocorrelation time of `prey.x`, the
lag at which the series stops resembling itself. Each kind of data has its own signature.

| Kind of data | Signature |
| --- | --- |
| Series | The power spectrum and the autocorrelation time, or the return map of a map |
| [Jump](glossary.md#jump) paths | The waiting times and the dispersion index |
| Fields | The structure factor of the last [frame](glossary.md#frame), with its correlation length or peak wavelength |
| Moving [agents](glossary.md#agent) | The polar and milling orders, or else their nearest-neighbour distances |
| Networks | The degree distribution |

## Equations learned from data

A [surrogate](glossary.md#surrogate) is a system learned from data, which runs, forecasts, and is analysed like a system
written by hand. Learning one is an experiment, [`identify`][skcomplex.experiments.identify] of `skcomplex.experiments`,
which fits the data and scores the fit, as `cross_validate` of scikit-learn fits an estimator and scores it. Its method
`'sindy'`, the sparse identification of nonlinear dynamics, fits the rates of every variable as a sparse sum of
candidate terms, here the monomials of the hares and the lynx up to degree 2.

```python continuation fixture:extra_analysis fixture:extra_learning
from skcomplex.experiments import identify

learned = identify(trajectory, method_params={'threshold': 0.01}, variables=['prey.x', 'predators.x'])
learned['features'], learned['coefficients'].round(3).tolist()
```

The features are `1`, `prey_x`, `predators_x`, `prey_x^2`, `prey_x predators_x`, and `predators_x^2`. The coefficients
of the hares are 0.549 for `prey_x` and -0.028 for the product, and those of the lynx are -0.798 for `predators_x`
and 0.024 for the product. The fit recovers the four rates of the model, and every other term is zero. The yearly
records are short and noisy, so the same fit is rougher.

```python continuation fixture:extra_analysis fixture:extra_learning
pelts = {'hares': (np.arange(21.0), hares), 'lynx': (np.arange(21.0), lynx)}
rough = identify(pelts, method_params={'threshold': 0.005})
rough['coefficients'].round(3).tolist(), round(rough['score_r2'], 2)
```

On the records the hares grow at 0.434 and are eaten at -0.019 per lynx, and the lynx die at -1.734 and gain 0.016 per
hare. The signs match the model, but the fit adds constant terms, 1.662 and 1.187, a square of the lynx, and terms of
the other population, and its rates explain only 38% of the variance of the rates of the last years, held out of the
fit. Twenty yearly points cannot pin down six terms per variable. The tutorial on
[calibration](glossary.md#calibration) fits the model itself to the records instead.

Two more methods learn other forms. A decaying spiral shows them, since it is linear.

```python fixture:extra_learning
import numpy as np

from skcomplex.experiments import identify

times = np.arange(1000) * 0.01
spiral = np.exp(-0.1 * times)[:, None] * np.column_stack([np.cos(times), np.sin(times)])
series = {'x': (times, spiral[:, 0]), 'y': (times, spiral[:, 1])}
decomposition = identify(series, method='dmd')
surrogate_run = decomposition['system'].prepare().simulate(horizon=np.arange(11) * 0.1)
sparse = identify(series, method_params={'degree': 1, 'threshold': 0.05})
echo = identify(series, method='reservoir')
forecast = echo['system'].prepare().simulate(horizon=50)
(
    np.sort(decomposition['eigenvalues'].imag).round(3).tolist(),
    len(surrogate_run.times),
    sparse['coefficients'].round(2).tolist(),
    echo['system'].prepare().form_,
    len(forecast.times),
)
```

The decomposition finds the frequencies -1.0 and 1.0 of the spiral, and its system runs for 11 frames. Sparse
identification finds $\frac{dx}{dt} = -0.1 x - y$ and $\frac{dy}{dt} = x - 0.1 y$. The reservoir prepares as a discrete
map, since its law is an update, and its run from the end of the spiral forecasts 50 samples of both variables after the
first frame.

A map, such as the logistic map, has no rates. With `discrete`, the method `'sindy'` fits the next sample of every
variable as a sparse sum of monomials of the current one.

```python continuation fixture:extra_learning
logistic = [0.3]
for _ in range(299):
    logistic.append(3.7 * logistic[-1] * (1 - logistic[-1]))
fitted_map = identify({'x': (list(range(300)), logistic)}, method_params={'discrete': True})
iterates = fitted_map['system'].prepare().simulate(horizon=3).get_values('surrogate.x')
fitted_map['coefficients'][0, 1:].round(3).tolist(), fitted_map['system'].prepare().form_, iterates.round(4).tolist()
```

The fit finds the map $x_{t+1} = 3.7 x_t - 3.7 x_t^2$, with no constant term, its system prepares as a discrete map, and
its run repeats the iterates 0.3, 0.777, 0.6411, and 0.8513.

`identify` takes the [data](glossary.md#data) of one run, such as a trajectory or a dict of `name: (times, values)`, or
a list of them for several runs, and the arguments of its method in `method_params`. The step between samples is that of
their times, which must be even, and uneven times raise a `ValidationError`. It returns a dict, as `cross_validate`
does.

| Entry | What it holds |
| --- | --- |
| `system` | A `System` of one surrogate [element](glossary.md#element) and the interaction that holds its laws |
| `labels` | The variables or observables the states hold |
| `states` | The names of the states of the element |
| `score_<name>` | The score of every metric of `scoring` on the one-step predictions of the end of every run held out by `validation` |

`system.prepare().simulate(...)` runs the surrogate like a hand-written system, and start data in `prepare` start it
elsewhere. Its states are named such as `prey_x`, and the default metrics are `r2`, `rmse`, and `mae`. Each method adds
entries of its own.

`'dmd'` fits dynamic mode decomposition with PyDMD. It adds the continuous eigenvalues $\ln(\mu) / \Delta t$ in
`eigenvalues`, the modes, their amplitudes, and a system whose matrix rate law $\frac{dg}{dt} = L g$ flows in continuous
time. A scikit-learn transformer passed as `dictionary`, such as `PolynomialFeatures(2)`, lifts the variables to
[observables](glossary.md#observable) first, which is extended DMD. With `inputs`, the names of the variables that are
control inputs, it fits dynamic mode decomposition with control, $g(t + \Delta t) = A g(t) + B u(t)$, with the `DMDc` of
PyDMD. It then adds `operator` and `input_matrix`, and its system takes every input as a constant whose allowed values
are its range in the samples, which drive data of `simulate` set. The gallery script of [Koopman model predictive
control](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/engineering/control/plot_koopman_model_predictive_control.py)
uses these matrices to predict.

`'sindy'` fits sparse identification of nonlinear dynamics with PySINDy. It adds the monomials of the variables in
`features`, their coefficients in `coefficients`, and a system with one symbolic rate law per variable. With `discrete`
it fits a map with the `DiscreteSINDy` of PySINDy, and its system holds one update law per variable that steps once per
sample. `threshold` drops every coefficient below it in absolute value, so the default 0.1 drops terms of 0.1, such as
the damping of the examples of Brunton et al. (2016), and a smaller threshold keeps them.

`'reservoir'` fits a next-generation reservoir or an echo state network from ReservoirPy, with a ridge readout of the
increments over one sample. It works on standardized variables unless `standardize` is false, and adds the fitted `node`
and `readout`. Its system is an update law that steps once per sample, holds the memory of the reservoir as states, and
starts at the last sample. So a run of `system` is the autonomous forecast.

## Kinds of data

Every analysis consumes one kind of data, never a system or a field of science: a series, a jump path, a field, agent
snapshots, a network, or an [ensemble](glossary.md#ensemble) of runs. The pelt model holds series alone, and a lattice
of spins shows another kind. In the Ising model each spin is up or down, its energy falls when it agrees with its
neighbours, and random flips sample its states at a given temperature.

```python
import numpy as np

from skcomplex.analysis import applicable_analyses, spectrum
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System

alignment = Interaction(
    'alignment',
    laws=lambda s: [
        StaticLaw(
            objective=-s.get_value('spins.spin') * neighbors(s.get_value('spins.other').spin),
            over=s.get_value('spins.spin'),
        )
    ],
)
start = np.random.default_rng(0).choice([-1.0, 1.0], 32 * 32)
ising = System(
    components=[Element('spins', states={'spin': start}, space=LatticeSpace((32, 32))), alignment],
    solver=MetropolisSolver(temperature=2.0, moves={'spins.spin': 'flip'}),
    random_state=0,
)
spins = ising.prepare().simulate(horizon=20)
wavenumbers = spectrum(spins, kind='structure-factor').wavenumbers[:3].round(3).tolist()
discovery = applicable_analyses(np.zeros((16, 16)))
applicable_analyses(spins).kinds, wavenumbers, discovery.kinds
```

The Ising lattice holds a `field`, and its structure factor starts at the wavenumbers 0.196, 0.393, and 0.589, steps of
$2\pi / 32$. A square array is read both ways, as one grid, a `field`, and as columns, `series`. The same `spectrum`
serves an Ising lattice and a reaction-diffusion field, and the same `events(x, kind='excursions')` serves a sandpile
and an earthquake system. Every analysis takes plain arrays or graphs, so it works on measured data as well.

An analysis given a trajectory extracts its kind of data itself, such as the named series of states, reporters, or
observables, the jump path of a discrete state, the frames of a lattice, the agents of a [group](glossary.md#group),
with their positions unwrapped across periodic sides, or the network of every frame.

An ensemble of runs is one row per run and one column per common time, as `ExperimentResult.get_ensemble` returns it.

## Distributions and events

Heavy tails, where large values are far more frequent than under a normal law, and series that come in bursts call for
their own measures.

```python fixture:extra_analysis
import numpy as np

from skcomplex.analysis import distribution, events, fit_law

samples = (1 - np.random.default_rng(0).random(5000)) ** (-1 / 1.5)
fit = fit_law(samples, kind='power', kind_params={'n_resamples': 20}, random_state=0)
gini = distribution(samples, kind='gini').gini
round(fit.exponent, 2), fit.p_value, round(gini, 2), events([0, 2, 3, 0, 0, 1, 0]).sizes.tolist()
```

The samples follow a power law of density exponent 2.5, which the fit recovers, with a bootstrap p-value of 0.7, so the
power law is not rejected. Their Gini coefficient, 0.48, measures inequality between 0 for equal values and 1 for one
value holding everything. The series `0, 2, 3, 0, 0, 1, 0` holds two bursts, of sizes 5 and 1.

`distribution` describes heavy tails by its `kind`, a `'histogram'` with logarithmic bins, the `'ccdf'`, the Hill
`'tail-index'`, and the `'gini'` coefficient. `events` turns series into avalanches or bursts, with sizes, durations,
and waiting times. `fit_law(x, kind='power')` adapts the `powerlaw` library. It chooses the lower cutoff by the
Kolmogorov-Smirnov criterion of Clauset, Shalizi, and Newman, accepts an upper cutoff, uses the exact discrete
[likelihood](glossary.md#likelihood) for integers, and gives a bootstrap p-value. It compares the power law with the
exponential, log-normal, stretched exponential, and truncated power-law tails of `compare_with`.

## Time series and information

The memory, the diffusion, the entropy, and the flow of information of series each have a measure.

```python fixture:extra_analysis
import numpy as np

from skcomplex.analysis import entropy, information, scaling

noise = np.random.default_rng(1).standard_normal(20_000)
exponents = scaling(np.column_stack([noise, np.cumsum(noise)])).exponent.round(2).tolist()
periodic = [0, 0, 1, 1] * 200
rates = [
    entropy(periodic, kind=kind, kind_params={'dimension': 4}).entropy.round(3).tolist() for kind in ('rate', 'excess')
]
driver = np.random.default_rng(2).integers(0, 2, 5000)
transfer = information(np.column_stack([driver, np.roll(driver, 1)]), kind='transfer')
exponents, rates, round(transfer.information[0, 1], 2)
```

Detrended fluctuation analysis gives 0.52 for white noise and 1.52 for its sum, a random walk, close to the exact 0.5
and 1.5. The periodic series has the entropy rate 0 and the excess entropy 2 bits, the information needed to know its
phase. The second series copies the first with a lag of one, so 1.0 bit flows from the first to the second.

`correlation`, `spectrum`, `displacement`, `scaling`, and `rolling` describe memory and diffusion. The mean squared
displacement of `displacement` comes from an FFT over all lags of unwrapped positions, and its exponent and diffusion
coefficient are fitted over a chosen range of lags. The fluctuation analyses come from `nolds`. Detrended fluctuation
analysis of any order gives $H + 1$ for an integrated series such as a random walk, as above, and the rescaled range is
the other kind. `rolling` gives the variance, the lag-one autocorrelation, the skewness, or the reddening of the
spectrum in rolling windows, with its trend. A rising trend of these is an early warning of tipping, before a lake turns
turbid, a market crashes, a climate shifts, or a seizure starts.

`information` measures structure and information flow by its `kind`, such as `'mutual'` and `'transfer'`, as in
Lindgren's information theory of complex systems. `conditions` in the `kind_params` of `'transfer'` names series whose
past the transfer entropy also conditions on, the conditional transfer entropy of Jensen. A flow that a common driver or
an intermediate series explains then drops to zero, while a direct link keeps its value. `entropy` gives the Shannon,
block, rate, excess, permutation, and Lempel-Ziv entropies by its `kind`. Its `symbols` turns real series into symbols
first, by bins of equal width, equally populated bins, or ordinal patterns. Ordinal patterns are coded by the
lexicographic rank of their permutation with `ordpy`, with a delay and of any length. The Lempel-Ziv parsing comes from
`antropy`.

Two series that follow a common driver one step late seem to pass information to each other, until the driver is
named as a condition.

```python continuation fixture:extra_analysis
import math

rng = np.random.default_rng(3)
z = np.zeros(5000)
for t in range(1, 5000):
    z[t] = 0.9 * z[t - 1] + rng.standard_normal()
lagged = np.concatenate([[0.0], z[:-1]])
followers = np.column_stack([lagged + 0.5 * rng.standard_normal(5000) for _ in range(2)])
driven = np.column_stack([followers, z])
settings = {'kind': 'transfer', 'variables': ['x', 'y', 'z'], 'base': math.e}
plain = information(driven, kind_params={'method': 'knn'}, **settings).information[0, 1]
direct = information(driven, kind_params={'method': 'knn', 'conditions': ['z']}, **settings).information[0, 1]
round(plain, 2), bool(abs(direct) < 0.01)
```

About 0.04 nats seem to flow from `x` to `y`, since the past of `x` tells about the driver that `y` follows. Once the
past of `z` is a condition, the flow is within 0.01 of zero, the error of the nearest-neighbour estimate on 5000
samples.

The delay embedding of a series also predicts it and tells which of two series drives the other. The kind
`'prediction'` of `embedding` predicts the later half of a series from the earlier half by the simplex projection of
Sugihara and May (1990), and `'cross-mapping'` estimates every series from the embedding of every other, the
convergent cross mapping of Sugihara et al. (2012). Both come from kEDM. Here a logistic map `x` drives a logistic
map `y`.

```python continuation fixture:extra_analysis
from skcomplex.analysis import embedding

coupled = np.empty((1000, 2))
coupled[0] = 0.4, 0.2
for step in range(1, 1000):
    x, y = coupled[step - 1]
    coupled[step] = x * (3.8 - 3.8 * x), y * (3.5 - 3.5 * y - 0.1 * x)
prediction = embedding(coupled[:, 0], kind='prediction', delay=1, kind_params={'dimension': 2, 'horizons': 10})
mapping = embedding(
    coupled,
    kind='cross-mapping',
    delay=1,
    kind_params={'dimension': 2, 'library_sizes': [20, 900]},
    random_state=0,
)
prediction.skill[[0, 9]].round(2).tolist(), mapping.skill[0, 1].round(2).tolist(), mapping.skill[1, 0].round(2).tolist()
```

The chaotic map is predicted almost perfectly one step ahead, and the skill falls to 0.76 ten steps ahead. Entry
`[i, j]` of the skill of cross mapping is the skill of estimating series `i` from the embedding of series `j`, at every
library size. In the reading of Sugihara et al., a skill that grows with the library size and ends high means that `i`
drives `j`, since the response carries the drive in its orbit. Here `y` estimates `x` better and better as the library
grows, while `x` does not estimate `y`, so `x` drives `y`. Strong coupling synchronises the two series, and then both
directions cross map well.

## Space and networks

Clusters, fractals, and graphs are measured from grids, point sets, and NetworkX graphs.

```python
import networkx as nx
import numpy as np

from skcomplex.analysis import clusters, network_measures, scaling

labelled = clusters(np.random.default_rng(3).random((100, 100)) < 0.6, kind='labels')
rows, columns = np.indices((512, 512))
dimension = round(scaling((rows & columns) == columns, kind='box-counting').exponent, 2)
diameter = network_measures(nx.watts_strogatz_graph(200, 6, 0.1, seed=0), kind='summary').diameter
labelled.spanning, int(labelled.sizes.max()), dimension, diameter.tolist()
```

On a grid with 60 percent of its sites occupied, above the percolation threshold of about 0.593, a cluster of 3072
sites spans the grid. The Sierpinski triangle has the box-counting dimension 1.58, close to the exact $\ln 3 / \ln 2$. A
small-world network of 200 nodes has the diameter 8.

`clusters` labels the clusters of a grid, with periodic edges. `correlation` gives radially averaged correlations, and
`scaling` measures fractals. `network_measures` measures the degrees, the summary, and the centralities of NetworkX
graphs and of the networks of trajectories.

## Complexity and information

Some measures say how regular, complex, or informative a series is, and how information flows between series.

```python fixture:extra_analysis
import math

import numpy as np

from skcomplex.analysis import complexity, entropy, information

rng = np.random.default_rng(0)
renyi = entropy(np.full(8, 1 / 8), kind='renyi', kind_params={'order': 2, 'probabilities': True})
sample = entropy(rng.standard_normal(2000), kind='sample', kind_params={'dimension': 2})
plane = complexity(rng.standard_normal(20_000), dimension=4)
x = rng.standard_normal(5000)
y = np.concatenate([[0.0], 0.8 * x[:-1]]) + 0.6 * rng.standard_normal(5000)
transfer = information(np.column_stack([x, y]), kind='transfer', kind_params={'method': 'knn'}, base=math.e)
(
    renyi.entropy.round(3).tolist(),
    sample.entropy.round(1).tolist(),
    plane.entropy.round(2).tolist(),
    plane.complexity.round(2).tolist(),
    bool(transfer.information[0, 1] > transfer.information[1, 0]),
)
```

The Rényi entropy of order 2 of eight equal outcomes is 3 bits. The sample entropy of white noise is 2.2, high because
noise rarely repeats a pattern. On the complexity-entropy plane, white noise sits at the normalized entropy 1.0 and the
complexity 0.0. More information flows from `x` to `y` than back, because `y` follows `x` with a lag.

`entropy` measures every entropy by its `kind`.

| `kind` | What it measures |
| --- | --- |
| `'renyi'`, `'tsallis'` | Generalizations of the Shannon entropy of a distribution |
| `'sample'`, `'approximate'`, `'multiscale'`, `'spectral'` | The regularity of a series, computed with `antropy` |
| `'permutation'` | The ordinal patterns of series with a delay, or of two-dimensional fields in a window, in its Shannon, Rényi, or Tsallis `measure` |
| `'ensemble'` | The entropy of an ensemble and its divergence from a `reference` law, frame by frame |

Discrete states such as spins have many equal values, which `ties='random'` ranks at random in `'permutation'`.
`'ensemble'` follows the H-theorem.

`complexity` places data on Rosso's complexity-entropy plane, between its bounding curves, with `ordpy`.

The kind `'active-storage'` of `information` measures the information that the past of a series holds about its
next value. The kind `'transfer'` estimates the flow from every series to every other, by plug-in counts of symbols or
by the nearest-neighbour estimator of `ennemi` on continuous values.

### Entropies of growing phase spaces

A system whose phase space grows slower or faster than exponentially with its size, such as a walker whose steps depend
on its age, has an entropy of its own class $(c, d)$, from Hanel and Thurner. The kind `'cd'` of `entropy` gives this
entropy in nats. The Shannon entropy is the class $(1, 1)$, and the Tsallis entropy the class $(q, 0)$. The kind
`'entropy-class'` of `scaling` reads the exponents from how the logarithm of the phase-space volume $W$ grows with the
size $N$.

```python continuation fixture:extra_analysis
from skcomplex.analysis import scaling

dyadic = [0.5, 0.25, 0.125, 0.125]
shannon_class = entropy(dyadic, kind='cd', kind_params={'probabilities': True, 'c': 1, 'd': 1})
growth = {
    'exponential': (np.arange(10, 1001), lambda size: size * np.log(2)),
    'algebraic': (np.geomspace(10, 1e6, 200), lambda size: 3 * np.log(size)),
    'stretched exponential': (np.geomspace(100, 1e6, 200), np.sqrt),
}
classes = {
    name: scaling(log_volume(sizes), kind='entropy-class', kind_params={'sizes': sizes})
    for name, (sizes, log_volume) in growth.items()
}
(
    round(float(shannon_class.entropy[0]) - 1, 4),
    {name: result.exponent[0].round(2).tolist() for name, result in classes.items()},
)
```

The class $(1, 1)$ of a dyadic law gives 1 plus its Shannon entropy of 1.75 bits, or 1.2130 nats. The exponential growth
$W = 2^N$ is the Shannon class $(1, 1)$. The algebraic growth $W = N^3$ is the class $(2/3, 0)$ of the Tsallis entropy,
and the stretched exponential growth $W = e^{\sqrt{N}}$ is the class $(1, 2)$.

The kind fits a line. As $N$ grows, the ratio $W / (N W')$, which the result holds in `ratios`, tends to
$(1 - c) + d / \ln W$, so the kind fits it against $1 / \ln W$, with the intercept $1 - c$ and the slope $d$. A plot of
the ratios against $1 / \ln W$ shows whether the sizes are large enough for the line. The plot uses the Agg backend of
matplotlib, which draws without opening a window.

```python continuation fixture:extra_analysis
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
for name, result in classes.items():
    sizes, log_volume = growth[name]
    ax.plot(1 / log_volume(sizes), result.ratios[0], label=name)
ax.set_xlabel('1 / ln W')
ax.set_ylabel("W / (N W')")
ax.legend()
plt.close(fig)
[text.get_text() for text in ax.get_legend().get_texts()]
```

Each growth law draws a straight line. A slow correction of $\ln W$, such as a power of $\ln N$, bends the line at small
sizes, and `fit_sizes` then keeps the fit to the largest sizes.

### Rényi entropy rates

The block kinds `'block'`, `'rate'`, and `'excess'` read the Shannon or the Rényi `measure` of the words of a sequence,
with the Rényi `order`. The Rényi rates of a Markov chain differ with the order, and their exact values are
$\log_2(\lambda) / (1 - \alpha)$ for the largest eigenvalue $\lambda$ of the matrix of $P_{ij}^\alpha$. The rate of
order 0 is the topological entropy, which counts the allowed words, and the rate of order 2 is the collision entropy
rate.

```python continuation fixture:extra_analysis
transition = np.array([[0.9, 0.1], [0.4, 0.6]])
chain = [0]
draws = rng.random(200_000)
for draw in draws[1:]:
    chain.append(int(draw < transition[chain[-1], 1]))
spectrum = {}
for order in (0, 1, 2):
    settings = {'dimension': 6, 'measure': 'renyi', 'order': order}
    rate = float(entropy(chain, kind='rate', kind_params=settings).entropy[0])
    weights = transition**order
    exact = (
        -np.sum(np.array([0.8, 0.2])[:, None] * transition * np.log2(transition))
        if order == 1
        else np.log2(max(abs(np.linalg.eigvals(weights)))) / (1 - order)
    )
    spectrum[order] = (round(rate, 2), round(float(exact), 2))
spectrum
```

The estimates match the exact rates, 1 bit for order 0, 0.57 bit for the Shannon rate of order 1, and 0.30 bit for
order 2. Order 1 gives the Shannon values exactly. The rate of order 0 counts every word seen once, so it needs every
allowed word of length `dimension` to appear, and it falls when long words go unseen. The rate of order `inf` reads the
frequency of the most common word alone, so it is noisy.

### Higher-order information and emergence

Many variables may share information redundantly, when each tells the same, or synergistically, when only their
combination tells it. The measures of many variables take one row per sample and one column per variable.

```python continuation fixture:extra_analysis
from functools import partial

from skcomplex.analysis import partial_information, surrogate_test

bits = rng.integers(0, 2, (5000, 2))
xor = np.column_stack([bits, bits[:, 0] ^ bits[:, 1]])
gate = np.column_stack([bits, bits[:, 0] & bits[:, 1]])
parts = partial_information(gate)
measure = partial(information, kind='o-information')
test = surrogate_test(
    xor, analysis=measure, attribute='information', n_surrogates=19, alternative='less', random_state=0
)
synergy = information(xor, kind='o-information').information
round(synergy, 2), round(parts.redundancy, 2), round(parts.synergy, 2), test.p_value
```

Two random bits and their XOR have the O-information -1.0 bit, fully synergistic, since no single bit tells anything
about the others. For the AND gate, the inputs tell 0.32 bit about the output redundantly and 0.5 bit synergistically.
The surrogate test gives the p-value 0.05, the smallest that 19 shuffled copies allow, so the synergy is not an
accident of the sample.

Four kinds of `information` measure what many variables share.

| `kind` | What it measures |
| --- | --- |
| `'total-correlation'` | The information shared at any order |
| `'dual-total-correlation'` | The information shared by two or more variables |
| `'o-information'` | Their difference, positive when the variables are redundant and negative when they are synergistic |
| `'o-information-gradients'` | The share of every variable in the O-information |

They take the `'plugin'` estimator of `dit` for symbols, `'gaussian'` for the closed form of a fitted Gaussian, or
`'knn'` for chains of `ennemi` estimates. The kind `'mutual'` takes the same `method`, and on real series gives the
total correlation of every pair. The information of a real series with itself is infinite, so the diagonal holds `inf`
for `'gaussian'` and `'knn'`.

`partial_information` splits what two sources of symbols tell about a target into redundant, unique, and synergistic
terms, with a redundancy measure of `dit`. `local_information` returns the entropy, the mutual information, or the
transfer entropy at every sample, and their means equal the global measures.

`surrogate_test` compares the attribute of any of these analyses with its values on surrogates, copies of the data that
keep some of its properties and break the rest. The `kind` of surrogate states the null hypothesis.

| `kind` | What a surrogate keeps |
| --- | --- |
| `'shuffle'`, the default | The values of every variable, permuted on its own, which breaks its autocorrelation and its links to the others |
| `'fourier'` | The amplitude of every Fourier coefficient, with a random phase, so the power spectrum and the autocorrelation, as a linear Gaussian process does (Theiler et al., 1992) |
| `'aaft'` | The values exactly and the spectrum approximately, by putting the values in the order of a phase-randomised Gaussian copy |
| `'iaaft'` | Both the spectrum and the values closely, by alternating the two `n_iterations` times (Schreiber and Schmitz, 1996) |

`joint=True` draws one set of phases for every variable in the Fourier kinds, which keeps their cross-spectra, so a test
of coupling keeps the autocorrelation of each variable. The Fourier kinds assume a stationary series, and a large jump
between its first and last value adds spurious power at high frequencies.

IAAFT surrogates test a series for nonlinearity. The logistic map runs forward differently from backward, and its mean
cubed increment measures that asymmetry, which no linear Gaussian process has.

```python continuation fixture:extra_analysis
from types import SimpleNamespace

logistic = [0.3]
for _ in range(999):
    logistic.append(4 * logistic[-1] * (1 - logistic[-1]))


def asymmetry(values):
    return SimpleNamespace(value=float(np.mean(np.diff(values[:, 0]) ** 3)))


nonlinearity = surrogate_test(logistic, analysis=asymmetry, attribute='value', kind='iaaft', random_state=0)
nonlinearity.p_value
```

The asymmetry of the logistic map lies outside all 99 surrogates, which share its values and its spectrum, so the
p-value is 0.01, the smallest that 99 surrogates allow, and the series is nonlinear.

A macro feature, such as the parity of several bits, may have a life of its own, predicting its own future beyond what
the bits predict.

```python continuation fixture:extra_analysis
from skcomplex.analysis import emergence, epsilon_machine

parity = rng.integers(0, 2, (5000, 4))
parity[:, -1] = (parity[:, :-1].sum(axis=1) + np.arange(5000) // 100) % 2
criteria = emergence(parity, kind='criteria', kind_params={'partition': lambda micro: micro.sum(axis=1) % 2})
closure = emergence(rng.integers(0, 4, 5000), kind='closure', kind_params={'partition': [0, 0, 1, 1]})
golden = [1]
for _ in range(20_000):
    golden.append(1 if golden[-1] == 0 else int(rng.random() < 0.5))
machine = epsilon_machine(golden, max_length=4)
bool(criteria.psi > 0.5), round(closure.gap, 2), len(machine.histories), round(machine.statistical_complexity, 2)
```

The parity of the four bits changes every 100 samples, a slow rhythm no single bit shows, so Ψ exceeds 0.5. The
coarse-graining of four random states into two blocks is closed, with a gap of 0.0. The golden mean process, which
never repeats a 0, has two causal states and a statistical complexity of 0.91 bit.

The kind `'criteria'` of `emergence` computes the criteria of Rosas et al. (2020) for a macro feature of micro
variables, given by `partition`. Ψ is positive when the feature predicts its own future beyond what each micro variable
predicts, Δ is positive when it predicts a micro variable beyond the micro variables, and Γ is zero for a feature
decoupled from every micro variable.

The kind `'closure'` takes a partition of micro states, as a label per state or a function of the micro series. It
compares how well the macro past and the micro past predict the macro future. A gap of zero means that the
coarse-graining is closed.

`epsilon_machine` reconstructs the causal states of a discrete series by causal-state splitting, with their
transitions, statistical complexity, and entropy rate. A past that never fixes the causal state is dropped. The even
process, whose runs of 0 between two 1s have even lengths, has such a past, the run of zeros that does not reveal its
parity. Its machine has two causal states and a statistical complexity of $H(1/3)$, 0.918 bits, for every longest
history from 2 on.

```python continuation fixture:extra_analysis
hidden = [0]
for _ in range(20_000):
    hidden.append({0: int(rng.random() < 0.5), 1: 2, 2: int(rng.random() < 0.5)}[hidden[-1]])
even = [int(state == 0) for state in hidden]
machine = epsilon_machine(even, max_length=4)
len(machine.histories), round(machine.statistical_complexity, 2)
```

## Invariants of dynamics

The [attractor](glossary.md#attractor) of a series, the set its states settle on, has a dimension, a degree of chaos,
and a pattern of recurrences.

```python
import numpy as np

from skcomplex.analysis import embedding, ergodicity, lyapunov, recurrence, scaling

points = np.random.default_rng(1).random((3000, 2))
dimension = round(scaling(points, kind='correlation-dimension', random_state=0).exponent, 1)
kaplan_yorke = round(lyapunov([0.906, 0.0, -14.572]).kaplan_yorke_dimension, 2)
cells = {'bins': np.linspace(0, 1, 21), 'n_samples': 200}
chain = ergodicity(lambda x: 4 * x * (1 - x), kind='ulam', kind_params=cells)
sine = embedding(np.sin(np.arange(1000) * 0.1), delay=15, kind_params={'dimension': 2}).points
dimension, kaplan_yorke, chain.density.round(1)[:3].tolist(), round(recurrence(sine).determinism, 2)
```

Points spread over a square have the correlation dimension 2.0. The Lorenz spectrum gives the Kaplan-Yorke dimension
2.06, the fractal dimension of its attractor. The invariant density of the logistic map at $r = 4$ starts at 1.1, 1.2,
and 1.2 near zero, where it piles up. An embedded sine has the determinism 1.0, a fully periodic orbit.

`embedding` builds delay coordinates of a series. It puts the delay at the first minimum of the auto mutual information,
and the dimension where the false nearest neighbours fall below a threshold. `scaling(x, kind='correlation-dimension')`
counts close pairs of any point set with a k-d tree, so it serves embedded series and agent positions alike. The
Kaplan-Yorke dimension and the Kolmogorov-Sinai entropy of `lyapunov` follow from a Lyapunov spectrum, and
`lyapunov(x, kind='largest')` estimates the largest exponent from one series, with Rosenstein's method of `nolds`.
`ergodicity` of kind `'invariant-density'` or `'ulam'` estimates the invariant density of a map. `recurrence` gives the
recurrence matrix, rate, determinism, laminarity, line lengths, trapping time, and line entropy of embedded series.

## Stochastic processes

Passage times, Markov chains, fluctuations, irreversibility, and rare events describe random processes.

```python
import numpy as np

from skcomplex.analysis import irreversibility, large_deviations, markov

ring = 2 * np.roll(np.eye(5), 1, axis=1) + np.roll(np.eye(5), -1, axis=1)
stationary = markov(ring, kind='stationary', kind_params={'matrix': 'rate'}).stationary
production = irreversibility(ring).entropy_production
gap = markov([[0.9, 0.1], [0.2, 0.8]], kind='spectral-gap', kind_params={'matrix': 'transition'})
tilted = large_deviations(
    [[2.0]], kind_params={'weights': [[1.0]], 'tilts': np.linspace(-3, 3, 601), 'values': 3.0}
)
stationary.round(2).tolist(), round(production, 4), round(gap.spectral_gap, 2), round(float(tilted.rate_function[0]), 3)
```

A ring of five states that turns one way at rate 2 and the other at rate 1 is uniform at stationarity, 0.2 per state,
but it produces entropy at the rate 0.6931, $\ln 2$, because it turns one way more often. The two-state chain has the
spectral gap 0.3, so it forgets its start at that rate per step. The rate function of the tilted generator at the value
3 is 0.216, how unlikely it is to see a time average of 3.

`passage` measures first passages, absorption, and returns of paths, and the committor and mean first-passage time of a
transition matrix, by its `kind`, and `events(x, kind='laminar-durations')` measures laminar phases. `markov` estimates
transition matrices from paths, and reads transition and rate matrices with `matrix`. It gives their stationary laws,
spectral gaps, and relaxation times, and Markov state models and implied timescales with `pydtmc`.
`distribution(x, kind='dispersion-index')`, `scaling(x, kind='variance-mean')`, and `events(x, kind='counts')` describe
fluctuations, and `kramers_moyal` estimates the drift and diffusion of a series with kernels over its increments.

`irreversibility` measures entropy production from rates, jump paths, Langevin paths, or transition counts. It tests
detailed balance and the fluctuation theorem, and checks the thermodynamic uncertainty relation, by which the squared
relative fluctuation of a current times the entropy produced is at least 2. It also gives the response to a field and
the fluctuation-dissipation ratio.

`large_deviations` gives the scaled cumulant generating function in three ways, from a tilted generator, from blocks of
one run, or by cloning a population of trajectories of a system through the steppers of the simulation. Cloning serves
systems whose tilted generators are too large to write down. It also gives the Legendre transform at `values`, rate
functions from histograms at several sizes, and reweighted samples. `correlation(x, kind='two-time')` and
`data_collapse` measure aging, and `fit_law` with the laws `'extreme-value'`, `'stable'`, and named laws such as
`'exponential'`, together with `distribution(x, kind='records')`, describe extremes and limit laws.

Cloning advances every clone of a population by an interval, weights it by $e^{sA}$ for the increment $A$ of a
time-additive observable, and resamples the population by the weights. The observable is the [dotted
name](glossary.md#dotted-name) of a state whose increment is counted, or a function of the trajectory of each interval.
A warning names a population whose effective size collapses, a sign that the estimate is biased.

```python
import numpy as np

from skcomplex.analysis import irreversibility, large_deviations
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

tick = Interaction(
    'tick',
    laws=lambda s: [DynamicLaw(jumps={'jump': {'frequency': 1.0, 'change': {s.get_value('counter.n'): 1}}})],
)
counter = System(components=[Element('counter', states={'n': 0.0}), tick])
settings = {'observable': 'counter.n', 'tilts': 0.5, 'n_clones': 200, 'until': 10.0}
cloning = large_deviations(counter, kind='cloning', kind_params=settings, random_state=0)
currents = np.random.default_rng(0).normal(10.0, np.sqrt(30.0), 5000)
holds = irreversibility(currents, kind='uncertainty-relation', kind_params={'entropy': 10.0}, random_state=0).holds
cloning.scgf.round(2).tolist(), round(float(np.exp(0.5) - 1), 2), holds
```

The counter jumps at rate 1, a Poisson process, so the cloning estimate 0.66 matches the exact value $e^s - 1$, 0.65.
The currents of mean 10 and variance 30 with an entropy production of 10 satisfy the uncertainty relation, since
$30 / 100 \cdot 10 = 3$ is at least 2.

## Emergence and ergodicity

A Markov chain may be most causally effective at a coarser scale, and the runs of an ensemble may or may not explore
the same states.

```python
import numpy as np

from skcomplex.analysis import emergence

noisy = np.zeros((8, 8))
noisy[:7, :7], noisy[7, 7] = 1 / 7, 1.0
micro = emergence(noisy, kind='effective-information').information
found = emergence(noisy, kind='causal')
round(micro, 3), found.partition.tolist(), round(found.macro_information, 3), round(found.gain, 3)
```

`emergence` reads a transition matrix for its kinds `'effective-information'` and `'causal'`. The effective information
measures how much a transition matrix constrains the next state. It is the mutual information, in bits, between a
uniform intervention on the current state and the next state, and equals the determinism of the matrix minus its
degeneracy. Rows with no observed transition are left out, with an `UnobservedStatesWarning` that names their states.

The kind `'causal'` reports the gain in effective information of a partition over the micro states. Without a partition
it searches for one, greedily by merging the pair of blocks with the largest gain, or exhaustively for at most 10
states. The partition is an integer label per state or a function of the array of states. The macro matrix sums the
transitions within every block, weighting the states of a block uniformly or by the stationary distribution.

In the chain of Hoel, Albantakis, and Tononi above, the micro states carry 0.544 bit. The search merges the seven noisy
states into one block, with the partition `[0, 0, 0, 0, 0, 0, 0, 1]`, and the macro chain carries 1.0 bit, a gain of
0.456.

`ergodicity` of kind `'breaking'`, `'metric'`, or `'distance'` diagnoses whether the runs of an ensemble explore
the same states. The ensemble has one row per run, as `ExperimentResult.get_ensemble` returns it.

```python
import numpy as np

from skcomplex.analysis import ergodicity

rng = np.random.default_rng(0)
mixing = rng.standard_normal((100, 5000))
frozen = rng.choice([-1.0, 1.0], size=(100, 1)) + 0.1 * rng.standard_normal((100, 5000))
results = []
for runs in (mixing, frozen):
    breaking = ergodicity(runs, kind='breaking').ergodicity_breaking
    metric = ergodicity(runs, kind='metric').exponent
    distance = ergodicity(runs, kind='distance').ergodicity_distance
    results.append((round(breaking, 2), round(metric, 1), round(distance, 1)))
results
```

The mixing runs give 0.0, -1.0, and 0.0, and the runs frozen near -1 or 1 give 0.99, -0.0, and 0.5.

The ergodicity-breaking parameter is the variance of the time averages across runs over the variance of all values. It
tends to 0 for ergodic runs, and stays near 1 for runs frozen in separate states. The fluctuation metric of Thirumalai
and Mountain is the variance of the running time averages. It decays as $1/t$ for ergodic runs, an exponent of -1, and
levels off for frozen ones. The ergodicity distance is the median total-variation distance between the values of one run
over time and the values of the whole ensemble.

## Fields and lattices

Patterns can be predicted before a run, and their domains, wavelengths, clusters, and transitions measured after it. The
[Brusselator](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/chemistry/pattern_formation/plot_brusselator.py)
below is a chemical reaction of two concentrations that diffuse at different speeds, started at its uniform steady
state.

```python
import numpy as np

from skcomplex.analysis import clusters, distribution, domains, stability
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def get_reactions(s):
    u, v = s.get_value('cells.u'), s.get_value('cells.v')
    return [
        DynamicLaw(target=u.diff(s.get_value('time')), rate=1 - (s.get_value('b') + 1) * u + u**2 * v + laplacian(u)),
        DynamicLaw(target=v.diff(s.get_value('time')), rate=s.get_value('b') * u - u**2 * v + 8 * laplacian(v)),
    ]


brusselator = System(
    components=[
        Element('cells', states={'u': 1.0, 'v': 1.9}, space=LatticeSpace((128,))),
        Interaction('reactions', constants={'b': 1.9}, laws=get_reactions),
    ],
)
relation = stability(brusselator, kind='dispersion')
stripes = np.cos(2 * np.pi * np.arange(64) / 8)[:, None] * np.ones(64)
grid = np.random.default_rng(2).random((128, 128)) < 0.7
samples = np.random.default_rng(3).standard_normal(10_000)
(
    float(relation.band.min().round(2)),
    float(relation.band.max().round(2)),
    domains(stripes, kind='wavelength').wavelength.tolist(),
    bool(clusters(grid, kind='percolation').spanning),
    distribution(samples, kind='moment-ratio').cumulant.round(1).tolist(),
)
```

The Brusselator grows modes between the wavenumbers 0.49 and 0.74, a Turing band. The stripes have the wavelength 8.0,
a grid with 70 percent of its sites occupied percolates, and the Binder cumulant of normal samples is 0.0, its value
in a disordered phase.

`spectrum(x, kind='structure-factor')` averages the power of a field radially, on a periodic grid of any dimension, and
`correlation(x, kind='length')` fits its Ornstein-Zernike form, or the decay of the correlation function. `domains`
measures coarsening with the kinds `'size'` and `'growth'`, the wavelength and orientation of patterns with
`'wavelength'`, and the interfaces between domains with `'interface-density'`. `scaling(x, kind='variance-mean')`
measures the number fluctuations of density fields in boxes of growing side. `clusters` with the kinds `'sizes'`,
`'percolation'`, and `'spanning'` describes clusters of grids and connected components of graphs.

`distribution(x, kind='moment-ratio')`, with `data_collapse` of the kinds `'crossings'` and `'scaling'`, locates
transitions by finite-size scaling. The variance of an order parameter from
`distribution(x, kind='moments', kind_params={'absolute': True})`, scaled by the system size, is the susceptibility. Its
peak over a temperature [sweep](glossary.md#sweep) of a spin system locates the transition too.

`stability(x, kind='dispersion')` predicts patterns from the laws of a field system before running it. It linearises
them around a uniform state, and turns every Laplacian into its eigenvalue on each Fourier mode of the lattice. It
returns the growth rate and frequency of every mode, exact for the discretization of the system. A band of growing
modes is a Turing instability, and a growing mode with a nonzero frequency travels.

`defects` reads the topological charges of a field of angles. With the default kind `'points'` it finds the point
defects of a two-dimensional field, such as the vortices of a superfluid, and `kind_params={'periodic': False}` keeps
only the plaquettes between the sites of a lattice whose edges do not join. With `kind='winding'` it reads the winding
of the angles along a closed ring, the number of whole turns the angle makes around it, one value per frame.

```python
import numpy as np

from skcomplex.analysis import defects

sites = np.arange(50)
twisted = np.stack([np.mod(2 * np.pi * q * sites / 50, 2 * np.pi) for q in (0, 2, -3)])
defects(twisted, period=2 * np.pi, kind='winding').windings.tolist()
```

The twisted states $2\pi q k / 50$ of phase oscillators on a ring wind 0, 2, and -3 times. The winding stays the same
until two pulses of opposite charge meet, or neighbouring angles of the ring differ by half a turn. It is a whole number
for vectors (`period=2 * np.pi`) and a multiple of $1/2$ for axes (`period=np.pi`), in the unit of the charges of
`'points'`. Read along a closed contour of a two-dimensional field, the winding is the sum of the charges inside it.

## Agent populations

Agents align, spread in [space](glossary.md#space), and segregate into groups, and each has a measure. In the flock
below every bird turns a little toward the mean velocity of the birds within a radius of 5 and flies on. The
[boids](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/collective_behaviour/plot_boids.py)
of Reynolds also steer toward the centre of their neighbours and away from those too close.

```python
import numpy as np

from skcomplex.analysis import alignment, coarse_grain, neighbors
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import System


def fly(agent, system):
    velocity = np.array([agent.get_value("x'"), agent.get_value("y'")])
    seen = [[other.get_value("x'"), other.get_value("y'")] for other in agent.get_neighbors(radius=5.0)]
    if seen:
        velocity += 0.1 * (np.mean(seen, axis=0) - velocity)
    agent.set_value("x'", velocity[0])
    agent.set_value("y'", velocity[1])
    agent.move_to(tuple(np.mod(np.asarray(agent.location) + velocity, 30.0)))


rng = np.random.default_rng(0)
headings, places = rng.uniform(0.0, 2 * np.pi, 40), rng.uniform(0.0, 30.0, (40, 2))
start = {'x': places[:, 0], 'y': places[:, 1], "x'": np.cos(headings), "y'": np.sin(headings)}
space = ContinuousSpace(extent=(30.0, 30.0), boundary='periodic')
birds = System(
    components=[
        Element('flock', states=start, constants={'n_members': 40}, space=space),
        Interaction('flight', laws=lambda s: [DynamicLaw(target=s.get_value('flock'), update=fly)]),
    ],
    space=space,
    random_state=0,
)
flock = birds.prepare().simulate(horizon=5)
positions = np.random.default_rng(4).random((1000, 2))
ratio = neighbors(positions, kind='clark-evans', kind_params={'box': [1.0, 1.0]}).ratio
field = coarse_grain(positions, shape=[8, 8], box=[1.0, 1.0]).field
alignment(flock, kind='mean-vector').order.shape, ratio.round(1).tolist(), float(field.sum())
```

The flock has one polar order per frame, 6 frames in five time units. Uniform random points have the Clark-Evans ratio
1.0, neither clustered, below 1, nor regular, above 1. Their density field on an 8 by 8 grid sums to the 1000 points.

`alignment` measures the alignment of every frame of agents, of a field of angles or vectors, or of series of phases. It
uses the length of the mean vector, the mean rotation, the axial order, or the mean phase, which the active matter
systems name the polar, milling, and nematic orders, and the synchronization systems the Kuramoto order. `distribution`
and `fit_law` read the speeds of moving agents, so `fit_law(x, kind='maxwell')` in three dimensions and
`fit_law(x, kind='rayleigh')` in two compare the speeds of a gas, such as the [ideal
gas](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_ideal_gas.py)
of the gallery, with the Maxwell-Boltzmann law.

`neighbors` describes point patterns in open or periodic boxes by their nearest-neighbour `'distances'`, their
`'clark-evans'` ratio, and their `'radial-distribution'`. Its kind `'radius'` gives the pairs within `r_max` and the
degree of every agent at every frame, the interaction graph of a flock. `coarse_grain` turns agents into density or
polarization fields for the field analyses. `neighbors(x, kind='like-share')` and `domains(x, kind='interface-density')`
measure segregation on grids and networks, and `distribution(x, kind='total-variation')` gives the distance between the
distributions of two groups across units, the dissimilarity index of segregation studies.

## Criticality

A process near criticality, the edge between dying out and blowing up, comes in avalanches whose sizes follow power
laws.

```python fixture:extra_analysis
import numpy as np

from skcomplex.analysis import events

found = events([0, 1, 3, 2, 0, 0, 4, 1, 0], kind='excursions')
rng = np.random.default_rng(5)
activity = np.zeros(5000)
activity[0] = 50
for t in range(1, activity.size):
    activity[t] = rng.poisson(0.8 * activity[t - 1] + 10)
found.sizes.tolist(), found.durations.tolist(), round(events(activity, kind='branching').branching_ratio, 1)
```

The series holds two avalanches, of sizes 6 and 5 and durations 3 and 2. The activity branches with ratio 0.8, the
mean number of events each event causes, which the estimate recovers. A ratio of 1 is critical.

`events(x, kind='excursions')` extracts avalanches from activity series or relaxation records, and
`fit_law(x, kind='power')` fits their size and duration laws. `events(x, kind='branching')` estimates the branching
ratio by the multistep regression of `mrestimator`, which stays unbiased under subsampling. The exponents $\tau_S$ of
the sizes and $\tau_T$ of the durations predict the mean size against the duration, the crackling-noise relation of
avalanches, such as those of the
[sandpile](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/criticality/plot_sandpile.py)
of the gallery.

$$\langle S \rangle(T) \sim T^{(\tau_T - 1) / (\tau_S - 1)}$$

`distribution(x, kind='moments')` gives the order parameter and its variance over a sweep, `scaling(x, kind='power')`
fits the order-parameter exponent, and `correlation(x, kind='overlap')` compares replicas.

## Network analysis

The structure of a network, its communities, its motifs, and its shape at coarser scales each have a measure.

```python fixture:extra_analysis
import networkx as nx

from skcomplex.analysis import motifs, network_measures

club = nx.karate_club_graph()
communities = network_measures(club, kind='communities', random_state=0)
communities.modularity.round(2).tolist(), motifs(club).counts[0]['triangle']
```

Zachary's karate club splits into communities of modularity 0.44, well above the 0 of a random split, and holds 45
triangles.

`network_measures` measures the network of a graph, or of every frame of a trajectory, by its `kind`.

| `kind` | What it measures |
| --- | --- |
| `'degrees'` | The degrees, with their moments and tail exponent, and the in and out degrees of a directed graph |
| `'assortativity'` | The correlation of the degrees of linked nodes |
| `'centrality'` | The centralities of the nodes and edges, Katz and edge betweenness among them |
| `'neighbor-degree'` | The mean degree of the neighbours of every node |
| `'summary'` | The chosen `measures`, with the transitivity, the reciprocity, and the mean path length |
| `'spectrum'` | The adjacency and Laplacian eigenvalues, the Fiedler vector, and the modularity matrix |
| `'communities'` | Communities by Louvain modularity maximization, label propagation, Girvan-Newman, or the leading eigenvector of the modularity matrix |
| `'modularity'` | The modularity of a given `partition` |

On a large graph the mean path length is estimated from `n_samples` seeded sources. The largest modulus of the adjacency
eigenvalues is the spectral radius, and its inverse the epidemic threshold. The second Laplacian eigenvalue is the
algebraic connectivity. The communities come with their agreement with a reference partition.

The arguments of a kind go in `kind_params`. The communities, the modularity, and the spectrum read the edge attribute
`weight`, and `kind_params={'weight': None}` treats the graph as unweighted.

```python
import networkx as nx
import numpy as np

from skcomplex.analysis import network_measures

club = nx.karate_club_graph()
factions = network_measures(club, kind='modularity', kind_params={'partition': 'club', 'weight': None})
spectrum = network_measures(club, kind='spectrum', kind_params={'weight': None})
factions.modularity.round(2).tolist(), round(1 / np.abs(spectrum.adjacency_spectrum[0]).max(), 2)
```

The two factions that split the club have modularity 0.36, and an epidemic spreads on the unweighted club above the
threshold 0.15 of the ratio of the infection rate to the recovery rate.

`correlation_network` builds a network from many series, one node per series and one link per significant
correlation, as for stocks, brain regions, or climate grid points. Its `method` is `'pearson'`, `'spearman'`, or
`'kendall'`, and the `correction` in `kind_params` of the p-values of all pairs is `'benjamini-hochberg'`,
`'bonferroni'`, or `None`. `kind='spanning-tree'` keeps instead the maximum spanning tree of the correlations, and
`kind='disparity'` the pairs the disparity filter finds significant at `alpha`. Its `graph` carries the absolute
correlation as `weight`.

```python
import numpy as np

from skcomplex.analysis import correlation_network, network_measures

rng = np.random.default_rng(1)
series = np.repeat(rng.standard_normal((500, 2)), 5, axis=1) + rng.standard_normal((500, 10))
network = correlation_network(series)
len(network.links), network_measures(network.graph, kind='communities', random_state=0).modularity.round(2).tolist()
```

Two groups of 5 series, each sharing a common signal, give the 20 links within the groups and two communities of
modularity 0.5.

`motifs` counts motifs of three and four nodes, and scores them against degree-preserving edge switches or the
configuration model. The gallery script of
[network structure analysis](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/networks/plot_network_structure_analysis.py)
records a network with these measures.

`renormalization` coarse-grains a graph, or the network of the last frame of a trajectory with its node states
as attributes. It sets `graphs`, `degrees`, `exponents`, and `clustering` per scale.

```python
import networkx as nx

from skcomplex.analysis import renormalization

blocks = nx.disjoint_union(nx.complete_graph(20), nx.complete_graph(20))
blocks.add_edge(0, 20)
scale = renormalization(blocks, n_steps=1).graphs[1]
scale.number_of_nodes(), scale.number_of_edges()
```

Two cliques of 20 nodes joined by one edge become 2 supernodes joined by 1 edge.

The kind `'laplacian'` joins two nodes where the diffusion operator $e^{-\tau L}$, at the time $\tau$ given by `time`,
has an entry at least the smaller of their diagonal entries, and every connected group of these joins is a supernode. It
runs at `time`, or at the smallest peak of the specific heat that merges nodes. The kind `'geometric'` merges `block`
consecutive nodes by their `angle`, and a supernode sits at their angles weighted by $k^{\max(1, \beta)}$, with $k$ the
degree. In both kinds, two supernodes link when any of their nodes link.

`autocatalytic_sets` finds the largest autocatalytic set, the largest RAF, of a catalytic reaction network read
from a network snapshot or from chosen `frames` of a trajectory.

```python
import numpy as np

from skcomplex.analysis import autocatalytic_sets
from skcomplex.engine.problems import NetworkSnapshotResult

reactions = np.array([[0, 1, 2], [2, 0, 3], [3, 1, 4]])
snapshot = NetworkSnapshotResult(np.arange(5), np.array([3, 4, 0]), np.array([2, 3, 4]), np.arange(3), reactions)
autocatalytic_sets(snapshot).reactions[0].tolist()
```

All three reactions, 0, 1, and 2, form the autocatalytic set: each is catalysed by a product of the set and fed from
the food set.

Every hyperedge of the snapshot is a reaction that produces its last member from the others, and the -1 that pad a
smaller hyperedge are left out. An edge from `c` to `p` makes `c` a catalyst of every reaction that produces `p`. The
food set is `food`, or the nodes present that no reaction produces. The algorithm of Hordijk and Steel removes the
reactions with a reactant outside the closure of the food set or without a catalyst in it, until none is removed. It
sets `reactions`, `products`, `sizes`, `fractions`, and `exists` per frame. The [TAP model of
catalysis](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/innovation/plot_tap_catalysis.py)
of the gallery grows such a network.

`scaling(x, kind='allometric')` fits the exponent of a quantity against system size across runs. It reads a mapping
from size to samples, such as the results of a `sweep` over a grid, or two columns.

```python
import numpy as np

from skcomplex.analysis import scaling

rng = np.random.default_rng(0)
samples = {size: size**1.15 * rng.lognormal(0.0, 0.3, 4) for size in np.geomspace(100, 1e5, 50)}
fit = scaling(samples, kind='allometric', random_state=0)
round(fit.exponent, 1), bool(fit.interval[0] < 1.15 < fit.interval[1])
```

The fit gives the exponent 1.1, and its bootstrap interval holds the true 1.15. It regresses the logarithms of the pairs
and sets `exponent`, with the bootstrap confidence interval `interval` of the level `confidence` over `resamples`
resamples.
