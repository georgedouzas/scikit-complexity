# A lattice phase transition

This case study locates the phase transition of the two-dimensional Ising model and estimates its critical exponents
from small lattices. It writes and checks the model, sweeps it over temperature on lattices of three sizes, finds the
peak of the susceptibility near the exact critical temperature of Onsager, and estimates the exponents by finite-size
scaling.

## The model and the exact result

The Ising model places a spin `s = +1` or `s = -1` on every site of a square lattice. Neighbouring spins prefer to point
the same way, with the energy `-J s s'` per pair. At low temperature most spins align and the lattice is magnetised. At
high temperature thermal noise breaks the order. The magnetization `m`, the mean spin, measures the order. Onsager
(1944, "Crystal statistics. I. A two-dimensional model with an order-disorder transition", *Physical Review* 65, 117)
solved the model exactly. The order vanishes at the critical temperature:

```text
T_c = 2 J / (k_B ln(1 + sqrt(2))) = 2.269 J / k_B
```

The temperatures below are in units of `J / k_B`. Near `T_c` the order parameter and the susceptibility follow power
laws with exponents known from the exact solution: `beta = 1/8` for the magnetization, `gamma = 7/4` for the
susceptibility, and `nu = 1` for the correlation length, the distance over which spins are correlated.

## Selecting and checking the model

The function `get_lattice` writes the model as the Ising system of the [running
examples](../index.md#the-running-examples): an element with a spin on every site of a `LatticeSpace`, an interaction
that gives the energy of each spin over the temperature, and a `MetropolisSolver` that flips the spins. Every spin
starts up. One unit of time is one sweep, an attempt to flip every spin once by the Metropolis rule. The [Ising
module](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/physics/statistical_mechanics_spins.py)
of the gallery adds a magnetic field, a choice of the starting spins, and spins on a graph. An
[Observable][skcomplex.types.Observable] records the magnetization at every sweep, the mean of the variable `spin` over
the group `spins`.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System
from skcomplex.types import Observable


def align(s):
    spin = s.target.spin
    return [StaticLaw(objective=-spin * neighbors(s.target.other.spin) / s.temperature, over=spin)]


def get_lattice(side=16, temperature=1.8):
    spins = Element('spins', values={'spin': np.ones(side**2)}, space=LatticeSpace((side, side)))
    coupling = Interaction('coupling', roles={'target': 'spins'}, constants={'temperature': temperature}, laws=align)
    return System(
        elements=[spins],
        interactions=[coupling],
        observables=[Observable('magnetization', group='spins', variable='spin', kind='mean')],
        solver=MetropolisSolver(moves={'spins.spin': 'flip'}),
    )


lattice = get_lattice()
tags = lattice.prepare().get_tags().system_tags
order = []
for temperature in (1.8, 3.0):
    lattice.set_params(coupling__temperature=temperature, random_state=0)
    run = lattice.prepare().simulate(horizon=500)
    order.append(round(float(np.abs(run.get_values('magnetization')[100:]).mean()), 2))
sorted(tags.space), tags.randomness, order
```

The spins live on a lattice and the updates are random. On a lattice of 16 by 16 spins that starts with every spin up,
the mean of `|m|` after 100 sweeps stays at 0.96 at `T = 1.8`, below `T_c`, and falls to 0.17 at `T = 3.0`, above it.

## Sweeping the temperature

The susceptibility measures how strongly the magnetization fluctuates. For a lattice of `N = L^2` spins it is
`chi = N (<m^2> - <|m|>^2) / T`, where the brackets are means over the sweeps of a run. It peaks at the transition, and
on a finite lattice the peak sits a little above `T_c` and moves towards it as the lattice grows.
[sweep][skcomplex.experiments.sweep] takes the function `get_lattice` as a factory of systems and runs a grid of its
arguments `side` and `temperature`, two replicates per pair. A scorer returns the first, second, and fourth moments of
`|m|` of a run after 300 sweeps of warm-up, so the scores of the runs stack into one row per run.

```python continuation
from skcomplex.experiments import sweep


def moments(trajectory):
    values = np.abs(trajectory.get_values('magnetization')[300:])
    return [values.mean(), (values**2).mean(), (values**4).mean()]


sizes = np.array([8, 16, 32])
temperatures = np.round(np.arange(1.9, 2.95, 0.1), 2)
swept = sweep(
    get_lattice,
    {'side': sizes, 'temperature': temperatures},
    replicates=2,
    horizon=1500,
    scoring={'moments': moments},
    random_state=0,
)
shape = (sizes.size, temperatures.size, 2)
m, m2, m4 = (swept['score_moments'][:, column].reshape(shape) for column in range(3))
chi_runs = sizes[:, None, None] ** 2 * (m2 - m**2) / temperatures[:, None]
chi = chi_runs.mean(axis=2)
peaks = temperatures[chi.argmax(axis=1)]
tc = 2 / np.log(1 + np.sqrt(2))
peaks.tolist(), round(float(tc), 3), bool(abs(peaks[-1] - tc) < 0.3)
```

The grid runs the last name fastest, so the scores reshape into sizes, temperatures, and replicates. The susceptibility
peaks at `T = 2.6`, 2.4, and 2.3 for the sides 8, 16, and 32. The peak moves towards `T_c = 2.269` as the lattice grows,
and on the lattice of 32 by 32 spins it lies within the tolerance 0.3 of the exact value. The grid steps by 0.1, so the
peak cannot be located more finely than that.

## Critical exponents by finite-size scaling

Finite-size scaling, the theory of how a transition looks on a finite lattice, predicts that the susceptibility curves
of all sizes fall onto one curve when they are rescaled. The curve `chi_L(T) L^(-gamma / nu)` is plotted against
`(T - T_c) L^(1 / nu)`. [data_collapse][skcomplex.analysis.data_collapse] fits the exponents that make the rescaled
curves overlap best. With `kind='crossings'` it finds where the curves of consecutive sizes cross, here the Binder
cumulant `U = 1 - <m^4> / (3 <m^2>^2)`, whose curves cross near `T_c` independently of the size.
[scaling][skcomplex.analysis.scaling] fits power laws. With `kind='allometric'` it fits the growth of the peak of
the susceptibility with the side, `chi_max ~ L^(gamma / nu)`, and with `kind='power'` the decay of the magnetization
below `T_c`, `m ~ (T_c - T)^beta`.

```python continuation
from skcomplex.analysis import data_collapse, scaling

binder = 1 - m4.mean(axis=2) / (3 * m2.mean(axis=2) ** 2)
crossings = data_collapse(
    dict(zip(sizes, binder)), kind='crossings', kind_params={'control_values': temperatures}
).crossings
settings = {'control_values': temperatures, 'critical': tc, 'nu': 1.0, 'exponent': 1.75, 'fit': ('nu', 'exponent')}
collapse = data_collapse(dict(zip(sizes, chi)), kind_params=settings)
growth = scaling(
    dict(zip(sizes, chi_runs.max(axis=1))), kind='allometric', kind_params={'n_resamples': 200}, random_state=0
)
below = temperatures < tc
decay = scaling(
    m[-1].mean(axis=1)[below], kind='power', kind_params={'control_values': temperatures[below], 'critical': tc}
)
(
    crossings.round(2).tolist(),
    round(collapse.nu, 2),
    round(collapse.exponent, 2),
    round(growth.exponent, 2),
    round(float(decay.exponent[0]), 2),
)
```

The Binder cumulants of the sides 8 and 16 cross at 2.24, and those of 16 and 32 at 2.26, both slightly below the exact
2.269. The collapse gives `nu = 1.01` against the exact 1, and `gamma / nu = 1.68` against the exact 7/4 = 1.75. The
growth of the peak of the susceptibility gives 1.63. The magnetization of the lattice of 32 by 32 spins gives
`beta = 0.10` against the exact 1/8 = 0.125. The fit uses the temperatures below `T_c`, where a small lattice still
keeps some magnetization close to the transition, so the estimate of `beta` is the least accurate of the four.

## Visualising the collapse

The figure draws the rescaled susceptibility of the three sizes against the rescaled temperature with the fitted
exponents. It uses the Agg backend of matplotlib, which draws to memory and opens no window.

```python continuation
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
for size, curve in zip(sizes, chi):
    rescaled = (temperatures - tc) * size ** (1 / collapse.nu)
    ax.plot(rescaled, curve * size ** (-collapse.exponent), 'o-', label=f'L = {size}')
ax.set_xlabel('(T - T_c) L^(1 / nu)')
ax.set_ylabel('chi L^(-gamma / nu)')
ax.legend()
plt.close(fig)
[text.get_text() for text in ax.get_legend().get_texts()]
```

The legend names the three sizes. A script saves the figure with `fig.savefig('collapse.png')`. Outside the Agg backend,
`plt.show()` opens it in a window.

## What a real study would add

The page keeps its budgets small, so it runs in under a minute. A real study would use lattices up to 128 by 128 spins
or more, a grid of steps of 0.01 near `T_c`, runs of 10^5 sweeps or more with error bars from blocks of sweeps, and a
cluster algorithm such as that of Wolff (1989, *Physical Review Letters* 62, 361), since local rules such as Metropolis
slow down near `T_c`. The page [Run experiments](../run_experiments.md) describes `sweep`, and the page
[Analyse](../analyse.md) the analysis functions.
