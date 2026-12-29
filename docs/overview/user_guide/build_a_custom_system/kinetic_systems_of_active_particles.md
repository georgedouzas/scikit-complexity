# Kinetic systems of active particles

The kinetic theory of active particles of Bellomo et al. describes a population by how its members spread over an
activity, such as wealth, an opinion, or the progression of a tumour cell. Encounters between members reshape that
spread, and the moments of the distribution give the macroscopic quantities, such as the mean wealth or its variance.

## Distributions on a lattice

An [`Element`](../core_components/elements.md#element) given a
[`LatticeSpace`](../core_components/spaces.md#latticespace) has one member on each site, so a distribution over $n$
activity values is an element on a lattice of $n$ sites. Its value `f` is the density at the activity of each member,
and the allowed values in `Annotated` keep it from going negative. The wealth of a society starts as a bell over nine
classes, centred on the middle class.

```python
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.all__sagemath_symbolics import RealSet

from skcomplex.systems import Element
from skcomplex.components.spaces import LatticeSpace


class WealthDensity(Element):
    def __init__(self, label, *, f: Annotated[float, RealSet.closed_open(0, oo)] = 0.0, space=None):
        super().__init__(label, space=space)
        self.f = f


classes = np.linspace(0.0, 1.0, 9)
profile = np.exp(-((classes - 0.5) ** 2) / 0.05)
wealth = WealthDensity('wealth', f=profile / profile.sum(), space=LatticeSpace(9, boundary='fixed'))
wealth.f.round(3).tolist()
```

The densities read 0.002, 0.019, 0.09, 0.231, 0.315, 0.231, 0.09, 0.019, and 0.002 from the poorest class to the
richest, and they sum to one. The activity values are the array `classes`, which the laws and the moments receive. A
population of several functional subsystems is several such elements.

## Encounters

An encounter is a meeting of a candidate particle at activity $h$ with a field particle at activity $k$. You say who
meets whom and where they end up, and `prepare` derives the equations. Traders exchange wealth, and cooperation moves
the candidate one class towards its partner while competition moves it one class away. A
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose rate is the form `bilinear` of
`skcomplex.components.laws.utils` gives the rate of the encounters and the table of their outcomes.

```python continuation
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import bilinear
from skcomplex.systems import System
from skcomplex.types import Role


def exchange_table(cooperation, competition):
    table = np.zeros((9, 9, 9))
    for candidate in range(9):
        for field in range(9):
            gap = int(np.sign(field - candidate))
            for outcome, probability in ((candidate + gap, cooperation), (candidate - gap, competition)):
                if gap and 0 <= outcome < 9:
                    table[candidate, field, outcome] += probability
            table[candidate, field, candidate] += 1 - table[candidate, field].sum()
    return table


class Exchange(Interaction):
    def __init__(self, label, *, population: Role = 'wealth', eta=1.0):
        super().__init__(label)
        self.population = population
        self.eta = eta

    def _prepare(self, s):
        super()._prepare(s)
        f = s.get_value(f'{self.population}.f')
        rate = bilinear(s.get_value('eta'), exchange_table(0.2, 0.3), f, f, conserved=True)
        self.laws_ = [DynamicLaw(target=f.diff(s.get_value('time')), rate=rate)]


economy = System(components=[wealth, Exchange('exchange')]).prepare()
densities = economy.simulate(horizon=np.arange(11) * 10.0).get_values('wealth.f')
densities.sum(axis=1)[[0, -1]].round(12).tolist(), densities[-1].round(3).tolist()
```

The total density stays at 1.0 from the start to the end, since every encounter moves a trader without creating one.
After 100 time units the wealth spreads to the two ends, with 0.173 in the poorest and the richest classes and 0.078 in
the middle class. Competition, at the probability 0.3, outweighs cooperation at 0.2, so the traders drift apart.

In `bilinear(rate, outcomes, first, second, conserved=True)` a candidate of the first density $f$ at activity $h$ meets
a particle of the second density $g$ at activity $k$ at the rate $\eta_{hk}$, and it ends at activity $i$ with the
probability $A_{hki}$. `prepare` derives the gain and loss equations

$$\frac{df_i}{dt} = \sum_{h,k} \eta_{hk} A_{hki} f_h g_k - f_i \sum_k \eta_{ik} g_k$$

so you never write them by hand. The form is the whole rate of its law, and the rate laws of one target add up. Rates
and probabilities are numbers or constant expressions, scalars or arrays, and only the nonzero probabilities enter the
compiled code. `prepare` raises a `ValidationError` when the probabilities of an encounter do not sum to one over the
outcomes, and names the candidate and field activities and the sum. Bilinear forms need rate laws, elements on a
lattice, and real values. A system with encounters has no exact Jacobian, so implicit solvers estimate it by finite
differences.

## The bilinear form

Without `conserved`, the form changes the target at the signed rate $r_{hk}$. A positive rate creates a particle without
removing one of the first density, at its activity or at an activity drawn from `outcomes`. A negative rate with the
first density as the target removes it. When the target is another density than the first, the candidate moves into
the target element, such as a cell that mutates into another subsystem.

Immune cells that meet tumour cells destroy them at the rate $0.5 f g$, where $f$ and $g$ are the two densities. A
negative rate on the first density, with no outcome table, is a loss.

```python continuation
class Killing(Interaction):
    def __init__(self, label, *, prey: Role = 'tumour', hunter: Role = 'immune', k=0.5):
        super().__init__(label)
        self.prey = prey
        self.hunter = hunter
        self.k = k

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.prey}.f').diff(s.get_value('time')),
                rate=bilinear(-s.get_value('k'), None, s.get_value(f'{self.prey}.f'), s.get_value(f'{self.hunter}.f')),
            )
        ]


tumour = Element('tumour', states={'f': 1.0}, space=LatticeSpace(1))
immune = Element('immune', states={'f': 0.4}, space=LatticeSpace(1))
body = System(components=[tumour, immune, Killing('killing')])
body.prepare().simulate(horizon=np.arange(2) * 5.0).get_values('tumour.f').round(3).tolist()
```

No law changes the density of the immune cells, so it is a constant, and the tumour falls from 1 to 0.368 after five
units of time, which is $e^{-0.5 \cdot 0.4 \cdot 5}$.

People shift their opinion after a conversation. Three classes hold the shares of people against, undecided, and for
a proposal, and a person who talks with someone of another class moves one class towards them with probability one
half. The form is conserved, so every person who leaves a class enters another.

```python continuation
class Persuasion(Interaction):
    def __init__(self, label, *, people: Role = 'opinions'):
        super().__init__(label)
        self.people = people

    def _prepare(self, s):
        super()._prepare(s)
        outcomes = np.zeros((3, 3, 3))
        for h in range(3):
            for k in range(3):
                outcomes[h, k, h + int(np.sign(k - h))] += 0.5
                outcomes[h, k, h] += 0.5
        f = s.get_value(f'{self.people}.f')
        self.laws_ = [
            DynamicLaw(target=f.diff(s.get_value('time')), rate=bilinear(1.0, outcomes, f, f, conserved=True))
        ]


opinions = Element('opinions', states={'f': [0.6, 0.1, 0.3]}, space=LatticeSpace(3))
debate = System(components=[opinions, Persuasion('persuasion')])
shares = debate.prepare().simulate(horizon=np.arange(2) * 10.0).get_values('opinions.f')
shares.round(3).tolist(), shares.sum(axis=1).round(12).tolist()
```

The shares move from 0.6, 0.1, and 0.3 to 0.338, 0.625, and 0.038, and their total stays 1. The undecided gain from both
sides, and the minority for the proposal shrinks most.

Particles of smoke coagulate when they collide. A cluster of $h + 1$ particles that meets a cluster of $k + 1$ merges
into a cluster of $h + k + 2$, so the equations of Smoluchowski are two forms on the same density. The gain is
`kernel / 2` into the merged class, and the loss is `-kernel` with no outcome table. The rate arrays leave out the
merges past the largest class, so the mass stays the same.

```python continuation
class Coagulation(Interaction):
    def __init__(self, label, *, particles: Role = 'clusters', kernel=1.0):
        super().__init__(label)
        self.particles = particles
        self.kernel = kernel

    def _prepare(self, s):
        super()._prepare(s)
        fits = (np.add.outer(np.arange(6), np.arange(6)) < 5).astype(float)
        merged = np.zeros((6, 6, 6))
        for h, k in zip(*np.nonzero(fits)):
            merged[h, k, h + k + 1] = 1.0
        n = s.get_value(f'{self.particles}.f')
        gain = bilinear(fits * s.get_value('kernel') / 2, merged, n, n)
        loss = bilinear(-fits * s.get_value('kernel'), None, n, n)
        derivative = n.diff(s.get_value('time'))
        self.laws_ = [DynamicLaw(target=derivative, rate=gain), DynamicLaw(target=derivative, rate=loss)]


clusters = Element('clusters', states={'f': [1.0, 0, 0, 0, 0, 0]}, space=LatticeSpace(6))
smoke = System(components=[clusters, Coagulation('coagulation')])
sizes = smoke.prepare().simulate(horizon=np.arange(2.0)).get_values('clusters.f')
sizes[-1].round(3).tolist(), round(float(sizes[-1] @ np.arange(1, 7)), 3)
```

After one unit of time the single particles fall to 0.445 and the pairs reach 0.148, the exact solutions
$(1 + t/2)^{-2}$ and $(t/2)(1 + t/2)^{-3}$ for a constant kernel, and the mass stays 1.

A conserved form needs its table of outcomes, because without one its gain and loss cancel, and the call raises a
`ValidationError`.

```python continuation
from sage.all__sagemath_symbolics import var

from skcomplex.errors import ValidationError

f, g = var('f g')
try:
    bilinear(1.0, None, f, g, conserved=True)
except ValidationError as error:
    message = str(error)
message
```

The message says that the conserved bilinear form of `f` has no outcome table, so its gain and loss cancel, and asks
for the outcome probabilities `B[h, k, i]`. The fix is an array `outcomes` of shape `(classes, classes, classes)`.

## External actions

A policy acts on the population from outside. A micro-scale action, such as a welfare policy that acts on the
transitions between wealth classes, is an encounter whose field role binds an element that no law changes. A macro-scale
action, such as a recruitment of security forces in proportion to the mean criminality, is a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) whose rate reads the moments of a distribution. The policy below
lifts the three poorest classes by one and taxes the three richest down by one, through encounters with a government of
fixed density one.

```python continuation
class Policy(Interaction):
    def __init__(self, label, *, population: Role = 'wealth', government: Role = 'government', tax=0.2):
        super().__init__(label)
        self.population = population
        self.government = government
        self.tax = tax

    def _prepare(self, s):
        super()._prepare(s)
        rates, table = np.zeros((9, 1)), np.zeros((9, 1, 9))
        for candidate in range(9):
            outcome = candidate + 1 if candidate < 3 else candidate - 1 if candidate >= 6 else candidate
            rates[candidate, 0] = float(outcome != candidate)
            table[candidate, 0, outcome] = 1.0
        form = bilinear(
            rates * s.get_value('tax'),
            table,
            s.get_value(f'{self.population}.f'),
            s.get_value(f'{self.government}.f'),
            conserved=True,
        )
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.population}.f').diff(s.get_value('time')), rate=form)]


government = Element('government', states={'f': 1.0}, space=LatticeSpace(1))
welfare = System(components=[wealth, government, Exchange('exchange'), Policy('policy')])
welfare.prepare().simulate(horizon=np.arange(11) * 10.0).get_values('wealth.f')[-1].round(3).tolist()
```

With the policy, the poorest and the richest classes fall from 0.173 to 0.049, and the wealth peaks at 0.19 in the
classes on either side of the middle. The middle class holds 0.168, since the policy moves no one into it from below or
above.

## Moments

The function `moment(expression, order, coordinates)` gives the moment $\sum_j c_j^r f_j$ of order $r$ over the members
of an element, with the coordinate $c_j$ of every member, here its wealth class. With `normalized=True` it divides by
the total density, so the normalized moment of order 1 is the mean activity, and with `central=True` it takes the
moment about the mean, so the central moment of order 2 is the variance. The moment of order 0 is the total density.
Each moment enters an `Observable`, which records it at every output time.

```python continuation
from skcomplex.types import Observable
from skcomplex.components.laws.utils import moment


def mean_wealth(s):
    return moment(s.f, 1, classes, normalized=True)


def wealth_variance(s):
    return moment(s.f, 2, classes, central=True)


observables = [
    Observable('mean_wealth', mean_wealth, group='wealth'),
    Observable('wealth_variance', wealth_variance, group='wealth'),
]
trajectory = economy.set_params(observables=observables).prepare().simulate(horizon=np.arange(11) * 10.0)
variance = trajectory.get_values('wealth_variance')
round(float(trajectory.get_values('mean_wealth')[-1]), 3), variance[[0, -1]].round(3).tolist()
```

The mean wealth ends at 0.5, since the exchange is symmetric about the middle class. The variance grows from 0.025 to
0.133 as the wealth spreads to the ends.

A moment is a [reduction](groups_of_many_elements.md) over the members of the element, so laws can read it as well as
observables. An observable of an element with many members receives the namespace of one member, and its function must
be defined at module level so that it pickles.

## The particle solver

`KineticSolver(n, dt)` runs the same laws with individual particles in place of densities, by direct simulation Monte
Carlo. It holds every density as counts of particles of one mass, with `n` particles for the largest initial density.

```python continuation
from skcomplex.engine.solvers import KineticSolver

particles = System(
    components=[wealth, Exchange('exchange')],
    solver=KineticSolver(n=20_000),
    random_state=0,
)
sampled = particles.prepare().simulate(horizon=np.arange(11) * 10.0)
round(float(np.abs(sampled.get_values('wealth.f')[-1] - densities[-1]).sum()), 2)
```

The final densities of the particles differ from those of the equations by 0.02 in total over the nine classes. In
every step of length $\Delta t$ a candidate particle at activity $h$ meets another with the probability
$1 - e^{-\lambda_h \Delta t}$, where $\lambda_h = \sum_k \eta_{hk} g_k$. It then picks its field activity and its
outcome in proportion to $\eta_{hk} A_{hki} g_k$. A proliferation adds a Poisson number of particles, and a destruction
removes a binomial number. The state holds the empirical densities, so the trajectories match the equations, and the
error falls as $1 / \sqrt{n}$. The welfare system, whose policy is an encounter too, runs on the solver as well.

```python continuation
policed = welfare.set_params(solver=KineticSolver(n=20_000)).prepare()
sampled = policed.set_params(random_state=0).prepare().simulate(horizon=np.arange(11) * 10.0)
sampled.get_values('wealth.f')[-1].round(2).tolist()
```

The particles give 0.05, 0.07, 0.11, 0.19, 0.17, 0.19, 0.11, 0.07, and 0.05, the densities of the equations to two
decimals. The solver runs rate laws made of bilinear forms on elements on a lattice. `prepare` raises a
`ValidationError` for any other rate law and lists the solvers that run it.

## Levels

One level of a system can feed another, from individual agents to their distribution and back. The analysis
`coarse_grain(source, over=values)` bins the values of the members of an element over given values. Every
member counts at the nearest value, so the densities sum to 1 and start a distribution on a lattice. A thousand traders
are drawn from the final distribution of the exchange and binned back.

```python continuation
from skcomplex.analysis import coarse_grain

profile = densities[-1] / densities[-1].sum()
wealths = classes[np.random.default_rng(0).choice(classes.size, size=1000, p=profile)]
traders = Element('traders', states={'w': wealths}, constants={'n_members': 1000})
density = coarse_grain(traders.states['w'], over=classes).field
binned = WealthDensity('wealth', f=density, space=LatticeSpace(classes.size, boundary='fixed'))
round(float(density.sum()), 6), round(float(density @ classes), 3), round(float(traders.states['w'].mean()), 3)
```

The binned densities sum to 1.0, and their mean wealth of 0.524 equals the mean wealth of the 1000 traders.
`coarse_grain` reads the start values of a group, as here, or a frame of a trajectory. The other way round, the line
that draws `wealths` samples members from the densities with NumPy. With a [co-simulation](../simulate.md#co-simulation)
one level runs in one nested system and feeds its moments to another.

The gallery holds larger kinetic systems, of [wealth under a welfare policy][welfare], of the [competition of tumour and
immune cells][immune], of [opinions][opinion], of an [evacuation][evacuation], and of [criminality][criminality]. The
evacuation holds a crowd on a network of rooms as an element on a two-dimensional lattice indexed by room and speed
class, whose walking encounters read the doors of the building.

[welfare]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/economics/econophysics/plot_kinetic_wealth_welfare.py
[immune]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/oncology/plot_immune_competition.py
[opinion]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/opinion_dynamics/plot_kinetic_opinion.py
[evacuation]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/crowds/plot_evacuation.py
[criminality]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/social/crowds/plot_criminality.py
