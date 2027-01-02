# Static systems

A system whose laws are only constraints of a [`StaticLaw`](../core_components/laws.md#staticlaw) is static. It has no
time axis. Each equation names its `over`, the state it solves for, and a run solves the equations once and gives one
frame.

## Equations and sweeps

The linear-quadratic model of radiobiology gives the fraction of cells that survive a dose $D$ of radiation as

$$S = e^{-0.3 D - 0.03 D^2}$$

The interaction `radiation` sets this equation for the survival, so the survival is a state and the dose a constant.
The experiment `sweep` runs the system once for each dose through the nested param `cells__dose`.

```python
from sage.all__sagemath_symbolics import exp

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.experiments import sweep
from skcomplex.systems import System


def survive(s):
    survival, dose = s.get_value('cells.survival'), s.get_value('cells.dose')
    return [StaticLaw(constraint=survival == exp(-0.3 * dose - 0.03 * dose**2), over=survival)]


cells = Element('cells', states={'survival': 0.0}, constants={'dose': 2.0})
tissue = System(components=[cells, Interaction('radiation', laws=survive)])
result = sweep(tissue, {'cells__dose': [0.0, 2.0]}, scoring={'survival': 'cells.survival'}, horizon=0.0)
result['score_survival'].round(4).tolist()
```

All the cells survive without a dose, and 48.68% survive a dose of 2. Each static run gives one score of the sweep.

When Sage finds a unique explicit solution of the equations, `prepare` keeps it in `equations_`.

```python continuation
tissue.prepare().equations_
```

The survival is solved as `e^(-3/100*cells.dose^2 - 3/10*cells.dose)`. When no explicit solution exists, `RootSolver`
solves the equations with `scipy.optimize.root` and their exact Jacobian, starting from the start values of the
states. It raises a `SolverError` that names the equations and the largest residual when the solve does not converge.

Equations combine across the components of a system. A target on a group gives one unknown per member, and reductions
such as `reduction` couple the members. The equations that several elements and interactions give for one target add
up. A system without equations solves to its start values, so its observables read them in one frame.

`prepare` raises a `ValidationError` with the code `equation-target` for an equation without a target, or with a
target that is not a state.

## Log-sum-exp

`reduction(expression, kind='logsumexp')` reduces over the members of a group like a sum, as
$\log \sum_j e^{a_j}$, and does not overflow for values of any size.

The random energy model of Derrida gives each of the $2^N$ configurations of $N$ spins an independent Gaussian energy
of variance $N / 2$. Its entropy per spin needs the log of the partition function, a sum of $2^N$ exponentials. An
observable of the system cannot reach the members of a group, so the entropy is the `constraint` of a `StaticLaw` on
a scalar element `average`, and the interaction binds both `average` and the group `levels`, with one energy per
member.

```python
from skcomplex.types import PerMember
import numpy as np
from sage.all__sagemath_symbolics import exp

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System

n_spins = 12
energies = np.random.default_rng(0).normal(0.0, np.sqrt(n_spins / 2), 2**n_spins)


def entropy_law(s):
    weight = -s.get_value('energy') / s.get_value('temperature')
    log_partition = reduction(weight, kind='logsumexp', over=s.get_value('levels'))
    energy = reduction(s.get_value('energy') * exp(weight - log_partition), over=s.get_value('levels'))
    entropy = (log_partition + energy / s.get_value('temperature')) / n_spins
    return [StaticLaw(constraint=s.get_value('average.entropy') == entropy, over=s.get_value('average.entropy'))]


sums = Interaction(
    'sums',
    constants={'temperature': 2.0, 'energy': PerMember('levels', energies)},
    laws=entropy_law,
)
levels, average = Element('levels', constants={'n_members': 2**n_spins}), Element('average', states={'entropy': 0.0})
trajectory = System(components=[levels, average, sums]).prepare().simulate(horizon=1.0)
round(float(trajectory.get_values('average.entropy')[0]), 4)
```

With 12 spins at temperature 2, the entropy per spin is 0.6309. The [random energy][random-energy] script of the
gallery compares it with the exact entropy at every temperature.

Quenched disorder is randomness drawn once and then held fixed, such as these energies. A system class draws it from
its `random_state` when it builds its components, so an average over the disorder sweeps `random_state` as an axis of
`sweep`. The `replicates` of the experiment `ensemble` share one draw of the disorder and vary only the dynamics.

The clusters that touching points form are measured by the analysis `clusters`, described under
[contact clusters](networks.md#contact-clusters) on the networks page.

[random-energy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_random_energy.py
