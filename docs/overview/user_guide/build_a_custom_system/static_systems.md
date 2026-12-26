# Static systems

This page solves a system of equations that has no time axis, such as a dose-response curve, and sweeps its constants.
A system whose laws are only constraints of a [`StaticLaw`](../core_components/laws.md#staticlaw) is static: each
equation names its `over`, the state it solves for, and a run solves them once and gives one frame.

## Equations and sweeps

This section computes the surviving fraction of cells after a dose of radiation, by the linear-quadratic model
`exp(-0.3 D - 0.03 D^2)`, and sweeps the dose. The [`Element`](../core_components/elements.md#element) holds the
survival and the dose, and the interaction `radiation` sets the equation of the survival, so the survival is a state
and the dose a constant. A function builds the [`System`](../core_components/systems.md#system) from the dose, so the
experiment `sweep` can run it once per value.

```python
from sage.all__sagemath_symbolics import exp

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.experiments import sweep
from skcomplex.systems import System


def survive(s):
    survival, dose = s.target.survival, s.target.dose
    return [StaticLaw(constraint=survival == exp(-0.3 * dose - 0.03 * dose**2), over=survival)]


def dose_response(dose=2.0):
    cells = Element('cells', values={'survival': 0.0, 'dose': dose})
    return System(elements=[cells], interactions=[Interaction('radiation', roles={'target': 'cells'}, laws=survive)])


result = sweep(dose_response, {'dose': [0.0, 2.0]}, scoring={'survival': 'cells.survival'}, horizon=0.0)
result['score_survival'].round(4).tolist()
```

The survival is 1.0 without a dose and 0.4868 after a dose of 2. Each static run gives one score of the sweep. The
equations are solved in one of two ways.

- The compiler solves the equations with Sage when it finds a unique explicit solution, and `problem.equations` holds
  it.
- Otherwise `RootSolver` solves them with `scipy.optimize.root` and their exact Jacobian, from the initial state as the
  guess. It raises a `SolverError` that names the equations and the largest residual when the solve does not converge.

Equations combine across the components of a system.

- A target on a group gives one unknown per member, and reductions such as `reduction` couple the members.
- The equations of one target from every element and interaction add.
- A system without equations solves to its initial state, so its observables run on quenched states in one frame.

`prepare` raises a `ValidationError` with the code `equation-target` for an equation with no target, or with a target
that is not a state.

## Log-sum-exp

This section reduces over a group without overflow. `reduction(expression, kind='logsumexp')` reduces over the members
of a group like a sum, as `log sum_j exp(a_j)`, without overflow for values of any size. A system-level observable
cannot reach a group from another element. So a quantity built on it is the `constraint` of a `StaticLaw` on a scalar
element, read by an interaction that binds the group. The random energy system of Derrida computes its entropy this way,
from the energies of all the configurations of its spins. The energies are independent Gaussian numbers of variance
`N / 2` for `N` spins, one per member of the group `levels`.

```python
import numpy as np
from sage.all__sagemath_symbolics import exp

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.systems import System

n_spins = 12
energies = np.random.default_rng(0).normal(0.0, np.sqrt(n_spins / 2), 2**n_spins)


def average(s):
    weight = -s.energy / s.temperature
    log_partition = reduction(weight, kind='logsumexp', over=s.levels)
    energy = reduction(s.energy * exp(weight - log_partition), over=s.levels)
    entropy = (log_partition + energy / s.temperature) / n_spins
    return [StaticLaw(constraint=s.target.entropy == entropy, over=s.target.entropy)]


sums = Interaction(
    'sums',
    roles={'target': 'ensemble', 'levels': 'levels'},
    constants={'temperature': 2.0, 'energy': energies},
    per_member={'energy': 'levels'},
    laws=average,
)
levels, ensemble = Element('levels', n_members=2**n_spins), Element('ensemble', values={'entropy': 0.0})
trajectory = System(elements=[levels, ensemble], interactions=[sums]).prepare().simulate(horizon=1.0)
round(float(trajectory.get_values('ensemble.entropy')[0]), 4)
```

With 12 spins at temperature 2.0, the entropy per spin is 0.6309. The [random energy][random-energy] script of the
gallery compares it with the exact entropy at every temperature.

Quenched disorder, randomness drawn once and then held fixed, is drawn when the system builds its components. So a
system class draws it from its `random_state`, and a disorder average sweeps the `random_state` as an axis of `sweep`.
The `replicates` of `ensemble` share one draw of the disorder and vary only the dynamics.

## Contact clusters

This section measures the clusters that points form when they touch. The analysis `clusters(points, kind=...,
radius=...)` reads the positions of points, joins those closer than twice the radius, and measures their clusters. A
cluster spans along `axis` when it holds points within the radius of both faces of the space.

```python
from skcomplex.analysis import clusters

clusters([[0, 0], [1, 0], [5, 5]], kind='sizes', radius=0.6).sizes.tolist()
```

The first two points lie one apart, less than twice the radius 0.6, so they form a cluster of size 2. The third point
stands alone.

[random-energy]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/physics/statistical_mechanics/plot_random_energy.py
