"""
# Assembly growth

Objects of each assembly index are discovered by joining objects one step below them. Without selection every object
ever built is reused and the deeper levels fill exponentially fast, while selection, reusing only a few objects, slows
the discovery of new objects.
"""

# %%
# The example builds `AssemblyGrowthSystem` with ten assembly levels and no selection, and the observer saves every
# frame with the default blueprint, whose primary view is the time series of the levels.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import shift_member
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role


class AssemblyLevelElement(Element):
    """Objects of one assembly index.

    They are discovered from the objects one assembly step below them.

    In a group ordered by assembly index, an `AssemblyDiscoveryInteraction` grows the objects of index `a + 1` as
    `dN_{a+1}/dt = k (N_a)^alpha`, Eq. (3) of Sharma et al. (2022), where the first member reads the constant pool
    `N_0` of building blocks. The selectivity `alpha = 1` reuses every object built before, and `alpha < 1` only a
    subset, the signature of selection.

    Args:
        label:
            The label of the level or of the group of levels.

        N:
            The initial number of objects.

        n_members:
            The number of levels, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        N: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.N = N


class AssemblyDiscoveryInteraction(Interaction):
    """Discovery of the objects of every assembly level from the level below, `dN_{a+1}/dt = k (N_a)^alpha`.

    The rate `k` and the selectivity `alpha` are the same for every level, an `AssemblyLevelElement`, and the first
    level is discovered from the pool of building blocks `N0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of levels, ordered by assembly index.

        N0:
            The number of building blocks below the first level.

        k:
            The rate of discovery.

        alpha:
            The selectivity of reuse.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        N0: float = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.closed(0, 1)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.N0 = N0
        self.k = k
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the discovery of the objects of every level from the level below.

        Args:
            context:
                The namespace of the group of levels.
        """
        super()._prepare(context)
        levels = context.target
        below = shift_member(levels.N, -1, boundary='fixed', fill=self.N0)
        self.laws_: list[BaseLaw] = [RateLaw(levels.N, context.k * below**context.alpha)]


class AssemblyGrowthSystem(BaseSystem):
    """The numbers of objects at successive assembly indices.

    Each level is discovered from the level below.

    The objects of assembly index `a + 1` grow as `dN_{a+1}/dt = k (N_a)^alpha` from a constant pool of building blocks.
    Without selection, `alpha = 1`, every object built before is reused and `N_a(t) = (k t)^a / a!`, the exponential
    expansion of the assembly possible. Selection, `alpha < 1`, reuses only a subset, so the discovery of new objects
    slows down and the deeper levels fill far later. The system has the numbers `levels.N` of the group `levels`,
    ordered by assembly index from 1.

    Args:
        levels:
            The number of assembly indices above the building blocks.

        k:
            The rate of discovery.

        alpha:
            The selectivity of reuse, 1 for no selection.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Sharma et al. 2023
    """

    _topics = ('assembly theory', 'selection', 'open-ended evolution', 'ode')

    def __init__(
        self,
        *,
        levels: int = 10,
        k: float = 1.0,
        alpha: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.levels = levels
        self.k = k
        self.alpha = alpha

    def _build_system(self) -> System:
        """Return the system of the numbers of objects at successive assembly indices."""
        group = AssemblyLevelElement('levels', n_members=self.levels)
        discovery = AssemblyDiscoveryInteraction('discovery', target='levels', k=self.k, alpha=self.alpha)
        return System(self.label, elements=[group], interactions=[discovery])


SYSTEM = 'assembly_growth'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = AssemblyGrowthSystem().prepare().simulate(horizon=np.arange(101) * 0.1, observers=[observer])

# %%
# Selection slows discovery
# -------------------------
# Without selection the levels should follow `N_a = (k t)^a / a!`, and selection, `alpha < 1`, should leave the deep
# levels far emptier.

fig, ax = plt.subplots(figsize=(8, 4.5))
for alpha in (1.0, 0.7, 0.4):
    run = AssemblyGrowthSystem(alpha=alpha).prepare().simulate(horizon=np.arange(101) * 0.1)
    ax.semilogy(range(1, 11), run.get_values('levels.N')[-1], 'o-', label=f'alpha = {alpha}')
ax.semilogy(range(1, 11), [10**a / math.factorial(a) for a in range(1, 11)], 'k--', label='(k t)^a / a!')
ax.set_xlabel('assembly index a')
ax.set_ylabel('objects N_a at t = 10')
ax.set_title('Selection slows the expansion of the assembly space')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and without selection the levels follow the Poisson expansion
# `(k t)^a / a!`, which selection slows.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=ScipyODESolver(rtol=1e-10, atol=1e-12)).prepare().simulate(_frames(until, dt))


check_system(AssemblyGrowthSystem())
free = _run_precise(AssemblyGrowthSystem(levels=6), 5, dt=0.5).get_values('levels.N')[-1]
np.testing.assert_allclose(free, [5**a / math.factorial(a) for a in range(1, 7)], rtol=1e-6)
selected = _run_precise(AssemblyGrowthSystem(levels=6, alpha=0.5), 5, dt=0.5).get_values('levels.N')[-1]
assert np.all(selected[1:] < free[1:])
