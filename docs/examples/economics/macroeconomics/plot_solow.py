"""
# Solow growth

Capital per worker grows when saving out of output exceeds depreciation, but output has diminishing returns to
capital, so growth slows and capital settles at a steady state where the two balance. Whatever the starting capital,
every economy with the same saving rate converges to the same steady state.
"""

# %%
# The production function is `y = k^alpha` with `alpha = 0.3`, the saving rate is `s = 0.2` and the depreciation rate
# `delta = 0.05`, so the steady state is `k* = (s / delta)^(1 / (1 - alpha))`, about 7.25. The economy starts with one
# unit of capital per worker, and the blueprint shows its approach to `k*`.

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
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class EconomyElement(Element):
    """Economy described by its capital per worker.

    Args:
        label:
            The label of the economy.

        k:
            The initial capital per worker.
    """

    def __init__(
        self,
        label: str,
        *,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.k = k


class SolowGrowthInteraction(Interaction):
    """Solow growth of the capital per worker `k` of a target.

    It follows `dk/dt = s * k**alpha - delta * k`, the saving of a Cobb-Douglas output minus depreciation.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the economy.

        s:
            The saving rate.

        alpha:
            The output elasticity of capital.

        delta:
            The depreciation rate.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.3,
        delta: Annotated[float, RealSet.open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s = s
        self.alpha = alpha
        self.delta = delta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `s * k**alpha - delta * k` of the capital per worker as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        k = context.target.k
        self.laws_: list[BaseLaw] = [RateLaw(k, context.s * k**context.alpha - context.delta * k)]


class SolowSystem(BaseSystem):
    """An economy whose capital per worker approaches its steady state.

    It approaches through saving and depreciation. The system has the economy `economy`.

    Args:
        k:
            The initial capital per worker.

        s:
            The saving rate.

        alpha:
            The capital share of output.

        delta:
            The depreciation rate.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Solow 1956
    """

    _topics = ('growth', 'ode')

    def __init__(
        self,
        *,
        k: float = 1.0,
        s: float = 0.2,
        alpha: float = 0.3,
        delta: float = 0.05,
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
        self.k = k
        self.s = s
        self.alpha = alpha
        self.delta = delta

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        return System(
            self.label,
            elements=[EconomyElement('economy', k=self.k)],
            interactions=[
                SolowGrowthInteraction('growth', target='economy', s=self.s, alpha=self.alpha, delta=self.delta),
            ],
        )


SYSTEM = 'solow'
ALPHA, DELTA, UNTIL = 0.3, 0.05, 150

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SolowSystem(k=1.0, s=0.2).prepare().simulate(observers=[observer], horizon=np.arange(151.0))

# %%
# Exact convergence and the golden rule
# -------------------------------------
# With `z = k^(1 - alpha)` the Solow equation becomes linear, `dz/dt = (1 - alpha) (s - delta z)`, so `z` relaxes to
# `s / delta` at the rate `(1 - alpha) delta`. Simulations from several starting capitals should follow this exact
# solution. Across saving rates, steady-state consumption `(1 - s) k*^alpha` should peak at the golden rule `s =
# alpha`.


def exact(k0, s, times):
    """Return the closed-form capital per worker of the Solow system."""
    z = s / DELTA + (k0 ** (1 - ALPHA) - s / DELTA) * np.exp(-(1 - ALPHA) * DELTA * times)
    return z ** (1 / (1 - ALPHA))


fig, (paths, golden) = plt.subplots(1, 2, figsize=(10, 4))
for index, k0 in enumerate((1.0, 4.0, 12.0)):
    trajectory = SolowSystem(k=k0, s=0.2).prepare().simulate(horizon=np.arange(151.0))
    paths.plot(
        trajectory.times[::5],
        trajectory.get_values('economy.k')[::5],
        'o',
        ms=3,
        color=f'C{index}',
        label=f'k(0) = {k0}',
    )
    paths.plot(trajectory.times, exact(k0, 0.2, trajectory.times), color=f'C{index}', lw=0.8)
paths.axhline((0.2 / DELTA) ** (1 / (1 - ALPHA)), color='grey', linestyle=':', label='k*')
paths.set_xlabel('time t')
paths.set_ylabel('capital per worker k')
paths.set_title('Simulated (dots) and exact (lines) paths')
paths.legend()
savings = np.linspace(0.05, 0.9, 18)
final = [
    (SolowSystem(k=1.0, s=s).prepare().simulate(horizon=np.arange(401.0)).get_values('economy.k')[-1]) for s in savings
]
grid = np.linspace(0.02, 0.95, 200)
golden.plot(savings, (1 - savings) * np.array(final) ** ALPHA, 'o', label='simulation at t = 400')
golden.plot(grid, (1 - grid) * (grid / DELTA) ** (ALPHA / (1 - ALPHA)), 'k', lw=0.8, label='(1 - s) k*^alpha')
golden.axvline(ALPHA, color='C3', linestyle='--', label='s = alpha')
golden.set_xlabel('saving rate s')
golden.set_ylabel('steady-state consumption per worker')
golden.set_title('The golden rule')
golden.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and Solow capital approaches `(s / delta) ** (1 / (1 - alpha))`.

check_system(SolowSystem(k=1.0, s=0.2))

s, alpha, delta = 0.3, 0.4, 0.1
country = System(
    elements=[EconomyElement('country', k=1.0)],
    interactions=[SolowGrowthInteraction('solow', target='country', s=s, alpha=alpha, delta=delta)],
)
capital = country.prepare().simulate(horizon=np.arange(31) * 10.0).get_values('country.k')[-1]
assert math.isclose(capital, (s / delta) ** (1 / (1 - alpha)), rel_tol=1e-3)
