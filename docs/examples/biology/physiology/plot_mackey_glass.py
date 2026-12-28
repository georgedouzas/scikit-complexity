"""
# Mackey-Glass

Blood cells are produced with a delay after the signal that asks for them. With a delay of 17 days the delayed
feedback makes the concentration oscillate irregularly, a chaotic signal that never repeats.
"""

# %%
# The example builds `MackeyGlassSystem` with the delay `tau = 17` and runs it for 500 days. The observer saves every
# fourth frame with the default blueprint, whose primary view is the time series of the concentration.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import embedding
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class MackeyGlassElement(Element):
    """Blood cells of Mackey and Glass, with the number `x` of cells.

    Args:
        label:
            The label of the cells.

        x:
            The initial number of cells.
    """

    def __init__(self, label: str, *, x: Annotated[float, RealSet.closed_open(0, oo)] = 0.5) -> None:
        super().__init__(label)
        self.x = x


class MackeyGlassInteraction(Interaction):
    """Delayed production and loss of blood cells, `x' = beta x_tau / (1 + x_tau^n) - gamma x`.

    The production reads the number of cells `x_tau` a delay `tau` earlier.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells.

        beta:
            The rate of production.

        gamma:
            The rate of loss.

        n:
            The exponent of the feedback.

        tau:
            The delay of the production.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: float = 0.2,
        gamma: float = 0.1,
        n: float = 10.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 17.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.gamma = gamma
        self.n = n
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the delayed production and the loss of the cells.

        Args:
            context:
                The namespace of the cells, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        x = s.get_value(f'{self.target}.x')
        history = x(t=s.get_value('time') - s.get_value('tau'))
        self.laws_ = [
            DynamicLaw(
                target=x,
                rate=s.get_value('beta') * history * (1 - hill(history, 1, s.get_value('n')))
                - s.get_value('gamma') * x,
            ),
        ]


class MackeyGlassSystem(BaseSystem):
    """The Mackey-Glass equation of blood cell production.

    It is `x' = beta x(t - tau) / (1 + x(t - tau)^n) - gamma x`.

    It is periodic for `tau = 6` and chaotic for `tau = 17`. The history before the start is the initial value. The
    system has the concentration `cells.x`.

    Args:
        x:
            The initial concentration, also its history.

        beta:
            The production rate.

        gamma:
            The decay rate.

        n:
            The steepness of the production feedback.

        tau:
            The delay of production.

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
        - Mackey and Glass 1977
        - Erneux 2009
    """

    _topics = ('chaos', 'delay', 'physiology')

    def __init__(
        self,
        *,
        x: float = 0.5,
        beta: float = 0.2,
        gamma: float = 0.1,
        n: float = 10.0,
        tau: float = 17.0,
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
        self.x = x
        self.beta = beta
        self.gamma = gamma
        self.n = n
        self.tau = tau

    def _build_system(self) -> System:
        """Return the Mackey-Glass equation of blood cell production."""
        return System(
            self.label,
            components=[
                MackeyGlassElement('cells', x=self.x),
                MackeyGlassInteraction(
                    'production',
                    target='cells',
                    beta=self.beta,
                    gamma=self.gamma,
                    n=self.n,
                    tau=self.tau,
                ),
            ],
        )


SYSTEM = 'mackey_glass'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = MackeyGlassSystem(tau=17.0).prepare().simulate(horizon=np.arange(1001) * 0.5, observers=[observer])

# %%
# Periodic against chaotic
# ------------------------
# Plotting `x(t)` against `x(t - tau)` reconstructs the attractor. With `tau = 6` it should be one closed loop, a
# periodic orbit, while with `tau = 17` it should be a band of loops that never close, a strange attractor.

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, tau in zip(axes, [6.0, 17.0], strict=True):
    trajectory = MackeyGlassSystem(tau=tau).prepare().simulate(horizon=np.arange(2001) * 0.5)
    values = trajectory.get_values('cells.x')[trajectory.times > 200]
    vectors = embedding(values, delay=int(tau / 0.5), kind_params={'dimension': 2}).points
    ax.plot(vectors[:, 1], vectors[:, 0], linewidth=0.6)
    ax.set_xlabel('x(t)')
    ax.set_ylabel('x(t - tau)')
    ax.set_title(f'tau = {tau:.0f}: {"periodic" if tau < 10 else "chaotic"}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and for the short delay 6 the concentration keeps oscillating
# and stays positive.

check_system(MackeyGlassSystem(tau=17.0))

run = MackeyGlassSystem(tau=6.0).prepare().simulate(horizon=np.arange(301.0))
late = run.get_values('cells.x')[run.times > 150]
assert late.min() > 0
assert np.ptp(late) > 0.1
