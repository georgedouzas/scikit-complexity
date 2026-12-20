"""
# Finite-time blow-up

Hyperbolic growth `x' = x²` looks tame at first, slower than an exponential, but every doubling takes half the time of
the previous one, and the state diverges at the finite time `t* = 1 / x0`: a singularity reached in finite time.
"""

# %%
# The run starts at `x = 1` with `p = 2`, so the singularity is at `t* = 1`, and stops at `t = 0.99`, where the exact
# solution `x = 1 / (1 - t)` reaches 100. The default blueprint shows `x` as a time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class FiniteTimeBlowUpInteraction(Interaction):
    """The laws of hyperbolic growth `x' = a x^p`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` the flow moves.

        a:
            The growth coefficient.

        p:
            The growth exponent.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'growth',
        a: float = 1.0,
        p: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        a, p = context.a, context.p
        self.laws_: list[BaseLaw] = [
            RateLaw(x, a * x**p),
        ]


class FiniteTimeBlowUpSystem(BaseSystem):
    """Hyperbolic growth `x' = a x^p`.

    For p > 1 the growth diverges at the finite time `x0^(1 - p) / (a (p - 1))`.

    The system has the state `growth.x`.

    Args:
        x:
            The initial value, positive.

        a:
            The growth coefficient.

        p:
            The growth exponent.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Forrest 2018
    """

    _topics = ('ode', 'singularity', 'hyperbolic growth')

    def __init__(
        self,
        *,
        x: float = 1.0,
        a: float = 1.0,
        p: float = 2.0,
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
        self.a = a
        self.p = p

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('growth', values={'x': self.x})],
            interactions=[FiniteTimeBlowUpInteraction('finite_time_blow_up', target='growth', a=self.a, p=self.p)],
        )


SYSTEM = 'finite_time_blow_up'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = FiniteTimeBlowUpSystem().prepare().simulate(observers=[observer], horizon=np.arange(991) * 0.001)

# %%
# Approach to the singularity
# ---------------------------
# The exact solution `x = ((p - 1)(t* - t))^(-1 / (p - 1))` diverges as a power of the time left, with
# `t* = 1 / (p - 1)` for `x0 = 1` and `a = 1`. Plotted against `t* - t` on log-log axes, runs for `p = 1.5`, 2, and 3
# should follow straight lines of slopes -2, -1, and -1/2.

fig, ax = plt.subplots(figsize=(6, 4.5))
for p in (1.5, 2.0, 3.0):
    singular = 1 / (p - 1)
    trajectory = (
        FiniteTimeBlowUpSystem(p=p)
        .prepare()
        .simulate(horizon=np.arange(0.0, 0.999 * singular + singular / 2000 / 2, singular / 2000))
    )
    remaining = singular - trajectory.times
    (line,) = ax.loglog(remaining, trajectory.get_values('growth.x'), label=f'p = {p}')
    ax.loglog(remaining, ((p - 1) * remaining) ** (-1 / (p - 1)), ':', color='black')
ax.set_xlabel(r'time left to the singularity $t^* - t$')
ax.set_ylabel('x')
ax.set_title('Power-law divergence (dotted: exact solutions)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the flow follows its exact solution towards the
# singularity.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(FiniteTimeBlowUpSystem())

# Check that `x' = x²` follows `x0 / (1 - x0 t)` towards its singularity at `t = 1 / x0`.
np.testing.assert_allclose(
    _run(FiniteTimeBlowUpSystem(x=1.0), 0.9, dt=0.05).get_values('growth.x')[-1],
    10.0,
    rtol=0.0001,
    atol=0.0,
)
