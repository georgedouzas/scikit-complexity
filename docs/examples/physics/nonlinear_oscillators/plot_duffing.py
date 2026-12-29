"""
# Duffing

A forced, damped particle in a double-well potential never settles: it hops irregularly between the two wells at
`x = -1` and `x = 1`, and the stroboscopic picture of its motion is a folded strange attractor.
"""

# %%
# The constants are the classic chaotic ones, `delta = 0.3`, `alpha = -1`, `beta = 1`, `gamma = 0.5`,
# `omega = 1.2`. The default blueprint shows the position and the velocity as time series over the whole run of about
# forty forcing periods.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.analysis import section
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class DuffingSystem(DynamicalSystem):
    """The forced Duffing oscillator, chaotic here.

    The oscillator is `x'' = -delta x' - alpha x - beta x^3 + gamma cos(omega t)`.

    The system has the displacement `duffing.x` of order 2 and its velocity `duffing.x'`.

    Args:
        x:
            The initial displacement.

        v:
            The initial velocity.

        delta:
            The damping.

        alpha:
            The linear stiffness, negative for a double well.

        beta:
            The cubic stiffness.

        gamma:
            The amplitude of the forcing.

        omega:
            The angular frequency of the forcing.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Duffing 1918
        - Trzaska 2023
    """

    _topics = ('chaos', 'ode', 'second order', 'forcing')

    def __init__(
        self,
        *,
        x: float = 1.0,
        v: float = 0.0,
        delta: float = 0.3,
        alpha: float = -1.0,
        beta: float = 1.0,
        gamma: float = 0.5,
        omega: float = 1.2,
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
            element='duffing',
            label=label,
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
        self.v = v
        self.delta = delta
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.omega = omega

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'x': self.x,
            "x'": self.v,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'delta': self.delta,
            'alpha': self.alpha,
            'beta': self.beta,
            'gamma': self.gamma,
            'omega': self.omega,
        }

    def _get_equations(self) -> Equations:
        """Return the components of the system, built from its model constants."""
        label = self._get_element_label()
        return {
            "x''": lambda s: (
                -s.get_value('delta') * s.get_value(f'{label}.x', order=1)
                - s.get_value('alpha') * s.get_value(f'{label}.x')
                - s.get_value('beta') * s.get_value(f'{label}.x') ** 3
                + s.get_value('gamma') * cos(s.get_value('omega') * s.get_value('time'))
            ),
        }


SYSTEM = 'duffing'

system = DuffingSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=16)
trajectory = system.prepare().simulate(horizon=np.arange(4001) * 0.05, observers=[observer])

# %%
# Stroboscopic section
# --------------------
# Sampling the state once per forcing period `2π / ω` removes the drive from the picture. A periodic response would
# leave a few isolated points, while the chaotic Duffing oscillator should fill a folded, layered set, Ueda's strange
# attractor, with points in both wells.

points = section(
    DuffingSystem(),
    kind='stroboscopic',
    kind_params={'period': 2 * math.pi / 1.2, 'n_points': 3000, 'n_transient': 50},
)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(points.values['duffing.x'], points.values["duffing.x'"], ',', color='black', alpha=0.6)
ax.set_xlabel('x')
ax.set_ylabel("x'")
ax.set_title('Stroboscopic section: a strange attractor')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(DuffingSystem())
