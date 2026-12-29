"""
# Van der Pol ice ages

Ice volume `x` builds up slowly over a long glacial, then the climate state `y` flips and the ice collapses in a fast
termination: a relaxation oscillation with the sawtooth shape of the glacial cycles of the last million years.
"""

# %%
# The example builds `VanDerPolIceAgesSystem` with the time scale separation `alpha = 30`, the asymmetry
# `beta = 0.75`, and no orbital forcing, and runs for 400 kyr. The default blueprint shows `x` and `y` in one time
# series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, pi

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class VanDerPolIceAgesInteraction(Interaction):
    """Van der Pol relaxation of the ice volume and the climate, paced by the orbital forcing.

    The slow ice volume `x` and the fast climate state `y` of the target follow `tau x' = -(y + beta + gamma F(t))` and
    `tau y' = -alpha (y^3/3 - y - x)`, where `F(t) = cos(2 pi t/23) + cos(2 pi t/41)` stands for precession and
    obliquity, with time in thousands of years.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the climate.

        alpha:
            The time-scale separation of the fast climate state.

        beta:
            The asymmetry of the cycle, between build-up and termination.

        gamma:
            The strength of the orbital forcing.

        tau:
            The time scale, in thousands of years.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: float = 30.0,
        beta: float = 0.75,
        gamma: float = 0.0,
        tau: float = 35.09,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the slow ice volume and the fast climate.

        Args:
            context:
                The namespace of the climate, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, y, t = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value('time'),
        )
        forcing = cos(2 * pi * t / 23) + cos(2 * pi * t / 41)
        self.laws_ = [
            DynamicLaw(
                target=x.diff(t),
                rate=-(y + context.get_value('beta') + context.get_value('gamma') * forcing) / context.get_value('tau'),
            ),
            DynamicLaw(
                target=y.diff(t),
                rate=-context.get_value('alpha') * (y**3 / 3 - y - x) / context.get_value('tau'),
            ),
        ]


class VanDerPolIceAgesSystem(BaseSystem):
    """Glacial cycles as a Van der Pol relaxation oscillator.

    The oscillator is optionally paced by orbital forcing.

    Time is in thousands of years. The slow variable `x` stands for ice volume and the fast variable `y` for the climate
    state, with `tau x' = -(y + beta + gamma F(t))` and `tau y' = -alpha (y^3/3 - y - x)`, where `F(t) = cos(2 pi t/23)
    + cos(2 pi t/41)` stands for precession and obliquity. For `|beta| < 1` the unforced oscillator has a relaxation
    limit cycle of slow ice build-up and fast terminations, and `gamma` sets how strongly the orbit paces it. The system
    has the states `climate.x` and `climate.y`.

    Args:
        x:
            The initial ice volume.

        y:
            The initial climate state.

        alpha:
            The time-scale separation of the fast climate state.

        beta:
            The asymmetry of the cycle, between build-up and termination.

        gamma:
            The strength of the orbital forcing.

        tau:
            The time scale, in thousands of years.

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
        - De Saedeleer, Crucifix, and Wieczorek 2013
        - Datseris and Parlitz 2022
    """

    _topics = ('ode', 'limit cycle', 'relaxation oscillator', 'ice ages', 'paleoclimate')

    def __init__(
        self,
        *,
        x: float = 0.0,
        y: float = 1.0,
        alpha: float = 30.0,
        beta: float = 0.75,
        gamma: float = 0.0,
        tau: float = 35.09,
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
        self.y = y
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.tau = tau

    def _build_system(self) -> System:
        """Return the system of the climate and its relaxation oscillation."""
        relaxation = VanDerPolIceAgesInteraction(
            'relaxation',
            target='climate',
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            tau=self.tau,
        )
        return System(
            self.label,
            components=[Element('climate', states={'x': self.x, 'y': self.y}), relaxation],
        )


SYSTEM = 'van_der_pol_ice_ages'

system = VanDerPolIceAgesSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(801) * 0.5, observers=[observer])

# %%
# Slow manifold and fast jumps
# ----------------------------
# With a large `alpha`, `y` stays on the outer branches of the cubic nullcline `x = y^3 / 3 - y` while `x` drifts
# slowly, and jumps across between the branches at its folds `x = -2/3` and `x = 2/3`. The limit cycle should hug the
# outer branches and cross between them almost horizontally.

settled = trajectory.times > 100
grid = np.linspace(-2.3, 2.3, 300)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(grid**3 / 3 - grid, grid, color='gray', linestyle='--', label='nullcline x = y^3 / 3 - y')
ax.plot(
    trajectory.get_values('climate.x')[settled],
    trajectory.get_values('climate.y')[settled],
    linewidth=2,
    label='limit cycle',
)
ax.set_xlim(-1.5, 1.5)
ax.set_xlabel('ice volume x')
ax.set_ylabel('climate state y')
ax.set_title('Slow drift along the branches, fast terminations')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the unforced ice-age oscillator settles on a
# relaxation cycle of about 100 thousand years.

check_system(VanDerPolIceAgesSystem())
cycle = VanDerPolIceAgesSystem().prepare().simulate(horizon=np.arange(801) * 0.5)
climate = np.asarray(cycle.get_values('climate.y'), dtype=float)
cycle_times = np.asarray(cycle.times)
crossings = cycle_times[np.flatnonzero((climate[:-1] < 0) & (climate[1:] >= 0))]
assert len(crossings) >= 3
assert np.allclose(np.diff(crossings), 100.0, rtol=0.05)
