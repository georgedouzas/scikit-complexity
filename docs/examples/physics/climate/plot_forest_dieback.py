"""
# Forest dieback

A tropical forest keeps its soil cool. When the ambient temperature rises, losing trees warms the soil, which slows the
growth of the remaining trees, and beyond a tipping temperature the forest dies back to bare soil.
"""

# %%
# The forest starts at the cover `v = 0.8` at the ambient temperature of 30 degrees and settles on its stable cover.
# The default blueprint shows the cover over 200 years.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from shared.checks import check_system
from shared.physics.forests import ForestCoverElement, ForestGrowthInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class ForestDiebackSystem(BaseSystem):
    """The forest dieback model of the Amazon.

    The cover tips to bare soil when the ambient temperature rises.

    The cover follows `v' = g v (1 - v) - gamma v`, with the growth rate `g = g0 (1 - ((T - Topt) / beta)²)` at the
    local temperature `T = Tv + a (1 - v)`. Losing forest warms the soil, which lowers the growth and loses more forest,
    a positive feedback. Bare soil `v = 0` is always a fixed point, and the forest survives at the root of `(1 - v) g(v)
    = gamma`. For the defaults the forest and bare soil are both stable for ambient temperatures between about 32.5 and
    34.7 degrees, the bistable range of a hysteresis loop, and the forest dies beyond it. The system has the vegetation
    cover `forest.v`.

    Args:
        v:
            The initial vegetation cover, between 0 and 1.

        Tv:
            The ambient temperature under full forest cover, in degrees Celsius.

        g0:
            The largest growth rate.

        beta:
            The half width of the growth rate against the temperature.

        Topt:
            The optimal temperature of growth.

        a:
            The warming of bare soil over forest.

        gamma:
            The disturbance rate.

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
        - Van Nes et al. 2014
        - Bury, Bauch, and Anand 2019
        - Liu and Bauch 2023
    """

    _topics = ('tipping points', 'vegetation', 'bistability', 'hysteresis', 'ode')

    def __init__(
        self,
        *,
        v: float = 0.8,
        Tv: float = 30.0,
        g0: float = 2.0,
        beta: float = 10.0,
        Topt: float = 28.0,
        a: float = 5.0,
        gamma: float = 0.2,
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
        self.v = v
        self.Tv = Tv
        self.g0 = g0
        self.beta = beta
        self.Topt = Topt
        self.a = a
        self.gamma = gamma

    def _build_system(self) -> System:
        """Return the system of the forest and the growth of its cover."""
        growth = ForestGrowthInteraction(
            'growth',
            target='forest',
            Tv=self.Tv,
            a=self.a,
            g0=self.g0,
            beta=self.beta,
            Topt=self.Topt,
            gamma=self.gamma,
        )
        return System(
            self.label,
            elements=[ForestCoverElement('forest', v=self.v)],
            interactions=[growth],
        )


SYSTEM = 'forest_dieback'

system = ForestDiebackSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.5, observers=[observer])

# %%
# Hysteresis of the cover
# -----------------------
# Every run starts from a dense forest, `v = 0.9`, or a sparse one, `v = 0.1`, and records the cover after 300 years.
# Between about 32.5 and 34.7 degrees the two starts should end differently, the dense forest surviving and the
# sparse one dying, a bistable range, while above it every forest should die.

temperatures = np.linspace(26.0, 36.0, 41)
fig, ax = plt.subplots(figsize=(6, 4))
for start, marker in [(0.9, 'o'), (0.1, 'x')]:
    final = [
        np.ravel(
            ForestDiebackSystem(v=start, Tv=t).prepare().simulate(horizon=np.arange(301.0)).get_values('forest.v'),
        )[-1]
        for t in temperatures
    ]
    ax.plot(temperatures, final, marker, label=f'start at v = {start}')
ax.axvspan(32.5, 34.7, color='grey', alpha=0.2, label='bistable range')
ax.set_xlabel('ambient temperature (degrees Celsius)')
ax.set_ylabel('cover after 300 years')
ax.set_title('Forest dieback and its hysteresis')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the forest settles on the root of its balance, and at
# 33.5 degrees a dense forest survives while a sparse one dies.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(ForestDiebackSystem())
root = brentq(lambda v: (1 - v) * (1 - 0.01 * (30.0 - 23 - 5 * v) ** 2) - 0.1, 0.5, 0.99)
v = _series(_run(ForestDiebackSystem(), 200.0, 0.5), 'forest.v')[0]
assert abs(v[-1] - root) <= 1e-6
final = {
    (temperature, start): _series(_run(ForestDiebackSystem(v=start, Tv=temperature), 300.0, 0.5), 'forest.v')[0][-1]
    for temperature in (33.5, 35.0)
    for start in (0.1, 0.9)
}
assert final[33.5, 0.9] > 0.5
assert final[33.5, 0.1] < 1e-3
assert final[35.0, 0.9] < 1e-3
