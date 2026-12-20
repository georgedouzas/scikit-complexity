"""
# Skipper-Schabel-Wilcox log-kill

Weekly doses of chemotherapy cut the tumour by a fixed fraction, and the tumour regrows between doses, so its size
falls in a sawtooth.
"""

# %%
# The example builds `SkipperLogKillSystem`: a tumour of a million cells grows at the breast cancer rate of 0.223 a day,
# and a one-day dose every week kills at the rate 2. The observer saves every second frame with the default blueprint,
# whose primary view is the time series of the number of cells.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.oncology_growth import LogKillInteraction
from shared.biology.populations import ExponentialGrowthInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class SkipperLogKillSystem(BaseSystem):
    """The log-kill system of an exponentially growing tumour.

    Every dose kills a fixed fraction of the tumour.

    The tumour follows `dn/dt = r n - a n U(t)`, where the exposure `U` is `dose` for `width` days every `period` days.
    Every dose lowers `log n` by `a dose width`, whatever the size, and the tumour regrows between doses. The growth
    rate is the exponential fit to breast cancer, per day. The system has the cells `tumour.x`.

    Args:
        n:
            The initial number of cells.

        r:
            The growth rate.

        a:
            The kill rate per unit of exposure.

        dose:
            The exposure during a dose.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Skipper, Schabel, and Wilcox 1964
    """

    _topics = ('chemotherapy', 'ode', 'log kill', 'dosing')

    def __init__(
        self,
        *,
        n: float = 1000000.0,
        r: float = 0.223,
        a: float = 2.0,
        dose: float = 1.0,
        period: float = 7.0,
        width: float = 1.0,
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
        self.n = n
        self.r = r
        self.a = a
        self.dose = dose
        self.period = period
        self.width = width

    def _build_system(self) -> System:
        """Return the system of the log-kill system."""
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[
                ExponentialGrowthInteraction('growth', target='tumour', r=self.r),
                LogKillInteraction(
                    'kill',
                    target='tumour',
                    a=self.a,
                    dose=self.dose,
                    period=self.period,
                    width=self.width,
                ),
            ],
        )


SYSTEM = 'skipper_log_kill'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = SkipperLogKillSystem().prepare().simulate(horizon=np.arange(421) * 0.1, observers=[observer])

# %%
# Logarithmic steps
# -----------------
# Every week the logarithm of the tumour changes by the same amount, the growth `7 r` minus the kill `a dose width`,
# whatever the size of the tumour. The weekly changes should all equal `7 * 0.223 - 2 = -0.439`.

times, cells = trajectory.times, trajectory.get_values('tumour.x')
weeks = np.isin(np.round(times, 6), 7.0 * np.arange(7))
steps = np.diff(np.log(cells[weeks]))
fig, (curve, change) = plt.subplots(1, 2, figsize=(10, 4))
curve.semilogy(times, cells)
curve.set_xlabel('time (days)')
curve.set_ylabel('tumour cells')
curve.set_title('Each dose cuts the tumour by a fixed fraction')
change.bar(np.arange(1, len(steps) + 1), steps)
change.axhline(7 * 0.223 - 2.0, color='black', linestyle='--', label='7 r - a dose width')
change.set_xlabel('week')
change.set_ylabel('change of log(n) over the week')
change.set_title('Equal logarithmic steps')
change.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Equal doses on a non-growing tumour each lower its logarithm by
# `a dose width`.

check_system(SkipperLogKillSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


run = _run_precise(SkipperLogKillSystem(n=1e6, r=0.0, a=2.0, dose=1.0, period=7.0, width=1.0), until=35.0, dt=1.0)
starts = np.log(run.get_values('tumour.x')[np.isin(run.times, 7.0 * np.arange(6))])
assert np.allclose(np.diff(starts), -2.0, atol=1e-6)
