"""
# Norton-Simon Gompertzian cell kill

A Gompertzian tumour approaches its capacity until chemotherapy starts on day 42, and then every dose shrinks it and it
regrows quickly, since a smaller Gompertzian tumour grows faster.
"""

# %%
# The example builds `NortonSimonSystem`: a tumour of 100 mm³ grows towards 1964 mm³, and from day 42 a one-day dose
# every three weeks kills at the rate 1. The observer saves every second frame with the default blueprint, whose primary
# view is the time series of the volume.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.oncology_growth import GompertzGrowthInteraction, LogKillInteraction
from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class NortonSimonSystem(BaseSystem):
    """The Norton-Simon system of a Gompertzian tumour under a dose schedule.

    The schedule kills the tumour in proportion to its size.

    The tumour follows `dn/dt = r n log(K / n) - a n U(t)`. A Gompertzian tumour regrows faster the smaller it is, so a
    dose that shrinks it is followed by fast regrowth, and the schedule settles on a cycle below the capacity. The
    system has the volume `tumour.x`.

    Args:
        n:
            The initial volume.

        r:
            The rate at which the growth slows.

        K:
            The carrying capacity.

        a:
            The kill rate per unit of exposure.

        dose:
            The exposure during a dose.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

        start:
            The time of the first dose.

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
        - Norton and Simon 1977
    """

    _topics = ('chemotherapy', 'ode', 'log kill', 'Gompertz', 'dosing')

    def __init__(
        self,
        *,
        n: float = 100.0,
        r: float = 0.0719,
        K: float = 1964.0,
        a: float = 1.0,
        dose: float = 1.0,
        period: float = 21.0,
        width: float = 1.0,
        start: float = 42.0,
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
        self.K = K
        self.a = a
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start

    def _build_system(self) -> System:
        """Return the system of the Norton-Simon system."""
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[
                GompertzGrowthInteraction('growth', target='tumour', r=self.r, K=self.K),
                LogKillInteraction(
                    'kill',
                    target='tumour',
                    a=self.a,
                    dose=self.dose,
                    period=self.period,
                    width=self.width,
                    start=self.start,
                ),
            ],
        )


SYSTEM = 'norton_simon'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = NortonSimonSystem().prepare().simulate(horizon=np.arange(301) * 0.5, observers=[observer])

# %%
# Regrowth after a dose
# ---------------------
# Between doses the per capita growth rate is `r log(K / n)`, which is larger the smaller the tumour. The rate measured
# from the simulation should lie on this line, and the doses should show as dips below it.

times, volume = trajectory.times, trajectory.get_values('tumour.x')
r, K = 0.0719, 1964.0
rate = np.gradient(np.log(volume), times)
fig, (curve, kinetics) = plt.subplots(1, 2, figsize=(10, 4))
curve.plot(times, volume)
curve.axhline(K, color='grey', linestyle=':', label='carrying capacity')
curve.set_xlabel('time (days)')
curve.set_ylabel('volume (mm³)')
curve.set_title('Doses every three weeks from day 42')
curve.legend()
kinetics.plot(volume, rate, '.', markersize=3, label='simulated')
grid = np.linspace(volume.min(), K, 100)
kinetics.plot(grid, r * np.log(K / grid), '--', color='black', label='r log(K / n)')
kinetics.set_xlabel('volume (mm³)')
kinetics.set_ylabel('per capita growth rate (1 / day)')
kinetics.set_title('Smaller tumours regrow faster')
kinetics.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. A Gompertzian tumour regrows faster right after a dose than
# before it, at a smaller size.

check_system(NortonSimonSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


run = _run_precise(NortonSimonSystem(), until=63.0, dt=0.5)
times, n = run.times, run.get_values('tumour.x')
rate = np.gradient(np.log(n), times)
before, after = rate[np.isclose(times, 41.5)][0], rate[np.isclose(times, 44.0)][0]
assert n[np.isclose(times, 43.0)][0] < n[np.isclose(times, 42.0)][0]
assert after > before
