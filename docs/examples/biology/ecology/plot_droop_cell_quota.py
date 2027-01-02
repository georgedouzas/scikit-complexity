"""
# Droop cell-quota growth

The biomass first falls while the cells fill their nutrient quota, and grows once the quota is high enough for the
growth rate to exceed the death rate.
"""

# %%
# The example builds `DroopCellQuotaSystem`: algae start at their minimum quota, where they cannot grow, in a medium
# whose uptake fills the quota to twice the minimum, with a death rate of 0.45 a day. The observer saves every frame
# with the default blueprint, whose primary view is the time series of the quota and the biomass.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class DroopCellQuotaSystem(DynamicalSystem):
    """The Droop system of a phytoplankton that grows on its stored nutrient.

    The growth rate of the phytoplankton follows the nutrient stored in its cells.

    The growth rate `r_inf (1 - q / Q)` rises with the quota `Q` and saturates at `r_inf`. Under a constant external
    nutrient the quota settles at `Q* = q + v / r_inf`, where `v = vmax R / (g + R)` is the uptake, and the biomass then
    grows exponentially at `r_inf (1 - q / Q*) - d`. The book gives no values for this system, so the defaults are in
    units of the minimum quota, the maximum growth rate, and the half saturation, with time in days. The system has the
    quota `algae.Q` and the biomass `algae.P`.

    Args:
        Q:
            The initial cell quota.

        P:
            The initial biomass.

        r_inf:
            The growth rate for an infinite quota.

        q:
            The minimum quota, at which growth stops.

        vmax:
            The maximum uptake rate.

        g:
            The external nutrient at which the uptake is half its maximum.

        R:
            The external nutrient concentration.

        d:
            The death rate.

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
        - Droop 1973
    """

    _topics = ('population growth', 'ode', 'nutrient', 'cell quota', 'phytoplankton')

    def __init__(
        self,
        *,
        Q: float = 1.5,
        P: float = 1.0,
        r_inf: float = 1.0,
        q: float = 1.0,
        vmax: float = 2.0,
        g: float = 1.0,
        R: float = 1.0,
        d: float = 0.1,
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
            element='algae',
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
        self.Q = Q
        self.P = P
        self.r_inf = r_inf
        self.q = q
        self.vmax = vmax
        self.g = g
        self.R = R
        self.d = d

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'Q': self.Q,
            'P': self.P,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'r_inf': self.r_inf,
            'q': self.q,
            'vmax': self.vmax,
            'g': self.g,
            'R': self.R,
            'd': self.d,
        }

    def _get_equations(self) -> Equations:
        """Return the uptake and dilution of the quota and the growth and death of biomass."""
        return {
            'Q': lambda s: s.get_value('vmax') * s.get_value('R') / (s.get_value('g') + s.get_value('R'))
            - self._get_growth(s) * s.get_value('algae.Q'),
            'P': lambda s: (self._get_growth(s) - s.get_value('d')) * s.get_value('algae.P'),
        }

    def _get_growth(self, s: SimpleNamespace) -> Expression:
        """Return `growth` from the namespace of an equation."""
        return s.get_value('r_inf') * (1 - s.get_value('q') / s.get_value('algae.Q'))


SYSTEM = 'droop_cell_quota'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = DroopCellQuotaSystem(Q=1.0, d=0.45).prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# Quota equilibrium
# -----------------
# The quota settles at `Q* = q + v / r_inf = 2`, where the uptake `v = vmax R / (g + R) = 1` balances the dilution by
# growth. The biomass then grows exponentially at `r_inf (1 - q / Q*) - d = 0.05` a day.

times = trajectory.times
fig, (quota, biomass) = plt.subplots(1, 2, figsize=(10, 4))
quota.plot(times, trajectory.get_values('algae.Q'), label='simulated')
quota.axhline(2.0, color='black', linestyle='--', label='Q*')
quota.set_xlabel('time (days)')
quota.set_ylabel('cell quota')
quota.set_title('The quota fills to its equilibrium')
quota.legend()
biomass.semilogy(times, trajectory.get_values('algae.P'), label='simulated')
late = times >= 10
exponential = trajectory.get_values('algae.P')[late][0] * np.exp(0.05 * (times[late] - times[late][0]))
biomass.semilogy(times[late], exponential, '--', color='black', label='rate 0.05')
biomass.set_xlabel('time (days)')
biomass.set_ylabel('biomass')
biomass.set_title('The biomass recovers and grows')
biomass.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the quota settles while the biomass grows at the rate of
# the Droop model.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    return _simulate(system, solver, until=until, dt=dt, random_state=0)


check_system(DroopCellQuotaSystem(Q=1.0, d=0.45))

# Check that the quota settles at `q + v / r_inf` and the biomass grows at `r_inf (1 - q / Q*) - d`.
trajectory = _run_seeded(DroopCellQuotaSystem(), until=40.0, dt=0.5)
quota = 1.0 + 2.0 * 1.0 / (1.0 + 1.0) / 1.0
assert abs(trajectory.get_values('algae.Q')[-1] - quota) < 1e-6
late = trajectory.times >= 30.0
slope = np.polyfit(trajectory.times[late], np.log(trajectory.get_values('algae.P')[late]), 1)[0]
assert abs(slope - (1.0 * (1 - 1.0 / quota) - 0.1)) < 1e-6
