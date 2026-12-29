"""
# Core and periphery vasculature

Under a weekly anti-angiogenic infusion the starved tumour recruits few vessels, so its radius stays near 13 mm and its
live cells grow only to about `3 10^4` in two months, against about `10^11` without treatment.
"""

# %%
# The example builds `VascularCorePeripherySystem` with its default schedule, a one-day infusion of 5 mg/kg/day every
# week, from the initial state of the book of Padmanabhan, Meskin, and Al Moustafa (2021), a sparse tumour of radius 13
# mm without vessels. The system is stiff, so it runs with LSODA. The observer saves every frame with the default
# blueprint, whose primary view is the time series of the radius, the cells, the vascular volumes, and the inhibitor.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, pi

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import logistic, pulse_train
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable

INHIBITOR_CLEARANCE = math.log(2) / 3.9


VASCULAR_CORE_PERIPHERY_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-08, atol=1e-08)


class VascularCorePeripherySystem(DynamicalSystem):
    """A tumour with a live core, a live periphery, and a necrotic core.

    Each compartment is fed by its own vasculature.

    The radius grows once the periphery is dense, cells pass from the periphery to the core as it grows, and core cells
    die when the core vasculature is too sparse. Starved cells release angiogenic factor, which grows both vascular
    compartments, and the inhibitor lowers the angiogenesis by `exp(-xi_e U)`. The book writes the radius, core volume,
    and tumour volume as increments. They are read as rates, so the increment of the radius is `dAr/dt` and the others
    follow from it per unit time, which is how the bi-compartmental system of Csercsik et al. advances. The book does
    not give the density `Vx` of the surrounding vasculature, which is set to the reference vascular fraction `rv_ref`,
    nor a schedule, which is a one-day infusion of 5 mg/kg/day every week. The other constants and the initial state
    are the book's, the clearance `du` is `log(2) / 3.9` per day, lengths are in mm, volumes in mm³, time in days, and
    the inhibitor in mg/kg. The system has the radius `tumour.Ar`, the cells `tumour.Ac`, `tumour.Ap`, and `tumour.An`,
    the vascular volumes `tumour.Vbc` and `tumour.Vbp`, and the inhibitor `tumour.U`.

    Args:
        Vx:
            The vascular density of the surrounding tissue.

        xi_e:
            The efficiency of the inhibitor.

        du:
            The clearance rate of the inhibitor.

        dose:
            The infusion rate during a dose, 0 for no treatment.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Csercsik et al. 2017
    """

    _topics = ('anti-angiogenic therapy', 'ode', 'angiogenesis', 'necrosis', 'dosing')

    def __init__(
        self,
        *,
        Vx: float = 0.005,
        xi_e: float = 0.8,
        du: float = INHIBITOR_CLEARANCE,
        dose: float = 5.0,
        period: float = 7.0,
        width: float = 1.0,
        start: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = VASCULAR_CORE_PERIPHERY_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='tumour',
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
        self.Vx = Vx
        self.xi_e = xi_e
        self.du = du
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'Ar': 13.0,
            'Ac': 3.0,
            'Ap': 495.0,
            'An': 0.0,
            'Vbc': 0.0,
            'Vbp': 0.0,
            'U': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'r1': 1.2,
            'r2': 12.0,
            'r3': 0.06,
            'm': 1.0,
            'a1': 1.0,
            'p1': 1.0,
            'p2': 400000.0,
            'p3': 0.2,
            'p4': 0.45,
            'p_g': 400000.0,
            'kappa1': 0.17,
            'kappa2': -45000.0,
            'kappa3': -0.04,
            'kappa4': -0.06,
            'kappa_g': 55000.0,
            'theta1': 0.3,
            'theta2': 0.3,
            'beta': 1.2,
            'xi_e': self.xi_e,
            'rv_ref': 0.005,
            'Vx': self.Vx,
            'du': self.du,
            'dose': self.dose,
        }

    def _get_equations(self) -> Equations:
        """Return the growth of the radius, the balances, and the inhibitor kinetics."""
        return {
            'Ar': self._get_growth,
            'Ac': lambda s: self._transfer(s) * s.get_value('tumour.Ap') - self._get_necrosis(s),
            'Ap': lambda s: -self._transfer(s) * s.get_value('tumour.Ap') + self._get_proliferation(s),
            'An': self._get_necrosis,
            'Vbc': lambda s: self._get_internalization(s) + self._get_angiogenesis(s),
            'Vbp': lambda s: s.get_value('Vx') * self._get_volume_increment(s)
            - self._get_internalization(s)
            + self._get_angiogenesis(s),
            'U': lambda s: self._get_infusion(s) - s.get_value('du') * s.get_value('tumour.U'),
        }

    def _get_ratio(self, s: SimpleNamespace) -> Expression:
        """Return `ratio` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_core_ratio(s.get_value('tumour.Ar'))

    def _get_core(self, s: SimpleNamespace) -> Expression:
        """Return `core` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(self._get_ratio(s) * s.get_value('tumour.Ar'))

    def _get_periphery(self, s: SimpleNamespace) -> Expression:
        """Return `periphery` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(s.get_value('tumour.Ar')) - self._get_core(s)

    def _get_density(self, s: SimpleNamespace) -> Expression:
        """Return `density` from the namespace of an equation."""
        return s.get_value('tumour.Ap') / self._get_periphery(s)

    def _get_growth(self, s: SimpleNamespace) -> Expression:
        """Return `growth` from the namespace of an equation."""
        return s.get_value('r1') * logistic(self._get_density(s), s.get_value('p_g'), s.get_value('kappa_g'))

    def _get_core_increment(self, s: SimpleNamespace) -> Expression:
        """Return `core_increment` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(
            self._get_ratio(s) * (s.get_value('tumour.Ar') + self._get_growth(s)),
        ) - self._get_core(s)

    def _get_volume_increment(self, s: SimpleNamespace) -> Expression:
        """Return `volume_increment` from the namespace of an equation."""
        return VascularCorePeripherySystem._get_ball(
            s.get_value('tumour.Ar') + self._get_growth(s),
        ) - VascularCorePeripherySystem._get_ball(
            s.get_value('tumour.Ar'),
        )

    def _transfer(self, s: SimpleNamespace) -> Expression:
        """Return `transfer` from the namespace of an equation."""
        return self._get_core_increment(s) / self._get_periphery(s)

    def _get_core_nutrient(self, s: SimpleNamespace) -> Expression:
        """Return `core_nutrient` from the namespace of an equation."""
        return s.get_value('tumour.Vbc') / (self._get_core(s) * s.get_value('rv_ref'))

    def _get_periphery_nutrient(self, s: SimpleNamespace) -> Expression:
        """Return `periphery_nutrient` from the namespace of an equation."""
        return s.get_value('tumour.Vbp') / (self._get_periphery(s) * s.get_value('rv_ref'))

    def _get_necrosis(self, s: SimpleNamespace) -> Expression:
        """Return `necrosis` from the namespace of an equation."""
        return (
            s.get_value('m')
            * logistic(self._get_core_nutrient(s), s.get_value('p3'), s.get_value('kappa3')) ** s.get_value('theta1')
            * s.get_value('tumour.Ac')
        )

    def _get_proliferation(self, s: SimpleNamespace) -> Expression:
        """Return `proliferation` from the namespace of an equation."""
        return (
            s.get_value('r2')
            * logistic(self._get_periphery_nutrient(s), s.get_value('p1'), s.get_value('kappa1'))
            * logistic(self._get_density(s), s.get_value('p2'), s.get_value('kappa2'))
            * s.get_value('tumour.Ap')
        )

    def _get_signal(self, s: SimpleNamespace) -> Expression:
        """Return `signal` from the namespace of an equation."""
        return logistic(self._get_core_nutrient(s), s.get_value('p4'), s.get_value('kappa4')) ** s.get_value('theta2')

    def _get_angiogenesis(self, s: SimpleNamespace) -> Expression:
        """Return `angiogenesis` from the namespace of an equation."""
        return (
            s.get_value('a1')
            * exp(-s.get_value('xi_e') * s.get_value('tumour.U'))
            * self._get_signal(s)
            * s.get_value('tumour.Vbp')
        )

    def _get_internalization(self, s: SimpleNamespace) -> Expression:
        """Return `internalization` from the namespace of an equation."""
        return (
            s.get_value('r3')
            * s.get_value('tumour.Ar') ** s.get_value('beta')
            * self._transfer(s)
            * s.get_value('tumour.Vbp')
        )

    def _get_infusion(self, s: SimpleNamespace) -> Expression:
        """Return `infusion` from the namespace of an equation."""
        return s.get_value('dose') * pulse_train(s.get_value('time'), self.period, self.width, start=self.start)

    @staticmethod
    def _get_ball(radius: Expression) -> Expression:
        """Return the volume of a ball of a radius."""
        return 4 * pi * radius**3 / 3

    @staticmethod
    def _get_core_ratio(radius: Expression) -> Expression:
        """Return the core-periphery ratio of a tumour radius.

        The ratio is `(1 / (1 + exp((0.5 - Ar) / 0.333)))^2.2 - 0.15`.
        """
        return logistic(radius, 0.5, 0.333) ** 2.2 - 0.15


SYSTEM = 'vascular_core_periphery'

solver = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-8)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    VascularCorePeripherySystem(solver=solver).prepare().simulate(horizon=np.arange(121) * 0.5, observers=[observer])
)

# %%
# Treated and untreated tumours
# -----------------------------
# Untreated, the vessels the starved cells recruit should feed the periphery, the live cells should grow by orders of
# magnitude, and the radius should expand once the periphery is dense. Under the inhibitor the vessels and the live
# cells should stay orders of magnitude lower and the radius close to its initial 13 mm.

treated = trajectory
untreated = VascularCorePeripherySystem(dose=0.0, solver=solver).prepare().simulate(horizon=np.arange(121) * 0.5)
fig, (cells, vessels) = plt.subplots(1, 2, figsize=(10, 4))
for trajectory, name in ((untreated, 'untreated'), (treated, 'treated')):
    cells.semilogy(
        trajectory.times,
        trajectory.get_values('tumour.Ap') + trajectory.get_values('tumour.Ac'),
        label=f'live cells, {name}',
    )
    cells.semilogy(
        trajectory.times,
        trajectory.get_values('tumour.An').clip(1e-3),
        linestyle=':',
        label=f'necrotic, {name}',
    )
    vessels.semilogy(trajectory.times, trajectory.get_values('tumour.Vbp').clip(1e-6), label=f'periphery, {name}')
    vessels.semilogy(
        trajectory.times,
        trajectory.get_values('tumour.Vbc').clip(1e-6),
        linestyle=':',
        label=f'core, {name}',
    )
cells.set_xlabel('time (days)')
cells.set_ylabel('cells')
cells.set_title('The inhibitor holds the cells down')
cells.legend()
vessels.set_xlabel('time (days)')
vessels.set_ylabel('vascular volume (mm³)')
vessels.set_title('The inhibitor prunes the vasculature')
vessels.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, necrosis only accumulates, and the inhibitor keeps the radius,
# the cells, and the vessels far lower.

check_system(VascularCorePeripherySystem(solver=solver))

STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-8)


def _run_stiff(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF).prepare().simulate(np.arange(round(until / dt) + 1) * dt)


untreated = _run_stiff(VascularCorePeripherySystem(dose=0.0), until=60.0, dt=1.0)
treated = _run_stiff(VascularCorePeripherySystem(), until=60.0, dt=1.0)
assert np.all(np.diff(untreated.get_values('tumour.An')) >= 0)
for column in ('tumour.Ar', 'tumour.Ap', 'tumour.Vbp'):
    assert treated.get_values(column)[-1] < 0.5 * untreated.get_values(column)[-1]
assert (
    treated.get_values('tumour.Ap')[-1] + treated.get_values('tumour.Ac')[-1]
    < 1e-3 * untreated.get_values('tumour.Ap')[-1]
)
