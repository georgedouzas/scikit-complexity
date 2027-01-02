"""
# Trastuzumab and paclitaxel against HER2+ breast cancer

The antibody binds the receptors at once, and from day 2 the tumour cells grow toward their carrying capacity at half
their rate, while the paclitaxel accumulates in the cells.
"""

# %%
# The example builds `HER2TargetedTherapySystem` with the culture of Jarrett et al.: 35,000 cells, counted in millions,
# under a free antibody and a free paclitaxel from day 1. The observer saves every frame with the default blueprint,
# whose primary view is the time series of the cells, the bound antibody, and the internalized paclitaxel.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable

HER2_TARGETED_THERAPY_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-08, atol=1e-10)


class HER2TargetedTherapySystem(DynamicalSystem):
    """HER2+ breast cancer cells under trastuzumab and paclitaxel.

    The model includes antibody binding and drug uptake.

    The free antibody and the free paclitaxel are drivers held at their levels from their doses on. The antibody binds
    the receptors, which are in excess, so the bound antibody rises to the free antibody, and from the time `t_a` on it
    lowers the growth rate to `r (1 - a1 Ab)`. The paclitaxel enters the cells and briefly lowers the carrying capacity.
    The cytotoxicity falls from one at the dose, so `t_p` is the dose time. The book's units cannot hold 35,000 cells
    with a capacity of 0.67, so cells are counted in millions and the antibody in millions of molecules. The dose levels
    and times are a choice. Time is in days. The system has the cells `tumour.A`, the bound antibody `tumour.Ab`, and
    the internalized paclitaxel `tumour.Pin`.

    Args:
        A:
            The initial number of cells, in millions.

        antibody:
            The level of free antibody from its dose on.

        paclitaxel:
            The level of free paclitaxel from its dose on, in pmol.

        t_antibody:
            The time of the antibody dose.

        t_a:
            The time from which the bound antibody inhibits proliferation.

        t_p:
            The time of the paclitaxel dose.

        sigma:
            The synergy of the two drugs, 1 for none.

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
        - Jarrett et al. 2019
    """

    _topics = ('chemotherapy', 'targeted therapy', 'combination therapy', 'HER2', 'antibody', 'ode')

    def __init__(
        self,
        *,
        A: float = 0.035,
        antibody: float = 0.2,
        paclitaxel: float = 2.0,
        t_antibody: float = 1.0,
        t_a: float = 2.0,
        t_p: float = 1.0,
        sigma: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = HER2_TARGETED_THERAPY_SOLVER,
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
        self.A = A
        self.antibody = antibody
        self.paclitaxel = paclitaxel
        self.t_antibody = t_antibody
        self.t_a = t_a
        self.t_p = t_p
        self.sigma = sigma

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'A': self.A,
            'Ab': 0.0,
            'Pin': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'r': 0.83,
            'kc': 0.67,
            'a1': 2.51,
            'a2': 23.0,
            'gamma_p': 6.35,
            'sigma': self.sigma,
            'theta_ab': 8.78,
            'theta_r': 1940000.0,
            'alpha_p': 0.68,
            'antibody': self.antibody,
            'paclitaxel': self.paclitaxel,
        }

    def _get_equations(self) -> Equations:
        """Return the tumour growth, the antibody binding, and the paclitaxel uptake."""
        return {'A': self._get_growth, 'Ab': self._get_binding, 'Pin': self._get_uptake}

    def _get_growth(self, s: SimpleNamespace) -> Expression:
        """Return the logistic growth of the cells, slowed by the antibody and capped by the paclitaxel."""
        inhibition = where(s.get_value('time') > self.t_a, s.get_value('a1') * s.get_value('tumour.Ab'), 0)
        cytotoxicity = where(
            s.get_value('time') >= self.t_p,
            s.get_value('sigma')
            * s.get_value('a2')
            * exp(-s.get_value('gamma_p') * (s.get_value('time') - self.t_p))
            * s.get_value('tumour.Pin'),
            0,
        )
        return (
            s.get_value('r')
            * (1 - inhibition)
            * (1 - s.get_value('tumour.A') / (s.get_value('kc') - cytotoxicity))
            * s.get_value('tumour.A')
        )

    def _get_binding(self, s: SimpleNamespace) -> Expression:
        """Return the binding of the free antibody to the receptors while it is present."""
        free_antibody = where(s.get_value('time') >= self.t_antibody, s.get_value('antibody'), 0)
        binding = (
            s.get_value('theta_ab')
            * (free_antibody - s.get_value('tumour.Ab'))
            * (s.get_value('theta_r') * s.get_value('tumour.A') - s.get_value('tumour.Ab'))
        )
        return where(free_antibody > 0, binding, 0)

    def _get_uptake(self, s: SimpleNamespace) -> Expression:
        """Return the uptake of the free paclitaxel into the cells while it is present."""
        free_paclitaxel = where(s.get_value('time') >= self.t_p, s.get_value('paclitaxel'), 0)
        return where(
            free_paclitaxel > 0,
            s.get_value('alpha_p') * (free_paclitaxel - s.get_value('tumour.Pin')) * s.get_value('tumour.A'),
            0,
        )


SYSTEM = 'her2_targeted_therapy'
SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    HER2TargetedTherapySystem(solver=SOLVER).prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])
)

# %%
# Logistic growth at a lowered rate
# ---------------------------------
# The bound antibody equals the free antibody of 0.2, so from day 2 the growth rate is `r (1 - a1 Ab) = 0.41` a day
# instead of 0.83. The treated tumour should follow the logistic curve of that rate, and lag behind the untreated one.

untreated = (
    HER2TargetedTherapySystem(antibody=0.0, paclitaxel=0.0, solver=SOLVER)
    .prepare()
    .simulate(horizon=np.arange(201) * 0.05)
)
treated = trajectory
times, cells = treated.times, treated.get_values('tumour.A')
after = times >= 2.0
rate = 0.83 * (1 - 2.51 * 0.2)
logistic = 0.67 / (1 + (0.67 / cells[after][0] - 1) * np.exp(-rate * (times[after] - 2.0)))
fig, (growth, drugs) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(untreated.times, untreated.get_values('tumour.A'), label='untreated')
growth.plot(times, cells, label='trastuzumab and paclitaxel')
growth.plot(times[after], logistic, '--', color='black', label='logistic at rate 0.41')
growth.set_xlabel('time (days)')
growth.set_ylabel('cells (millions)')
growth.set_title('The antibody halves the growth rate')
growth.legend()
drugs.plot(times, treated.get_values('tumour.Ab'), label='bound antibody')
drugs.plot(times, treated.get_values('tumour.Pin'), label='internalized paclitaxel (pmol)')
drugs.set_xlabel('time (days)')
drugs.set_ylabel('amount')
drugs.set_title('Binding is fast and uptake is slow')
drugs.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The bound antibody reaches the free antibody and slows logistic growth to `r (1 - a1 Ab)` in closed form.

PRECISE = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-6)


def _run(system, until, dt, solver=None):
    """Return the trajectory of a system, prepared and simulated with a solver if given."""
    system = system if solver is None else system.set_params(solver=solver)
    return system.prepare().simulate(np.arange(round(until / dt) + 1) * dt)


check_system(HER2TargetedTherapySystem(solver=SOLVER))
run = _run(HER2TargetedTherapySystem(antibody=0.2, paclitaxel=0.0), until=10.0, dt=0.05, solver=PRECISE)
times, A = run.times, run.get_values('tumour.A')
assert np.allclose(run.get_values('tumour.Ab')[times >= 1.5], 0.2, rtol=1e-6)
after = times >= 2.0
rate, start = 0.83 * (1 - 2.51 * 0.2), A[after][0]
exact = 0.67 / (1 + (0.67 / start - 1) * np.exp(-rate * (times[after] - 2.0)))
assert np.allclose(A[after], exact, rtol=1e-5)
