"""
# Induced drug resistance

Under a constant dose the drug kills the sensitive cells, and the resistant cells, which the drug itself induces, grow
to fill the tumour's capacity.
"""

# %%
# The example builds `DrugResistanceSwitchingSystem` with the constants of the book of Padmanabhan, Meskin, and Al
# Moustafa (2021): a spontaneous resistance rate of 10^-6, a resistance induced at the rate 0.01 per unit of dose, and a
# resistant population that grows at a fifth of the rate of the sensitive one. The observer saves every frame with the
# default blueprint, whose primary view is the time series of the three populations.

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


class DrugResistanceSwitchingSystem(DynamicalSystem):
    """Sensitive cells and cells resistant by mutation or by a phenotype switch.

    The switch is reversible, and the cells are under a dose.

    The drug kills the sensitive cells, so the resistant cells, which grow slower, take the tumour over. Resistance is
    acquired spontaneously at the rates `m1` and `m2` and induced by the drug at the rates `alpha_m` and `alpha_p` per
    unit of dose, and switched cells return to sensitivity at the rate `m5`. Time and the cells are dimensionless, the
    carrying capacity being 1. The book gives values only for the two-population system of Greene, Sanchez-Tapia, and
    Sontag, its Table 3.5, which is this system without switched cells. The defaults are that system, with the induced
    rate `alpha_m = 0.01` of the table and an effective dose of 1, so switching is off until `m2`, `alpha_p`, or `m5` is
    set. The system has the cells `tumour.S`, `tumour.Rm`, and `tumour.Rp`.

    Args:
        S:
            The initial sensitive cells, the resistant cells starting at 0.

        u:
            The effective dose.

        m1:
            The rate of spontaneous resistance by mutation.

        m2:
            The rate of spontaneous resistance by phenotype switching.

        alpha_m:
            The rate per unit of dose of resistance induced by mutation.

        alpha_p:
            The rate per unit of dose of resistance induced by phenotype switching.

        m5:
            The rate at which switched cells become sensitive again.

        r2:
            The growth rate of mutated cells relative to sensitive cells.

        r3:
            The growth rate of switched cells relative to sensitive cells.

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
        - Greene, Sanchez-Tapia, and Sontag 2018
        - Greene, Gevertz, and Sontag 2019
    """

    _topics = ('chemotherapy', 'ode', 'drug resistance', 'phenotype switching')

    def __init__(
        self,
        *,
        S: float = 0.01,
        u: float = 1.0,
        m1: float = 1e-06,
        m2: float = 0.0,
        alpha_m: float = 0.01,
        alpha_p: float = 0.0,
        m5: float = 0.0,
        r2: float = 0.2,
        r3: float = 0.2,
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
        self.S = S
        self.u = u
        self.m1 = m1
        self.m2 = m2
        self.alpha_m = alpha_m
        self.alpha_p = alpha_p
        self.m5 = m5
        self.r2 = r2
        self.r3 = r3

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'S': self.S,
            'Rm': 0.0,
            'Rp': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'r1': 1.0,
            'r2': self.r2,
            'r3': self.r3,
            'b': 1.0,
            'm1': self.m1,
            'm2': self.m2,
            'alpha_m': self.alpha_m,
            'alpha_p': self.alpha_p,
            'm5': self.m5,
            'a': 1.0,
            'am': 0.0,
            'ap': 0.0,
            'u': self.u,
        }

    def _get_equations(self) -> Equations:
        """Return the growth, transitions, and kill of the sensitive, mutated, and switched cells."""
        return {'S': self._get_sensitive_rate, 'Rm': self._get_mutated_rate, 'Rp': self._get_switched_rate}

    @staticmethod
    def _get_room(s: SimpleNamespace) -> Expression:
        """Return the room left for growth, `1 - b V`."""
        return 1 - s.get_value('b') * (s.get_value('tumour.S') + s.get_value('tumour.Rm') + s.get_value('tumour.Rp'))

    @staticmethod
    def _get_sensitive_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the sensitive cells."""
        room = DrugResistanceSwitchingSystem._get_room(s)
        return (
            s.get_value('r1') * room * s.get_value('tumour.S')
            - (s.get_value('m1') + s.get_value('m2')) * s.get_value('tumour.S')
            - (s.get_value('alpha_m') + s.get_value('alpha_p')) * s.get_value('u') * s.get_value('tumour.S')
            - s.get_value('a') * s.get_value('u') * s.get_value('tumour.S')
            + s.get_value('m5') * s.get_value('tumour.Rp')
        )

    @staticmethod
    def _get_mutated_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the cells resistant by mutation."""
        room = DrugResistanceSwitchingSystem._get_room(s)
        return (
            s.get_value('r2') * room * s.get_value('tumour.Rm')
            + s.get_value('m1') * s.get_value('tumour.S')
            + s.get_value('alpha_m') * s.get_value('u') * s.get_value('tumour.S')
            - s.get_value('am') * s.get_value('u') * s.get_value('tumour.Rm')
        )

    @staticmethod
    def _get_switched_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the cells resistant by phenotype switching."""
        room = DrugResistanceSwitchingSystem._get_room(s)
        return (
            s.get_value('r3') * room * s.get_value('tumour.Rp')
            + s.get_value('m2') * s.get_value('tumour.S')
            + s.get_value('alpha_p') * s.get_value('u') * s.get_value('tumour.S')
            - s.get_value('m5') * s.get_value('tumour.Rp')
            - s.get_value('ap') * s.get_value('u') * s.get_value('tumour.Rp')
        )


SYSTEM = 'drug_resistance_switching'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = DrugResistanceSwitchingSystem().prepare().simulate(observers=[observer], horizon=np.arange(241) * 0.5)

# %%
# Spontaneous and induced resistance
# ----------------------------------
# Without induction, resistance arises only from the rare spontaneous mutations and takes much longer to fill the
# tumour. With induction the resistant cells should reach half the capacity in less than half the time.

spontaneous = DrugResistanceSwitchingSystem(alpha_m=0.0).prepare().simulate(horizon=np.arange(241) * 0.5)
induced = trajectory
fig, (resistant, sensitive) = plt.subplots(1, 2, figsize=(10, 4))
resistant.plot(induced.times, induced.get_values('tumour.Rm'), label='induced, alpha_m = 0.01')
resistant.plot(spontaneous.times, spontaneous.get_values('tumour.Rm'), label='spontaneous only')
resistant.axhline(0.5, color='grey', linestyle=':', label='half the capacity')
resistant.set_xlabel('time')
resistant.set_ylabel('resistant cells (fraction of capacity)')
resistant.set_title('Induction speeds up resistance')
resistant.legend()
sensitive.semilogy(induced.times, induced.get_values('tumour.S'), label='induced, alpha_m = 0.01')
sensitive.semilogy(spontaneous.times, spontaneous.get_values('tumour.S'), label='spontaneous only')
sensitive.set_xlabel('time')
sensitive.set_ylabel('sensitive cells (fraction of capacity)')
sensitive.set_title('The drug kills the sensitive cells')
sensitive.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Resistance induced by the drug fills half the capacity sooner, and switched cells return to sensitivity once the
# dose stops.

PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run(system, until, dt):
    """Return the trajectory of a system integrated tightly, with frames every `dt` up to `until`."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=PRECISE).prepare().simulate(horizon)


check_system(DrugResistanceSwitchingSystem())
times = {}
for alpha_m in (0.0, 0.01):
    run = _run(DrugResistanceSwitchingSystem(alpha_m=alpha_m), until=400.0, dt=1.0)
    times[alpha_m] = run.times[np.argmax(run.get_values('tumour.Rm') > 0.5)]
    assert run.get_values('tumour.S')[-1] < 1e-6
assert times[0.01] < 0.6 * times[0.0]

switching = {'m1': 0.0, 'alpha_m': 0.0, 'alpha_p': 0.01, 'm5': 0.05}
treated = _run(DrugResistanceSwitchingSystem(**switching), until=200.0, dt=1.0)
assert treated.get_values('tumour.Rp')[-1] > 0.5
after = (
    DrugResistanceSwitchingSystem(S=treated.get_values('tumour.S')[-1], u=0.0, **switching, solver=PRECISE)
    .prepare({'tumour.Rp': treated.get_values('tumour.Rp')[-1]})
    .simulate(horizon=np.arange(401.0))
)
assert after.get_values('tumour.S')[-1] > 0.9
