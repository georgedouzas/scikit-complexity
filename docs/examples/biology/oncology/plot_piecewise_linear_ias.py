"""
# Piecewise-linear intermittent androgen suppression

The PSA of a patient of type 1 falls during therapy and rises after it, so the therapy cycles between 10 and 4 ng/mL
without relapse.
"""

# %%
# The example builds `PiecewiseLinearIASSystem` for patient type 1, whose PSA of 19 ng/mL starts the therapy at once.
# The observer saves every second frame with the default blueprint, whose primary view is the time series of the three
# cell populations and the therapy.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.oncology_therapy import get_therapy_switches
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

PATIENT_FACTORS = {
    1: {
        'on': (0.956156, 0.00130716, 0.995718, 0.0, 0.0, 1.00181),
        'off': (1.00223, 0.1, 1.00392, 0.8),
        'cells': (17.84, 0.778, 0.382),
    },
    2: {
        'on': (0.925733, 0.00737385, 0.990242, 0.000130721, 0.0, 1.00339),
        'off': (1.00089, 0.1, 1.00147, 1.00079),
        'cells': (13.43, 1.57, 0.0),
    },
    3: {
        'on': (0.931568, 0.0, 0.992614, 0.00083635, 0.0, 1.00242),
        'off': (1.00306, 0.1, 1.0025, 1.00282),
        'cells': (11.02, 0.976, 0.0),
    },
}


class PiecewiseLinearProstateElement(Element):
    """Prostate cancer cells under intermittent therapy.

    The cells are androgen-dependent, reversibly independent, or irreversibly independent.

    During therapy, `u = 1`, the cells follow `dAD/dt = w11_on AD`, `dAIR/dt = w21_on AD + w22_on AIR`, and
    `dAII/dt = w31_on AD + w32_on AIR + w33_on AII`. Off therapy they follow `dAD/dt = w11_off AD + w12_off AIR`,
    `dAIR/dt = w22_off AIR`, and `dAII/dt = w33_off AII`. Switches on the PSA `x1 AD + x2 AIR + x3 AII` set the
    therapy `u`.

    Args:
        label:
            The label of the tumour.

        AD:
            The initial androgen-dependent cells.

        AIR:
            The initial reversibly independent cells.

        AII:
            The initial irreversibly independent cells.

        u:
            The initial therapy, 1 on and 0 off.
    """

    def __init__(
        self,
        label: str,
        *,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 17.84,
        AIR: Annotated[float, RealSet.closed_open(0, oo)] = 0.778,
        AII: Annotated[float, RealSet.closed_open(0, oo)] = 0.382,
        u: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.AD = AD
        self.AIR = AIR
        self.AII = AII
        self.u = u


class PiecewiseLinearAndrogenInteraction(Interaction):
    """The linear growth and transitions of each mode.

    The laws read the values of the target, a `PiecewiseLinearProstateElement`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element whose values the laws change.

        w11_on:
            The net growth rate of the dependent cells during therapy.

        w21_on:
            The rate at which dependent cells adapt during therapy.

        w22_on:
            The net growth rate of the adapted cells during therapy.

        w31_on:
            The rate at which dependent cells mutate during therapy.

        w32_on:
            The rate at which adapted cells mutate during therapy.

        w33_on:
            The net growth rate of the mutated cells during therapy.

        w11_off:
            The net growth rate of the dependent cells off therapy.

        w12_off:
            The rate at which adapted cells return to dependence off therapy.

        w22_off:
            The net growth rate of the adapted cells off therapy.

        w33_off:
            The net growth rate of the mutated cells off therapy.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        w11_on: float = -0.043844,
        w21_on: float = 0.00130716,
        w22_on: float = -0.004282,
        w31_on: float = 0.0,
        w32_on: float = 0.0,
        w33_on: float = 0.00181,
        w11_off: float = 0.00223,
        w12_off: float = 0.1,
        w22_off: float = 0.00392,
        w33_off: float = -0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.w11_on = w11_on
        self.w21_on = w21_on
        self.w22_on = w22_on
        self.w31_on = w31_on
        self.w32_on = w32_on
        self.w33_on = w33_on
        self.w11_off = w11_off
        self.w12_off = w12_off
        self.w22_off = w22_off
        self.w33_off = w33_off

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the linear growth and transitions of each mode.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        s = context.get_value(self.target)
        on, off = s.u, 1 - s.u
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=s.AD,
                rate=on * context.get_value('w11_on') * s.AD
                + off * (context.get_value('w11_off') * s.AD + context.get_value('w12_off') * s.AIR),
            ),
            DynamicLaw(
                target=s.AIR,
                rate=on * (context.get_value('w21_on') * s.AD + context.get_value('w22_on') * s.AIR)
                + off * context.get_value('w22_off') * s.AIR,
            ),
            DynamicLaw(
                target=s.AII,
                rate=on
                * (
                    context.get_value('w31_on') * s.AD
                    + context.get_value('w32_on') * s.AIR
                    + context.get_value('w33_on') * s.AII
                )
                + off * context.get_value('w33_off') * s.AII,
            ),
        ]


class PiecewiseLinearIASSystem(BaseSystem):
    """The Hirata piecewise-linear system of intermittent androgen suppression.

    The system holds for one of three patient types.

    The androgen-dependent, adapted, and mutated cells grow and change into each other linearly, with one set of rates
    during therapy and one off therapy, and the therapy switches on when the PSA, the sum of the cells, rises through
    `h1` and off when it falls through `h0`. The rates are the book's daily factors, `w = omega - 1` on the diagonal and
    `w = omega` off it. Patient 1 does not relapse, patient 2 relapses late, and patient 3 relapses, once the mutated
    cells outgrow the therapy. The book only states that therapy starts above 10 ng/mL, so the therapy stops below 4
    ng/mL and is on at the start when the PSA exceeds `h1`. The cells are in units of the PSA, ng/mL, and time is in
    days. The system has the cells `tumour.AD`, `tumour.AIR`, and `tumour.AII`, the therapy `tumour.u`, and the switches
    as `on` and `off` events.

    Args:
        patient:
            The patient type, 1, 2, or 3, which sets the rates and the initial cells.

        h0:
            The PSA below which the therapy stops.

        h1:
            The PSA above which the therapy starts.

        x1:
            The PSA per dependent cell.

        x2:
            The PSA per adapted cell.

        x3:
            The PSA per mutated cell.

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

    Raises:
        ValidationError:
            The patient type is not 1, 2, or 3.

    References:
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Hirata, Bruchovsky, and Aihara 2010
    """

    _topics = ('hormone therapy', 'ode', 'prostate cancer', 'piecewise linear', 'events', 'intermittent')

    def __init__(
        self,
        *,
        patient: int = 1,
        h0: float = 4.0,
        h1: float = 10.0,
        x1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        x2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        x3: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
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
        self.patient = patient
        self.h0 = h0
        self.h1 = h1
        self.x1 = x1
        self.x2 = x2
        self.x3 = x3

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.patient not in PATIENT_FACTORS:
            error_msg = (
                f'PiecewiseLinearIASSystem {self.label!r}: the patient type must be 1, 2, or 3, got {self.patient!r}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Hirata piecewise-linear system of intermittent androgen suppression."""
        factors = PATIENT_FACTORS[self.patient]
        on11, on21, on22, on31, on32, on33 = factors['on']
        off11, off12, off22, off33 = factors['off']
        AD, AIR, AII = factors['cells']
        tumour = PiecewiseLinearProstateElement(
            'tumour',
            AD=AD,
            AIR=AIR,
            AII=AII,
            u=float(self.h1 < AD + AIR + AII),
        )
        switches = get_therapy_switches(
            lambda s: s.get_value('x1') * s.get_value('tumour.AD')
            + s.get_value('x2') * s.get_value('tumour.AIR')
            + s.get_value('x3') * s.get_value('tumour.AII'),
            self.h0,
            self.h1,
            {'x1': self.x1, 'x2': self.x2, 'x3': self.x3},
        )
        dynamics = PiecewiseLinearAndrogenInteraction(
            'dynamics',
            target='tumour',
            w11_on=on11 - 1,
            w21_on=on21,
            w22_on=on22 - 1,
            w31_on=on31,
            w32_on=on32,
            w33_on=on33 - 1,
            w11_off=off11 - 1,
            w12_off=off12,
            w22_off=off22 - 1,
            w33_off=off33 - 1,
        )
        return System(self.label, components=[tumour, dynamics, *switches])


SYSTEM = 'piecewise_linear_ias'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = PiecewiseLinearIASSystem().prepare().simulate(horizon=np.arange(301) * 5, observers=[observer])

# %%
# Three patient types
# -------------------
# The three types differ in how fast their cells mutate during therapy. Type 1 should keep cycling, type 2 should
# cycle with off periods that grow shorter, and type 3 should relapse, its PSA rising under therapy once the mutated
# cells outgrow it.

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for patient, axis in zip((1, 2, 3), axes, strict=True):
    run = (
        trajectory
        if patient == 1
        else PiecewiseLinearIASSystem(patient=patient).prepare().simulate(horizon=np.arange(301) * 5)
    )
    psa = run.get_values('tumour.AD') + run.get_values('tumour.AIR') + run.get_values('tumour.AII')
    axis.plot(run.times, psa)
    axis.fill_between(run.times, 0, 25, where=run.get_values('tumour.u') > 0.5, color='red', alpha=0.15)
    axis.axhline(10.0, color='black', linestyle='--')
    axis.axhline(4.0, color='grey', linestyle='--')
    axis.set_xlabel('time (days)')
    axis.set_title(f'Patient type {patient}')
axes[0].set_ylabel('PSA (ng/mL), therapy shaded')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The dependent cells decay as `exp(w11 t)` during the first therapy period, and the therapy keeps cycling.

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=solver, random_state=0).prepare().simulate(horizon)


check_system(PiecewiseLinearIASSystem())
run = _run_seeded(PiecewiseLinearIASSystem(patient=1), until=1500.0, dt=1.0)
times = run.times
first_off = run.events[0]
assert first_off.label == 'off'
on = times <= first_off.time
assert np.allclose(run.get_values('tumour.AD')[on], 17.84 * np.exp((0.956156 - 1) * times[on]), rtol=1e-6)
assert len(run.events) > 20
