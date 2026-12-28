"""
# Hahnfeldt angiogenesis system

A tumour at the equilibrium of its vasculature regresses under a continuous infusion of endostatin, which prunes the
vasculature that sets its carrying capacity.
"""

# %%
# The example builds `HahnfeldtSystem` with its defaults: tumour and vascular volumes at the equilibrium of 17347 mm³
# and a continuous infusion of 20 mg/kg/day of endostatin from day 0. The observer saves every frame with the default
# blueprint, whose primary view is the time series of the volumes and the inhibitor.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import log, oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import CompartmentElement
from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system, expect_error
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class AngiogenicTumourElement(Element):
    """Tumour volume, its vascular volume, and an angiogenesis inhibitor.

    The vascular volume sets the carrying capacity of the tumour.

    The tumour follows `dA/dt = -lambda1 A log(A / Vb)`, the vasculature
    `dVb/dt = -lambda2 Vb + xi_s A - xi_i Vb A^(2/3) - a Vb U`, and the inhibitor `dU/dt = -du U + u(t)`, where the
    infusion `u` is `dose` for `width` time units every `period`, from `start` on. A `width` equal to the `period`
    is a continuous infusion.

    The element holds the states and has no laws of its own. The interactions of `HahnfeldtSystem` hold the constants.

    Args:
        label:
            The label of the tumour.

        A:
            The initial tumour volume.

        Vb:
            The initial vascular volume.

        U:
            The initial concentration of the inhibitor.
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 17347.0,
        Vb: Annotated[float, RealSet.open(0, oo)] = 17347.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.Vb = Vb
        self.U = U


class HahnfeldtSystem(BaseSystem):
    """The Hahnfeldt system, a tumour whose carrying capacity is its vasculature.

    The tumour stimulates and inhibits the vasculature.

    The tumour follows `dA/dt = -lambda1 A log(A / Vb)` and the vasculature `dVb/dt = -lambda2 Vb + xi_s A - xi_i Vb
    A^(2/3) - a Vb U`. The inhibitor follows `dU/dt = -du U + u(t)`, the differential form of the book's convolution.
    Untreated, tumour and vasculature tend to the volume `(xi_s / xi_i)^(3/2)`, about 17347 mm³, which is the initial
    state. The inhibitor constants are those of endostatin in Lewis lung carcinoma, and the default schedule is the
    continuous infusion of 20 mg/kg/day of Hahnfeldt et al., under which the vasculature and then the tumour regress.
    Volumes are in mm³, time in days, and the inhibitor in mg/kg. The system has the volumes `tumour.A` and `tumour.Vb`
    and the inhibitor `tumour.U`.

    Args:
        A:
            The initial tumour volume.

        Vb:
            The initial vascular volume.

        lambda1:
            The rate at which the tumour approaches its capacity.

        lambda2:
            The spontaneous loss rate of the vasculature.

        xi_s:
            The angiogenic stimulation by the tumour.

        xi_i:
            The angiogenic inhibition by the tumour.

        a:
            The vascular loss per unit of inhibitor.

        du:
            The clearance rate of the inhibitor.

        dose:
            The infusion rate during a dose, 0 for no treatment.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose, equal to `period` for a continuous infusion.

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
        - Hahnfeldt et al. 1999
    """

    _topics = ('anti-angiogenic therapy', 'ode', 'angiogenesis', 'Gompertz', 'dosing')

    def __init__(
        self,
        *,
        A: float = 17347.0,
        Vb: float = 17347.0,
        lambda1: float = 0.192,
        lambda2: float = 0.0,
        xi_s: float = 5.85,
        xi_i: float = 0.00873,
        a: float = 0.66,
        du: float = 1.3,
        dose: float = 20.0,
        period: float = 1.0,
        width: float = 1.0,
        start: float = 0.0,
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
        self.A = A
        self.Vb = Vb
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.xi_s = xi_s
        self.xi_i = xi_i
        self.a = a
        self.du = du
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start

    def _build_system(self) -> System:
        """Return the system of the Hahnfeldt system."""
        tumour = AngiogenicTumourElement(
            'tumour',
            A=self.A,
            Vb=self.Vb,
        )
        interactions = [
            Interaction(
                'tumour_growth',
                roles={'target': 'tumour'},
                constants={'lambda1': self.lambda1},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.A'),
                        rate=-s.get_value('lambda1')
                        * s.get_value('tumour.A')
                        * log(s.get_value('tumour.A') / s.get_value('tumour.Vb')),
                    ),
                ],
            ),
            ReactionInteraction('vessel_loss', target='tumour', reactants={'Vb': 1}, k=self.lambda2),
            Interaction(
                'stimulation',
                roles={'target': 'tumour'},
                constants={'xi_s': self.xi_s},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('tumour.Vb'), rate=s.get_value('xi_s') * s.get_value('tumour.A')),
                ],
            ),
            ReactionInteraction(
                'inhibition',
                target='tumour',
                reactants={'Vb': 1},
                propensity=lambda s: s.xi_i * s.target.Vb * s.target.A ** (2 / 3),
                constants={'xi_i': self.xi_i},
            ),
            ReactionInteraction('pruning', target='tumour', reactants={'Vb': 1}, modifiers={'U': 1}, k=self.a),
            DosingInteraction(
                'dosing',
                target='tumour',
                state='U',
                dose=self.dose,
                period=self.period,
                width=self.width,
                start=self.start,
            ),
            ReactionInteraction('clearance', target='tumour', reactants={'U': 1}, k=self.du),
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'hahnfeldt'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = HahnfeldtSystem().prepare().simulate(horizon=np.arange(151) * 0.2, observers=[observer])

# %%
# Equilibrium and regression
# --------------------------
# Untreated, a small tumour and its vasculature should both approach `(xi_s / xi_i)^(3/2)`, about 17347 mm³. Under the
# infusion, the inhibitor should settle at `dose / du`, and the vasculature and then the tumour should shrink.

untreated = HahnfeldtSystem(A=200.0, Vb=625.0, dose=0.0).prepare().simulate(horizon=np.arange(101.0))
treated = trajectory
equilibrium = (5.85 / 0.00873) ** 1.5
fig, (growth, therapy) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(untreated.times, untreated.get_values('tumour.A'), label='tumour')
growth.plot(untreated.times, untreated.get_values('tumour.Vb'), label='vasculature')
growth.axhline(equilibrium, color='black', linestyle='--', label='(xi_s / xi_i)^(3/2)')
growth.set_xlabel('time (days)')
growth.set_ylabel('volume (mm³)')
growth.set_title('Untreated, both approach the equilibrium')
growth.legend()
therapy.semilogy(treated.times, treated.get_values('tumour.A'), label='tumour')
therapy.semilogy(treated.times, treated.get_values('tumour.Vb'), label='vasculature')
therapy.semilogy(treated.times, np.full_like(treated.times, equilibrium), 'k--', label='untreated equilibrium')
therapy.set_xlabel('time (days)')
therapy.set_ylabel('volume (mm³)')
therapy.set_title('Endostatin makes both regress')
therapy.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The untreated tumour approaches its equilibrium volume, a
# continuous infusion makes the vasculature and then the tumour regress, and the dosing schedules of the shared
# pharmacokinetics give the doses they promise.

check_system(HahnfeldtSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-8)


def _run_stiff(system, until, dt):
    """Return the trajectory of a system integrated with a stiff method."""
    return system.set_params(solver=STIFF).prepare().simulate(np.arange(round(until / dt) + 1) * dt)


def _run_dosing(interaction, until=40.0, dt=0.5):
    """Return the times and the drug of one compartment under one dosing."""
    system = System(components=[CompartmentElement('patient', x=0.0), interaction])
    run = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(run.times), np.asarray(run.get_values('patient.x'))


run = _run_stiff(HahnfeldtSystem(A=200.0, Vb=625.0, dose=0.0), until=100.0, dt=1.0)
equilibrium = (5.85 / 0.00873) ** 1.5
assert abs(run.get_values('tumour.A')[-1] / equilibrium - 1) < 1e-2
assert abs(run.get_values('tumour.Vb')[-1] / equilibrium - 1) < 1e-2

run = _run_stiff(HahnfeldtSystem(), until=30.0, dt=0.5)
assert np.isclose(run.get_values('tumour.U')[-1], 20.0 / 1.3, rtol=1e-4)
assert np.all(np.diff(run.get_values('tumour.Vb')) < 0)
assert run.get_values('tumour.A')[-1] < 0.05 * run.get_values('tumour.A')[0]

built = HahnfeldtSystem(lambda1=0.2, xi_s=6.0, xi_i=0.01, a=0.5, du=1.0).prepare().system_
params = built.get_params()
assert (params['tumour_growth__lambda1'], params['stimulation__xi_s'], params['inhibition__xi_i']) == (0.2, 6.0, 0.01)
assert (params['pruning__k'], params['clearance__k']) == (0.5, 1.0)
assert 'tumour__xi_s' not in params
faster = built.set_params(clearance__k=2.0).prepare().simulate(horizon=_frames(30, 0.5))
assert np.isclose(faster.get_values('tumour.U')[-1], 20.0 / 2.0, rtol=1e-3)

# The dosing of the shared pharmacokinetics: a constant input without a period, a schedule that stops after its count
# and one that never ends, and the arguments it rejects.
times, drug = _run_dosing(DosingInteraction('dosing', target='patient', state='x', dose=1.5))
np.testing.assert_allclose(drug, 1.5 * times, rtol=1e-9, atol=1e-12)
dosing = DosingInteraction('dosing', target='patient', state='x', dose=2.0, period=10.0, width=1.0, n_pulses=3)
times, drug = _run_dosing(dosing)
assert abs(drug[-1] / 6.0 - 1) < 1e-6
assert np.allclose(drug[times >= 21.0], 6.0, rtol=1e-6)
assert abs(drug[np.isclose(times, 5.0)][0] / 2.0 - 1) < 1e-6
dosing = DosingInteraction('dosing', target='patient', state='x', dose=1.0, period=10.0, width=2.0, start=5.0)
times, drug = _run_dosing(dosing)
assert abs(drug[np.isclose(times, 5.0)][0]) < 1e-9
assert abs(drug[-1] / 8.0 - 1) < 1e-6
for arguments, message in (
    ({'dose': 'high'}, 'dose'),
    ({'period': 0.0}, 'period'),
    ({'period': 10.0, 'width': -1.0}, 'width'),
):
    with expect_error(ValidationError, message):
        DosingInteraction('dosing', target='patient', state='x', **arguments).prepare()
