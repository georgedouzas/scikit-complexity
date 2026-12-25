"""
# Cumulative drug toxicity

Six weekly doses raise the plasma concentration in spikes, the toxicity climbs in steps with every dose, and once the
doses stop the metabolism lowers it.
"""

# %%
# The example builds `DrugToxicitySystem`: a one-day infusion every week, a drug eliminated at the rate 0.5 a day, and a
# toxicity cleared at the rate 0.05 a day. The observer saves every second frame with the default blueprint, whose
# primary view is the time series of the concentration and the toxicity.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable


class DrugToxicityElement(Element):
    """Drug in the plasma, and the toxicity it accumulates.

    The drug is given in a train of infusions and eliminated.

    The plasma concentration follows `dc/dt = u(t) - k c`, where the infusion `u` is `dose` during each infusion of the
    schedule of `DrugToxicitySystem`, and the toxicity `dT/dt = c - eta T`, which the metabolism lowers at the rate
    `eta`.

    The element holds the states and has no laws of its own. The interactions of `DrugToxicitySystem` hold the
    parameters.

    Args:
        label:
            The label of the patient.

        c:
            The initial plasma concentration.

        T:
            The initial toxicity.
    """

    def __init__(
        self,
        label: str,
        *,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        T: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.c = c
        self.T = T


class DrugToxicitySystem(BaseSystem):
    """The toxicity a weekly drug accumulates in the body.

    The metabolism clears it once the doses stop.

    Every dose raises the plasma concentration, which the body eliminates within days, and the toxicity integrates the
    concentration, `dT/dt = c - eta T`. With `eta = 0` the toxicity is the cumulative exposure and never falls. The
    system has the concentration `patient.c` and the toxicity `patient.T`.

    Args:
        k:
            The elimination rate of the drug, per day.

        eta:
            The rate at which the metabolism lowers the toxicity, per day.

        dose:
            The infusion rate during a dose.

        period:
            The time between the starts of doses, in days.

        width:
            The duration of a dose, in days.

        doses:
            The number of doses.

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
        - Martin and Teo 1994
    """

    _topics = ('pharmacology', 'toxicity', 'ode', 'dosing')

    def __init__(
        self,
        *,
        k: float = 0.5,
        eta: float = 0.05,
        dose: float = 1.0,
        period: float = 7.0,
        width: float = 1.0,
        doses: int = 6,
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
        self.k = k
        self.eta = eta
        self.dose = dose
        self.period = period
        self.width = width
        self.doses = doses

    def _build_system(self) -> System:
        """Return the system of the toxicity a weekly drug accumulates in the body."""
        patient = DrugToxicityElement('patient')
        interactions = [
            DosingInteraction(
                'dosing',
                target='patient',
                state='c',
                dose=self.dose,
                period=self.period,
                width=self.width,
                n_pulses=self.doses,
            ),
            ReactionInteraction(
                'clearance',
                target='patient',
                reactants={'c': 1},
                k=self.k,
            ),
            Interaction(
                'toxicity',
                roles={'target': 'patient'},
                laws=lambda s: [DynamicLaw(target=s.target.T, rate=s.target.c)],
            ),
            ReactionInteraction(
                'toxicity_recovery',
                target='patient',
                reactants={'T': 1},
                k=self.eta,
            ),
        ]
        return System(self.label, elements=[patient], interactions=interactions)


SYSTEM = 'drug_toxicity'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = DrugToxicitySystem().prepare().simulate(horizon=np.arange(421) * 0.2, observers=[observer])

# %%
# Toxicity and exposure
# ---------------------
# Without clearance the toxicity is the integral of the concentration, which the run without clearance should match.
# With clearance at the rate `eta`, the toxicity should decay as `exp(-eta t)` after the last dose.

times = trajectory.times
cumulative = DrugToxicitySystem(eta=0.0).prepare().simulate(horizon=np.arange(421) * 0.2)
exposure = np.concatenate(
    (
        [0.0],
        np.cumsum(
            np.diff(times) * (cumulative.get_values('patient.c')[1:] + cumulative.get_values('patient.c')[:-1]) / 2,
        ),
    ),
)
toxicity = trajectory.get_values('patient.T')
late = times >= 50.0
fig, (accumulation, decay) = plt.subplots(1, 2, figsize=(10, 4))
accumulation.plot(times, cumulative.get_values('patient.T'), label='toxicity, eta = 0')
accumulation.plot(times, exposure, '--', color='black', label='integral of c')
accumulation.plot(times, toxicity, label='toxicity, eta = 0.05')
accumulation.set_xlabel('time (days)')
accumulation.set_ylabel('toxicity')
accumulation.set_title('Toxicity integrates the exposure')
accumulation.legend()
decay.semilogy(times[late], toxicity[late], label='simulated')
decay.semilogy(
    times[late],
    toxicity[late][0] * np.exp(-0.05 * (times[late] - times[late][0])),
    '--',
    color='black',
    label='exp(-eta t)',
)
decay.set_xlabel('time (days)')
decay.set_ylabel('toxicity')
decay.set_title('Clearance after the last dose')
decay.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, a cumulative toxicity is the integral of the concentration, and
# a cleared one decays after the last infusion.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=ScipyODESolver(rtol=1e-10, atol=1e-12)).prepare().simulate(_frames(until, dt))


check_system(DrugToxicitySystem())

run = _run_precise(DrugToxicitySystem(eta=0.0, k=0.5, dose=1.0), until=84.0, dt=0.2)
infused = np.clip(run.times[:, None] - 7.0 * np.arange(6), 0.0, 1.0).sum(axis=1)
assert np.allclose(run.get_values('patient.T'), (infused - run.get_values('patient.c')) / 0.5, atol=1e-6)
cleared = _run_precise(DrugToxicitySystem(eta=0.05), until=84.0, dt=0.2)
assert np.all(np.diff(cleared.get_values('patient.T')[cleared.times >= 60.0]) < 0)
