"""
# Two-compartment pharmacokinetics

After a bolus of doxorubicin the plasma concentration falls fast while the drug spreads into the tissues, and then
slowly as the body eliminates it, while the tissue concentration rises and follows it down.
"""

# %%
# The example builds `TwoCompartmentPharmacokineticsSystem` with the rates of doxorubicin and a unit bolus, and runs for
# 3000 minutes. The observer saves every second frame with the default blueprint, whose primary view is the time series
# of the central and peripheral concentrations.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class TwoCompartmentElement(Element):
    """Drug concentrations of a patient in two compartments.

    They are the central compartment `Uc` and the peripheral compartment `Up`.

    The compartments have no laws of their own. Reactions exchange the drug between them and eliminate it.

    Args:
        label:
            The label of the patient.

        Uc:
            The initial central concentration.

        Up:
            The initial peripheral concentration.
    """

    def __init__(
        self,
        label: str,
        *,
        Uc: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        Up: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.Uc = Uc
        self.Up = Up


class TwoCompartmentPharmacokineticsSystem(BaseSystem):
    """The two-compartment pharmacokinetics of a bolus dose.

    The dose is given into the central compartment.

    The central concentration follows `dUc/dt = k21 Up - (k10 + k12) Uc` and the peripheral one `dUp/dt = k12 Uc - k21
    Up`, from `Uc = c0` and `Up = 0`. The central concentration is the bi-exponential `c0 ((alpha - k21) e^(-alpha t) +
    (k21 - beta) e^(-beta t)) / (alpha - beta)`, where `alpha` and `beta` are the roots of `x^2 - (k10 + k12 + k21) x +
    k10 k21`: a fast distribution phase is followed by a slow elimination phase. The total drug `Uc + Up` falls only by
    the elimination `k10 Uc`. The rates are those of doxorubicin, per minute. The system has the central concentration
    `patient.Uc` and the peripheral one `patient.Up`.

    Args:
        c0:
            The bolus, the initial central concentration.

        k10:
            The elimination rate from the central compartment, per minute.

        k12:
            The transfer rate from the central to the peripheral compartment, per minute.

        k21:
            The transfer rate from the peripheral to the central compartment, per minute.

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
        - Hendriks et al. 2012
    """

    _topics = ('pharmacology', 'pharmacokinetics', 'ode', 'compartments')

    def __init__(
        self,
        *,
        c0: float = 1.0,
        k10: float = 0.082,
        k12: float = 0.0475,
        k21: float = 0.00125,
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
        self.c0 = c0
        self.k10 = k10
        self.k12 = k12
        self.k21 = k21

    def _build_system(self) -> System:
        """Return the two-compartment pharmacokinetics of a bolus dose."""
        reactions = [
            ReactionInteraction(
                'distribution',
                reactants={('patient', 'Uc'): 1},
                products={('patient', 'Up'): 1},
                k=self.k12,
            ),
            ReactionInteraction(
                'redistribution',
                reactants={('patient', 'Up'): 1},
                products={('patient', 'Uc'): 1},
                k=self.k21,
            ),
            ReactionInteraction('elimination', reactants={('patient', 'Uc'): 1}, k=self.k10),
        ]
        return System(
            self.label,
            elements=[TwoCompartmentElement('patient', Uc=self.c0)],
            interactions=reactions,
        )


SYSTEM = 'two_compartment_pharmacokinetics'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    TwoCompartmentPharmacokineticsSystem(c0=1.0).prepare().simulate(horizon=np.arange(301) * 10, observers=[observer])
)

# %%
# Bi-exponential decay
# --------------------
# The central concentration is `c0 ((alpha - k21) e^(-alpha t) + (k21 - beta) e^(-beta t)) / (alpha - beta)`, where
# `alpha` and `beta` are the roots of `x^2 - (k10 + k12 + k21) x + k10 k21`. On a logarithmic scale it should show two
# straight phases, of slopes `-alpha` and `-beta`, and lie on the closed form.

k10, k12, k21 = 0.082, 0.0475, 0.00125
total = k10 + k12 + k21
root = np.sqrt(total**2 - 4 * k10 * k21)
alpha, beta = (total + root) / 2, (total - root) / 2
times = trajectory.times
exact = ((alpha - k21) * np.exp(-alpha * times) + (k21 - beta) * np.exp(-beta * times)) / (alpha - beta)
fig, (central, drug) = plt.subplots(1, 2, figsize=(10, 4))
central.semilogy(times, trajectory.get_values('patient.Uc'), label='simulated')
central.semilogy(times, exact, '--', color='black', label='bi-exponential')
central.semilogy(times, (k21 - beta) / (alpha - beta) * np.exp(-beta * times), ':', label='slow phase')
central.set_ylim(1e-5, 1.5)
central.set_xlabel('time (min)')
central.set_ylabel('central concentration')
central.set_title('Distribution then elimination')
central.legend()
drug.plot(times, trajectory.get_values('patient.Uc'), label='central')
drug.plot(times, trajectory.get_values('patient.Up'), label='peripheral')
drug.plot(
    times,
    trajectory.get_values('patient.Uc') + trajectory.get_values('patient.Up'),
    '--',
    label='total',
)
drug.set_xlabel('time (min)')
drug.set_ylabel('concentration')
drug.set_title('Only elimination lowers the total')
drug.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, one bolus gives the bi-exponential central concentration that
# only elimination lowers, and without elimination the drug only moves between the compartments.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


_PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-14)


def _rates(k10, k12, k21):
    """Return the fast and slow rates `alpha` and `beta` of the bi-exponential."""
    total = k10 + k12 + k21
    root = np.sqrt(total**2 - 4 * k10 * k21)
    return (total + root) / 2, (total - root) / 2


def _central_concentration(times, c0, k10, k12, k21):
    """Return the bi-exponential central concentration after a bolus."""
    alpha, beta = _rates(k10, k12, k21)
    return c0 * ((alpha - k21) * np.exp(-alpha * times) + (k21 - beta) * np.exp(-beta * times)) / (alpha - beta)


def _total_drug(times, c0, k10, k12, k21):
    """Return the bolus minus the drug eliminated, `c0 - k10` times the integral of the central concentration."""
    alpha, beta = _rates(k10, k12, k21)
    fast = (alpha - k21) * (1 - np.exp(-alpha * times)) / alpha
    slow = (k21 - beta) * (1 - np.exp(-beta * times)) / beta
    return c0 - k10 * c0 * (fast + slow) / (alpha - beta)


check_system(TwoCompartmentPharmacokineticsSystem(c0=1.0))

rates = (2.0, 0.082, 0.0475, 0.00125)
built = TwoCompartmentPharmacokineticsSystem(c0=2.0, k10=0.082, k12=0.0475, k21=0.00125).prepare().system_
run = built.set_params(solver=_PRECISE).prepare().simulate(horizon=_frames(3000, 10))
central, peripheral = run.get_values('patient.Uc'), run.get_values('patient.Up')
assert np.max(np.abs(central / _central_concentration(run.times, *rates) - 1)) < 1e-6
assert np.max(np.abs((central + peripheral) / _total_drug(run.times, *rates) - 1)) < 1e-6
assert np.all(np.diff(central + peripheral) < 0)

run = (
    TwoCompartmentPharmacokineticsSystem(c0=1.0, k10=0.0)
    .prepare()
    .system_.set_params(solver=_PRECISE)
    .prepare()
    .simulate(horizon=_frames(3000, 10))
)
assert np.allclose(run.get_values('patient.Uc') + run.get_values('patient.Up'), 1.0, rtol=1e-9)
assert abs(run.get_values('patient.Uc')[-1] - 0.00125 / (0.00125 + 0.0475)) < 1e-6
