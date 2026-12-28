"""
# Linear-quadratic fractions with a radiosensitizer

Ten daily fractions of 2 Gy each move a fixed share of the proliferating cells into the damaged compartments, where
they divide once more and die over the following weeks, while the survivors regrow more slowly.
"""

# %%
# The example builds `LQRadiosensitizerSystem`: a xenograft of 27 mm³ receives ten fractions of 2 Gy, the first three
# hours after a radiosensitizer at 2 μg/mL. The observer saves every frame with the default blueprint, whose primary
# view is the time series of the six compartments over the 40 days of the response.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import periodic_guard
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class IrradiatedTumourElement(Element):
    """Tumour in six compartments under radiation and a radiosensitizer.

    The radiation is given in linear-quadratic fractions.

    The proliferating cells follow `dA1/dt = r A1 exp(-a_gamma u_tot)`, where `u_tot` is the dose that the fractions of
    an irradiation accumulate. The lethally irradiated cells of `A5` divide once into `A6`, `dA5/dt = -(r + m1) A5` and
    `dA6/dt = 2 r A5 - m1 A6`, and both feed the dying chain `A2 -> A3 -> A4`, which leaves the tumour at the rate
    `m1`. The radiosensitizer is eliminated as `dUs/dt = -du Us`.

    The element holds the states and has no laws of its own. The interactions of `LQRadiosensitizerSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        A1:
            The initial volume of proliferating cells.

        A2:
            The initial volume of the first dying compartment.

        A3:
            The initial volume of the second dying compartment.

        A4:
            The initial volume of the third dying compartment.

        A5:
            The initial volume of lethally irradiated cells that divide once more.

        A6:
            The initial volume of lethally irradiated cells that no longer divide.

        Us:
            The initial plasma concentration of the radiosensitizer.

        u_tot:
            The initial accumulated dose.
    """

    def __init__(
        self,
        label: str,
        *,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 27.0,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        A3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        A4: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        A5: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        A6: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        Us: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        u_tot: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A1 = A1
        self.A2 = A2
        self.A3 = A3
        self.A4 = A4
        self.A5 = A5
        self.A6 = A6
        self.Us = Us
        self.u_tot = u_tot


class IrradiationInteraction(Interaction):
    """Radiation fractions of a dose `d`.

    They move the lethally irradiated part of the proliferating cells.

    A fraction at the time `start + i period` moves the part `M = 1 - exp(-(1 + ap Us)(alpha d + beta d^2))` of the
    proliferating cells `A1` to the lethally irradiated cells `A5` and raises the accumulated dose `u_tot` by
    `(1 + au Us) d`, where `Us` is the radiosensitizer. Every fraction is an event labelled by the interaction.

    Args:
        label:
            The label of the interaction and of its events.

        target:
            The path of the tumour, with the states `A1`, `A5`, `Us`, and `u_tot`.

        alpha:
            The linear coefficient of the linear-quadratic system.

        beta:
            The quadratic coefficient of the linear-quadratic system.

        ap:
            The potency of the radiosensitizer in raising the cell kill.

        au:
            The potency of the radiosensitizer in raising the accumulated dose.

        dose:
            The dose of a fraction.

        period:
            The time between fractions.

        start:
            The time of the first fraction.

        fractions:
            The number of fractions.

    Raises:
        ValidationError:
            The period is not positive, or the number of fractions is not a positive integer.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.054,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.0054,
        ap: Annotated[float, RealSet.closed_open(0, oo)] = 0.42,
        au: Annotated[float, RealSet.closed_open(0, oo)] = 0.15,
        dose: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        period: float = 1.0,
        start: float = 0.125,
        fractions: int = 10,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.ap = ap
        self.au = au
        self.dose = dose
        self.period = period
        self.start = start
        self.fractions = fractions

    def _get_guard(self, namespace: SimpleNamespace) -> Expression:
        """Return the guard that crosses zero at every fraction."""
        return periodic_guard(namespace.get_value('time'), self.period, self.start, self.fractions)

    def _get_damage(self, s: SimpleNamespace) -> Expression:
        """Return the linear-quadratic damage of a fraction.

        The damage is `(1 + ap Us)(alpha d + beta d^2)`.
        """
        return (1 + s.get_value('ap') * s.get_value(f'{self.target}.Us')) * (
            s.get_value('alpha') * s.get_value('dose') + s.get_value('beta') * s.get_value('dose') ** 2
        )

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fractions, which leave the surviving and lethally irradiated cells and add to the dose.

        The surviving cells are the proliferating ones.

        Args:
            context:
                The namespace of the tumour, with `context.target`.
        """
        super()._prepare(context)
        s = context
        reset = {
            s.get_value(f'{self.target}.A1'): SR(s.get_value(f'{self.target}.A1') * exp(-self._get_damage(s))),
            s.get_value(f'{self.target}.A5'): SR(
                s.get_value(f'{self.target}.A5') + (1 - exp(-self._get_damage(s))) * s.get_value(f'{self.target}.A1'),
            ),
            s.get_value(f'{self.target}.u_tot'): SR(
                s.get_value(f'{self.target}.u_tot')
                + (1 + s.get_value('au') * s.get_value(f'{self.target}.Us')) * s.get_value('dose'),
            ),
        }
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                events={self.label: {'when': SR(self._get_guard(s)), 'reset': reset, 'direction': 0, 'stop': False}},
            ),
        ]


class LQRadiosensitizerSystem(BaseSystem):
    """A xenograft tumour irradiated in fractions, with a radiosensitizer.

    The linear-quadratic system scores the fractions.

    Every fraction kills the part `1 - exp(-(1 + ap Us)(alpha d + beta d^2))` of the proliferating cells at once, which
    divide once more and die through a chain of damaged compartments, and the accumulated dose slows the growth of the
    survivors as `exp(-a_gamma u_tot)`. The radiosensitizer, given once at time 0, raises both effects while it lasts.
    Volumes are in mm³, doses in Gy, concentrations in μg/mL, and time in days, so the book's `alpha = 54` and `a_gamma
    = 4` per kGy are 0.054 and 0.004 per Gy, `beta = alpha / 10` per Gy², and the elimination rate of 0.231 per hour is
    5.544 per day. Fractions are instantaneous, so the dose-protraction factor is 1. The book's equations 6.10 and 6.13
    also move `m1 A1` from the proliferating cells to the dying chain, which would make the untreated tumour shrink at
    `r - m1 < 0`, so the chain is fed by the irradiated compartments alone and the tumour starts with no damaged cells.
    The book derives `Us(0)` from a dose without its bioavailability and volume, so the initial concentration is given
    directly. The system has the compartments `tumour.A1` to `tumour.A6`, the radiosensitizer `tumour.Us`, the
    accumulated dose `tumour.u_tot`, and the fractions as `fraction` events.

    Args:
        A1:
            The initial tumour volume, all proliferating.

        Us:
            The initial plasma concentration of the radiosensitizer.

        r:
            The growth rate.

        m1:
            The transit rate of the damaged cells.

        a_gamma:
            The inhibition of proliferation per unit of accumulated dose.

        alpha:
            The linear coefficient of the linear-quadratic system.

        beta:
            The quadratic coefficient of the linear-quadratic system.

        ap:
            The potency of the radiosensitizer in raising the cell kill.

        au:
            The potency of the radiosensitizer in raising the accumulated dose.

        du:
            The elimination rate of the radiosensitizer.

        dose:
            The dose of a fraction.

        period:
            The time between fractions.

        start:
            The time of the first fraction.

        fractions:
            The number of fractions.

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
        - Cardilin et al. 2019
    """

    _topics = ('radiotherapy', 'ode', 'linear-quadratic', 'events', 'dosing')

    def __init__(
        self,
        *,
        A1: float = 27.0,
        Us: float = 2.0,
        r: float = 0.04,
        m1: float = 0.26,
        a_gamma: float = 0.004,
        alpha: float = 0.054,
        beta: float = 0.0054,
        ap: float = 0.42,
        au: float = 0.15,
        du: float = 5.544,
        dose: float = 2.0,
        period: float = 1.0,
        start: float = 0.125,
        fractions: int = 10,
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
        self.A1 = A1
        self.Us = Us
        self.r = r
        self.m1 = m1
        self.a_gamma = a_gamma
        self.alpha = alpha
        self.beta = beta
        self.ap = ap
        self.au = au
        self.du = du
        self.dose = dose
        self.period = period
        self.start = start
        self.fractions = fractions

    def _build_system(self) -> System:
        """Return the system of a xenograft tumour irradiated in fractions.

        The linear-quadratic system scores the fractions. The growth holds the division rate `r`, which the damaged
        cells divide at too, and the transit holds the rate `m1` of every step of the damaged cells toward removal.
        """
        tumour = IrradiatedTumourElement(
            'tumour',
            A1=self.A1,
            Us=self.Us,
        )
        irradiation = IrradiationInteraction(
            'fraction',
            target='tumour',
            alpha=self.alpha,
            beta=self.beta,
            ap=self.ap,
            au=self.au,
            dose=self.dose,
            period=self.period,
            start=self.start,
            fractions=self.fractions,
        )
        interactions = [
            Interaction(
                'growth',
                roles={'target': 'tumour'},
                constants={'r': self.r, 'a_gamma': self.a_gamma},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tumour.A1'),
                        rate=s.get_value('r')
                        * s.get_value('tumour.A1')
                        * exp(-s.get_value('a_gamma') * s.get_value('tumour.u_tot')),
                    ),
                    DynamicLaw(target=s.get_value('tumour.A5'), rate=-s.get_value('r') * s.get_value('tumour.A5')),
                    DynamicLaw(target=s.get_value('tumour.A6'), rate=2 * s.get_value('r') * s.get_value('tumour.A5')),
                ],
            ),
            Interaction(
                'transit',
                roles={'target': 'tumour'},
                constants={'m1': self.m1},
                laws=lambda s: [
                    DynamicLaw(target=s.get_value('tumour.A5'), rate=-s.get_value('m1') * s.get_value('tumour.A5')),
                    DynamicLaw(target=s.get_value('tumour.A6'), rate=-s.get_value('m1') * s.get_value('tumour.A6')),
                    DynamicLaw(
                        target=s.get_value('tumour.A2'),
                        rate=s.get_value('m1')
                        * (s.get_value('tumour.A5') + s.get_value('tumour.A6') - s.get_value('tumour.A2')),
                    ),
                    DynamicLaw(
                        target=s.get_value('tumour.A3'),
                        rate=s.get_value('m1') * (s.get_value('tumour.A2') - s.get_value('tumour.A3')),
                    ),
                    DynamicLaw(
                        target=s.get_value('tumour.A4'),
                        rate=s.get_value('m1') * (s.get_value('tumour.A3') - s.get_value('tumour.A4')),
                    ),
                ],
            ),
            ReactionInteraction(
                'sensitizer_elimination',
                target='tumour',
                reactants={'Us': 1},
                k=self.du,
            ),
            irradiation,
        ]
        return System(self.label, components=[tumour, *interactions])


SYSTEM = 'lq_radiosensitizer'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = LQRadiosensitizerSystem().prepare().simulate(observers=[observer], horizon=np.arange(161) * 0.25)

# %%
# Surviving fractions
# -------------------
# A fraction of dose `d` leaves `exp(-(1 + ap Us)(alpha d + beta d^2))` of the proliferating cells, so without the
# radiosensitizer every fraction leaves `exp(-alpha d - beta d^2) = 0.878`. The radiosensitizer lowers the survival of
# the first fractions, while it lasts, and the treated tumour stays smaller than the one irradiated alone.

alpha, beta, ap, dose = 0.054, 0.0054, 0.42, 2.0
names = list(trajectory.problem.states.names)
cells, sensitizer = names.index('tumour.A1'), names.index('tumour.Us')
survival = [event.after[cells] / event.before[cells] for event in trajectory.events]
predicted = [
    np.exp(-(1 + ap * event.before[sensitizer]) * (alpha * dose + beta * dose**2)) for event in trajectory.events
]
alone = LQRadiosensitizerSystem(Us=0.0).prepare().simulate(horizon=np.arange(161) * 0.25)


def total(run):
    """Return the total tumour volume of a run."""
    return sum(run.get_values(f'tumour.A{index}') for index in range(1, 7))


fig, (bars, volume) = plt.subplots(1, 2, figsize=(10, 4))
bars.bar(np.arange(1, len(survival) + 1), survival, label='simulated')
bars.plot(np.arange(1, len(predicted) + 1), predicted, 'o', color='black', label='linear-quadratic')
bars.axhline(np.exp(-alpha * dose - beta * dose**2), color='grey', linestyle=':', label='without radiosensitizer')
bars.set_ylim(0.7, 0.9)
bars.set_xlabel('fraction')
bars.set_ylabel('surviving fraction of A1')
bars.set_title('Each fraction leaves the linear-quadratic share')
bars.legend()
volume.plot(trajectory.times, total(trajectory), label='with radiosensitizer')
volume.plot(alone.times, total(alone), label='radiation alone')
volume.set_xlabel('time (days)')
volume.set_ylabel('tumour volume (mm³)')
volume.set_title('The tumour shrinks, then regrows')
volume.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. A fraction without radiosensitizer leaves
# `exp(-alpha d - beta d^2)` of the cells, and after the last fraction the cells regrow at the inhibited rate.

check_system(LQRadiosensitizerSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_tightly(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


alpha, beta, dose = 0.054, 0.0054, 2.0
run = _run_tightly(LQRadiosensitizerSystem(Us=0.0, alpha=alpha, beta=beta, dose=dose), until=15.0, dt=0.5)
index = list(run.problem.states.names).index('tumour.A1')
fractions = [event for event in run.events if event.label == 'fraction']
assert len(fractions) == 10
for event in fractions:
    assert abs(event.after[index] / event.before[index] - np.exp(-alpha * dose - beta * dose**2)) < 1e-6

run = _run_tightly(LQRadiosensitizerSystem(Us=0.0), until=60.0, dt=0.5)
times, cells = run.times, run.get_values('tumour.A1')
assert np.allclose(run.get_values('tumour.u_tot')[-1], 10 * 2.0)
after = times >= 10.0
rate = 0.04 * np.exp(-0.004 * 20.0)
assert np.allclose(cells[after], cells[after][0] * np.exp(rate * (times[after] - times[after][0])), rtol=1e-6)
