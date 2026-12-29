"""
# Stem-cell differentiation

Under continuous therapy the normal lineage overshoots, collapses, and recovers, and the eight compartments settle on
a steady state in which the mutation of normal progenitors feeds a small malignant population.
"""

# %%
# The example builds `StemCellDifferentiationSystem` with the constants and initial cells of the book of Padmanabhan,
# Meskin, and Al Moustafa (2021), a mutation rate drawn once with the seed 0, and continuous therapy, and runs for 2000
# time units. The observer saves every frame with the default blueprint, whose primary view is the time series of the
# eight compartments.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Literal

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import pulse
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

THERAPIES = ('none', 'pulsed', 'continuous')


class StemCellDifferentiationElement(Element):
    """Normal and malignant lineages of stem cells and their progeny.

    The stem cells are quiescent, and the progeny are progenitors, basal cells, and differentiated cells.

    In each lineage the quiescent stem cells become progenitors at the rate `k12` and progenitors return at the rate
    `k21 (1 - NPr / (NPr + NPinf))`. Progenitors renew logistically, become basal cells, and basal cells
    differentiate. The renewal of normal progenitors gets the feedback `beta0 (1 - ND / (ND + kappa0))` of the
    differentiated cells. Normal progenitors mutate into malignant ones at the rate `m1`. A therapy multiplies the
    death rates of the progenitors and the basal cells by its dose, and that of the normal progenitors also by
    `1 + delta` times their renewal rate. A pulsed therapy multiplies them by 4 more for the time of its pulse.

    The element holds the states and has no laws of its own. The interactions of `StemCellDifferentiationSystem` hold
    the constants.

    Args:
        label:
            The label of the tissue.

        NSq:
            The initial normal quiescent stem cells.

        NPr:
            The initial normal progenitors.

        NBs:
            The initial normal basal cells.

        ND:
            The initial normal differentiated cells.

        ASq:
            The initial malignant quiescent stem cells.

        APr:
            The initial malignant progenitors.

        ABs:
            The initial malignant basal cells.

        AD:
            The initial malignant differentiated cells.
    """

    def __init__(
        self,
        label: str,
        *,
        NSq: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        NPr: Annotated[float, RealSet.closed_open(0, oo)] = 1000.0,
        NBs: Annotated[float, RealSet.closed_open(0, oo)] = 2000.0,
        ND: Annotated[float, RealSet.closed_open(0, oo)] = 2000.0,
        ASq: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        APr: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        ABs: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        AD: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.NSq = NSq
        self.NPr = NPr
        self.NBs = NBs
        self.ND = ND
        self.ASq = ASq
        self.APr = APr
        self.ABs = ABs
        self.AD = AD


class StemCellDifferentiationSystem(BaseSystem):
    """The eight-compartment system of normal and malignant stem-cell lineages.

    The system includes feedback and therapy.

    Each lineage runs from quiescent stem cells through progenitors and basal cells to differentiated cells, and normal
    progenitors mutate into malignant ones. The mutation rate `m1 = m0 (1 + w)` carries the random factor `w`, which is
    drawn once per run from the uniform distribution on `[0, 1)` with the seed. The constants and the initial cells are
    those of the book's table, with `beta0` at the top of its range. The book gives no value for `delta`, so it defaults
    to 1, and no times for the pulse of a pulsed therapy. The book prints the death rates off the pulse as the death
    rates times the dose, and the system keeps that. Time is in the units of the source. Under the continuous therapy
    the lineages settle on a steady state in which the mutation feeds a small malignant population. The system has the
    normal cells `tissue.NSq`, `tissue.NPr`, `tissue.NBs`, and `tissue.ND` and the malignant cells `tissue.ASq`,
    `tissue.APr`, `tissue.ABs`, and `tissue.AD`.

    Args:
        m0:
            The mutation rate without the random factor.

        beta0:
            The feedback constant.

        d2:
            The death rate of normal progenitors.

        delta:
            The weight of the renewal in the death the therapy causes to normal progenitors.

        therapy:
            The mode of therapy, `'none'`, `'pulsed'`, or `'continuous'`.

        start:
            The time the pulse of a pulsed therapy starts.

        duration:
            The duration of the pulse of a pulsed therapy.

        d1:
            The death rate of normal quiescent stem cells.

        d3:
            The death rate of normal basal cells.

        d4:
            The death rate of normal differentiated cells.

        d5:
            The death rate of malignant quiescent stem cells.

        d6:
            The death rate of malignant progenitors.

        d7:
            The death rate of malignant basal cells.

        d8:
            The death rate of malignant differentiated cells.

        k12:
            The rate at which normal quiescent stem cells become progenitors.

        k21:
            The largest rate at which normal progenitors return to quiescence.

        k23:
            The rate at which normal progenitors become basal cells.

        k34:
            The rate at which normal basal cells differentiate.

        k56:
            The rate at which malignant quiescent stem cells become progenitors.

        k65:
            The largest rate at which malignant progenitors return to quiescence.

        k67:
            The rate at which malignant progenitors become basal cells.

        k78:
            The rate at which malignant basal cells differentiate.

        r1:
            The renewal rate of normal progenitors.

        r2:
            The renewal rate of normal basal cells.

        r3:
            The renewal rate of malignant progenitors.

        r4:
            The renewal rate of malignant basal cells.

        NPinf:
            The saturation constant of the return of normal progenitors.

        APinf:
            The saturation constant of the return of malignant progenitors.

        NPmax:
            The largest number of normal progenitors.

        APmax:
            The largest number of malignant progenitors.

        Nbmax:
            The largest number of normal basal cells.

        Abmax:
            The largest number of malignant basal cells.

        kappa0:
            The number of differentiated cells that halves the feedback.

        up:
            The dose of the pulsed therapy.

        uc:
            The dose of the continuous therapy.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random factor of the mutation rate.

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
        - Calmelet et al. 2010
    """

    _topics = ('stem cells', 'cancer stem cells', 'ode', 'feedback', 'random')

    def __init__(
        self,
        *,
        m0: float = 0.005,
        beta0: float = 5.0,
        d2: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        delta: float = 1.0,
        therapy: Literal['none', 'pulsed', 'continuous'] = 'continuous',
        start: float = 100.0,
        duration: float = 100.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0001,
        d3: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        d4: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d5: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        d6: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        d7: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        d8: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        k12: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        k21: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        k23: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        k34: Annotated[float, RealSet.closed_open(0, oo)] = 0.06,
        k56: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        k65: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        k67: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        k78: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        r3: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        r4: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        NPinf: Annotated[float, RealSet.open(0, oo)] = 100.0,
        APinf: Annotated[float, RealSet.open(0, oo)] = 100.0,
        NPmax: Annotated[float, RealSet.open(0, oo)] = 10000.0,
        APmax: Annotated[float, RealSet.open(0, oo)] = 50000.0,
        Nbmax: Annotated[float, RealSet.open(0, oo)] = 10000.0,
        Abmax: Annotated[float, RealSet.open(0, oo)] = 5000.0,
        kappa0: Annotated[float, RealSet.open(0, oo)] = 2000.0,
        up: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
        uc: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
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
        self.m0 = m0
        self.beta0 = beta0
        self.d2 = d2
        self.delta = delta
        self.therapy = therapy
        self.start = start
        self.duration = duration
        self.d1 = d1
        self.d3 = d3
        self.d4 = d4
        self.d5 = d5
        self.d6 = d6
        self.d7 = d7
        self.d8 = d8
        self.k12 = k12
        self.k21 = k21
        self.k23 = k23
        self.k34 = k34
        self.k56 = k56
        self.k65 = k65
        self.k67 = k67
        self.k78 = k78
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        self.r4 = r4
        self.NPinf = NPinf
        self.APinf = APinf
        self.NPmax = NPmax
        self.APmax = APmax
        self.Nbmax = Nbmax
        self.Abmax = Abmax
        self.kappa0 = kappa0
        self.up = up
        self.uc = uc

    def _check(self) -> None:
        """Raise an error for an unknown therapy or a negative start or duration of the pulse.

        Raises:
            ValidationError:
                The therapy is unknown, or the start or the duration of the pulse is negative.
        """
        super()._check()
        if self.therapy not in THERAPIES:
            error_msg = (
                f'The therapy of StemCellDifferentiationSystem {self.label!r} is {self.therapy!r}. Use one of '
                f'{", ".join(THERAPIES)}.'
            )
            raise ValidationError(error_msg)
        for name, value in {'start': self.start, 'duration': self.duration}.items():
            if value < 0:
                error_msg = (
                    f'The {name} of StemCellDifferentiationSystem {self.label!r} is {value!r}. Give a '
                    'nonnegative number.'
                )
                raise ValidationError(error_msg)

    @staticmethod
    def _get_normal_renewal(s: SimpleNamespace) -> Expression:
        """Return the renewal rate of normal progenitors, with the rates that `normal_renewal` holds.

        The feedback of the differentiated cells raises it.
        """
        differentiated, progenitors = s.get_value('tissue.ND'), s.get_value('tissue.NPr')
        feedback = s.get_value('normal_renewal.beta0') * (
            1 - differentiated / (differentiated + s.get_value('normal_renewal.kappa0'))
        )
        rate: Expression = (s.get_value('normal_renewal.r1') + feedback) * (
            1 - progenitors / s.get_value('normal_renewal.NPmax')
        )
        return rate

    def _get_therapy_deaths(self, s: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the death rate of normal progenitors under a therapy.

        The factor of the other death rates comes with it. The death of normal progenitors holds the doses and the
        death rates, and the renewal is that of the interaction `normal_renewal`.
        """
        d2, delta = s.get_value('normal_progenitor_death.d2'), s.get_value('normal_progenitor_death.delta')
        if self.therapy == 'continuous':
            uc = s.get_value('normal_progenitor_death.uc')
            return d2 * uc * (1 + delta * self._get_normal_renewal(s)), uc
        if self.therapy == 'pulsed':
            up = s.get_value('normal_progenitor_death.up')
            on = pulse(s.get_value('time'), self.start, self.duration)
            death = d2 * up * (1 + on * delta * self._get_normal_renewal(s))
            return death, up * (1 + 3 * on)
        return d2, SR(1)

    def _build_system(self) -> System:
        """Return the system of the eight-compartment system of stem-cell lineages.

        The lineages are normal and malignant. The renewal of normal progenitors holds its rates and the death of normal
        progenitors the doses and the death rates of the therapy, which the other deaths read as `<label>.<name>`.
        """
        m1 = self.m0 * (1 + check_random_state(self.random_state).uniform())
        tissue = StemCellDifferentiationElement('tissue')
        interactions = [
            ReactionInteraction(
                'normal_quiescent_death',
                target='tissue',
                reactants={'NSq': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'normal_activation',
                target='tissue',
                reactants={'NSq': 1},
                products={'NPr': 1},
                k=self.k12,
            ),
            ReactionInteraction(
                'normal_return',
                target='tissue',
                reactants={'NPr': 1},
                products={'NSq': 1},
                constants={'k21': self.k21, 'NPinf': self.NPinf},
                propensity=lambda s: s.get_value('k21')
                * (1 - s.get_value('tissue.NPr') / (s.get_value('tissue.NPr') + s.get_value('NPinf')))
                * s.get_value('tissue.NPr'),
            ),
            Interaction(
                'normal_renewal',
                constants={'beta0': self.beta0, 'kappa0': self.kappa0, 'r1': self.r1, 'NPmax': self.NPmax},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.NPr'),
                        rate=self._get_normal_renewal(s) * s.get_value('tissue.NPr'),
                    ),
                ],
            ),
            Interaction(
                'normal_progenitor_death',
                constants={'uc': self.uc, 'up': self.up, 'd2': self.d2, 'delta': self.delta},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.NPr'),
                        rate=-self._get_therapy_deaths(s)[0] * s.get_value('tissue.NPr'),
                    ),
                ],
            ),
            ReactionInteraction(
                'mutation',
                target='tissue',
                reactants={'NPr': 1},
                products={'APr': 1},
                k=m1,
            ),
            ReactionInteraction(
                'normal_commitment',
                target='tissue',
                reactants={'NPr': 1},
                products={'NBs': 1},
                k=self.k23,
            ),
            Interaction(
                'normal_basal_death',
                constants={'d3': self.d3},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.NBs'),
                        rate=-s.get_value('d3') * self._get_therapy_deaths(s)[1] * s.get_value('tissue.NBs'),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_differentiation',
                target='tissue',
                reactants={'NBs': 1},
                products={'ND': 1},
                k=self.k34,
            ),
            Interaction(
                'normal_basal_growth',
                constants={'r2': self.r2, 'Nbmax': self.Nbmax},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.NBs'),
                        rate=s.get_value('r2')
                        * (1 - s.get_value('tissue.NBs') / s.get_value('Nbmax'))
                        * s.get_value('tissue.NBs'),
                    ),
                ],
            ),
            ReactionInteraction(
                'normal_death',
                target='tissue',
                reactants={'ND': 1},
                k=self.d4,
            ),
            ReactionInteraction(
                'malignant_quiescent_death',
                target='tissue',
                reactants={'ASq': 1},
                k=self.d5,
            ),
            ReactionInteraction(
                'malignant_activation',
                target='tissue',
                reactants={'ASq': 1},
                products={'APr': 1},
                k=self.k56,
            ),
            ReactionInteraction(
                'malignant_return',
                target='tissue',
                reactants={'APr': 1},
                products={'ASq': 1},
                constants={'k65': self.k65, 'APinf': self.APinf},
                propensity=lambda s: s.get_value('k65')
                * (1 - s.get_value('tissue.APr') / (s.get_value('tissue.APr') + s.get_value('APinf')))
                * s.get_value('tissue.APr'),
            ),
            Interaction(
                'malignant_renewal',
                constants={'r3': self.r3, 'APmax': self.APmax},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.APr'),
                        rate=s.get_value('r3')
                        * (1 - s.get_value('tissue.APr') / s.get_value('APmax'))
                        * s.get_value('tissue.APr'),
                    ),
                ],
            ),
            Interaction(
                'malignant_progenitor_death',
                constants={'d6': self.d6},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.APr'),
                        rate=-s.get_value('d6') * self._get_therapy_deaths(s)[1] * s.get_value('tissue.APr'),
                    ),
                ],
            ),
            ReactionInteraction(
                'malignant_commitment',
                target='tissue',
                reactants={'APr': 1},
                products={'ABs': 1},
                k=self.k67,
            ),
            Interaction(
                'malignant_basal_death',
                constants={'d7': self.d7},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.ABs'),
                        rate=-s.get_value('d7') * self._get_therapy_deaths(s)[1] * s.get_value('tissue.ABs'),
                    ),
                ],
            ),
            ReactionInteraction(
                'malignant_differentiation',
                target='tissue',
                reactants={'ABs': 1},
                products={'AD': 1},
                k=self.k78,
            ),
            Interaction(
                'malignant_basal_growth',
                constants={'r4': self.r4, 'Abmax': self.Abmax},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('tissue.ABs'),
                        rate=s.get_value('r4')
                        * (1 - s.get_value('tissue.ABs') / s.get_value('Abmax'))
                        * s.get_value('tissue.ABs'),
                    ),
                ],
            ),
            ReactionInteraction(
                'malignant_death',
                target='tissue',
                reactants={'AD': 1},
                k=self.d8,
            ),
        ]
        return System(self.label, components=[tissue, *interactions])


SYSTEM = 'stem_cell_differentiation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    StemCellDifferentiationSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 10, observers=[observer])
)

# %%
# Mutation feeds the malignant lineage
# ------------------------------------
# The malignant progenitors barely renew themselves, so at the steady state they are fed by the mutation `m1 NPr` of
# the normal progenitors. Each seed draws another mutation rate in `[m0, 2 m0)`, and the malignant differentiated cells
# at the end should grow with it.

fig, (lineages, mutation) = plt.subplots(1, 2, figsize=(10, 4))
for state, name in [('NPr', 'normal progenitors'), ('ND', 'normal differentiated'), ('AD', 'malignant differentiated')]:
    lineages.semilogy(trajectory.times, trajectory.get_values(f'tissue.{state}').clip(1e-3), label=name)
lineages.set_xlabel('time')
lineages.set_ylabel('cells')
lineages.set_title('The lineages settle under therapy')
lineages.legend()
rates, finals = [], []
for seed in range(8):
    run = StemCellDifferentiationSystem(random_state=seed).prepare().system_
    rates.append(run.get_params()['mutation__k'])
    finals.append(run.prepare().simulate(horizon=np.arange(201) * 10.0).get_values('tissue.AD')[-1])
mutation.plot(rates, finals, 'o')
mutation.set_xlabel('mutation rate m1')
mutation.set_ylabel('final malignant differentiated cells')
mutation.set_title('More mutation, more malignant cells')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the seed fixes the mutation rate, and the lineages settle with a
# malignant population under continuous therapy.

check_system(StemCellDifferentiationSystem(random_state=0))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


STIFF = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-10)


def _run_optional_solver(system, until, dt, solver=None):
    """Return the trajectory of a system with a fixed seed, with its tuned solver unless one is given."""
    system = system if solver is None else system.set_params(solver=solver)
    if 'random_state' in system.get_params(deep=False) and system.get_params(deep=False)['random_state'] is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_frames(until, dt))


built = StemCellDifferentiationSystem(random_state=3).prepare().system_
m1 = built.get_params()['mutation__k']
assert 0.005 <= m1 < 0.01
assert StemCellDifferentiationSystem(random_state=3).prepare().system_.get_params()['mutation__k'] == m1
run = _run_optional_solver(built, until=6000.0, dt=10.0, solver=STIFF)
for state in ('NSq', 'NPr', 'ND', 'APr', 'AD'):
    values = run.get_values(f'tissue.{state}')
    assert values[-1] > 0
    assert abs(values[-1] / values[-21] - 1) < 1e-3
