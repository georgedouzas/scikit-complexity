"""Systems that the tests of the experiments share, written with the public names of the core."""

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, pi

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import pulse_train
from skcomplex.engine.solvers import ScipyODESolver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

from ..conftest import _logistic_growth

CELL_VOLUME = 2.572e-9
QSP_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-8, atol=1e-6)
QSP_RATES = {
    'capacity': 1e12,
    'proliferation': 0.05,
    'suppression': 1e9,
    'effector_death': 0.1,
    'treg_death': 0.1,
    'inhibition': 0.9,
    'kd': 0.4,
    'period': 14.0,
    'volume': 4.0,
    'clearance': 0.05,
    'k12': 0.2,
    'k21': 0.2,
}


def _henon_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Hénon map `x' = 1 - a x² + y`, `y' = b x`."""
    x, y = s.get_value('map.x'), s.get_value('map.y')
    return [
        DynamicLaw(target=x, update=1 - s.get_value('a') * x**2 + y),
        DynamicLaw(target=y, update=s.get_value('b') * x),
    ]


def _henon(*, a: float = 1.4, b: float = 0.3, label: str = 'henon_map') -> System:
    """Return the Hénon map of the element `map`, which starts at the origin, through the interaction `henon`."""
    return System(
        label,
        components=[
            Element('map', states={'x': 0.0, 'y': 0.0}),
            Interaction('henon', constants={'a': a, 'b': b}, laws=_henon_laws),
        ],
    )


def _get_diameter(s: SimpleNamespace) -> Expression:
    """Return the diameter in centimetres of a sphere of the tumour volume."""
    diameter: Expression = (6 * CELL_VOLUME * s.cancer.x / pi) ** (1 / 3)
    return diameter


def _get_effector_treg_ratio(s: SimpleNamespace) -> Expression:
    """Return the effector T cells per regulatory T cell, with one cell added below."""
    ratio: Expression = s.effector.x / (s.treg.x + 1)
    return ratio


def _qsp_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rates of the cells of a tumour under anti-PD-1 and of the antibody in two compartments."""
    get = s.get_value
    cancer, effector, treg = get('cancer.x'), get('effector.x'), get('treg.x')
    central, peripheral = get('central.x'), get('peripheral.x')
    free = get('kd') / (get('kd') + central / get('volume'))
    killing = get('kill') * (1 - get('inhibition') * free) * cancer * effector
    proliferation = get('proliferation') * effector / (1 + treg / get('suppression'))
    dosing = get('dose') * pulse_train(get('time'), get('period'), 1.0, start=get('start'))
    return [
        DynamicLaw(target=cancer, rate=get('growth') * cancer * (1 - cancer / get('capacity')) - killing),
        DynamicLaw(
            target=effector,
            rate=get('recruitment') * cancer + proliferation - get('effector_death') * effector,
        ),
        DynamicLaw(target=treg, rate=get('treg_recruitment') * cancer - get('treg_death') * treg),
        DynamicLaw(target=central, rate=dosing - (get('clearance') + get('k12')) * central + get('k21') * peripheral),
        DynamicLaw(target=peripheral, rate=get('k12') * central - get('k21') * peripheral),
    ]


class GrowthParamsSystem(BaseSystem):
    """Logistic growth of the population `population` with its model constants `n`, `r`, and `K` on the class."""

    def __init__(
        self,
        *,
        n: float = 10.0,
        r: float = 1.0,
        K: float = 100.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(label, random_state=random_state)
        self.n = n
        self.r = r
        self.K = K

    def _build_system(self) -> System:
        """Return the system of the population and its growth."""
        return _logistic_growth(n=self.n, r=self.r, K=self.K, label=self.label)


class HenonParamsSystem(BaseSystem):
    """Hénon map of the element `map` with its model constants `a` and `b` on the class."""

    def __init__(
        self,
        *,
        a: float = 1.4,
        b: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        super().__init__(label, random_state=random_state)
        self.a = a
        self.b = b

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return _henon(a=self.a, b=self.b, label=self.label)


class TumourSystem(BaseSystem):
    """Reduced QSP model of a tumour under anti-PD-1, with the cells and the antibody as compartments.

    Cancer cells grow logistically at the rate `growth`, effector T cells kill them at the rate `kill` unless free PD-1
    blocks it, the tumour recruits effector and regulatory T cells at the rates `recruitment` and `treg_recruitment`,
    and the antibody enters in doses of `dose` every two weeks from `start`. It records the observables `diameter` and
    `effector_treg_ratio`.
    """

    def __init__(
        self,
        *,
        cancer: float = 4e9,
        effector: float = 1e8,
        treg: float = 5e7,
        growth: float = 0.02,
        kill: float = 1e-10,
        recruitment: float = 0.01,
        treg_recruitment: float = 0.002,
        dose: float = 240.0,
        start: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('diameter', _get_diameter),
            Observable('effector_treg_ratio', _get_effector_treg_ratio),
        ),
    ) -> None:
        super().__init__(label, random_state=random_state, observables=observables)
        self.cancer = cancer
        self.effector = effector
        self.treg = treg
        self.growth = growth
        self.kill = kill
        self.recruitment = recruitment
        self.treg_recruitment = treg_recruitment
        self.dose = dose
        self.start = start

    def _build_system(self) -> System:
        """Return the compartments of the patient and the reactions between them."""
        amounts = {'cancer': self.cancer, 'effector': self.effector, 'treg': self.treg, 'central': 0.0}
        params = {
            **QSP_RATES,
            'growth': self.growth,
            'kill': self.kill,
            'recruitment': self.recruitment,
            'treg_recruitment': self.treg_recruitment,
            'dose': self.dose,
            'start': self.start,
        }
        names = [*amounts, 'peripheral']
        return System(
            self.label,
            components=[
                *[Element(name, states={'x': float(amounts.get(name, 0.0))}) for name in names],
                Interaction('qsp', constants=params, laws=_qsp_laws),
            ],
            solver=QSP_SOLVER,
        )
