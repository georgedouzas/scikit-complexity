"""Test the particle solver of encounter laws against the gain and loss equations."""

import dataclasses
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import bilinear
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.solvers import KineticSolver
from skcomplex.errors import SolverError, TagError
from skcomplex.experiments import ensemble
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role

from ...conftest import _horizon

CLASSES = 9
HORIZON = 2.0
PARTICLES = (1_000, 10_000, 100_000)


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


def _table():
    """Return the transition table where a candidate moves one class toward the field particle with probability 1/2."""
    table = np.zeros((CLASSES, CLASSES, CLASSES))
    for candidate in range(CLASSES):
        for field in range(CLASSES):
            table[candidate, field, candidate + int(np.sign(field - candidate))] += 0.5
            table[candidate, field, candidate] += 0.5
    return table


class ExchangeInteraction(Interaction):
    """Conservative encounters of a population with itself."""

    def __init__(
        self,
        label: str,
        *,
        population: Role,
        eta: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.population = population
        self.eta = eta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the encounter."""
        super()._prepare(context)
        s = context
        x = s.get_value(f'{self.population}.x')
        self.laws_ = [DynamicLaw(target=x, rate=bilinear(s.get_value('eta'), _table(), x, x, conserved=True))]


class TurnoverInteraction(Interaction):
    """Proliferation and destruction of a population by encounters with a fixed field."""

    def __init__(
        self,
        label: str,
        *,
        population: Role,
        field: Role,
    ) -> None:
        super().__init__(label)
        self.population = population
        self.field = field

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the proliferation and the destruction."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.population}.x'),
                rate=bilinear(0.6, None, s.get_value(f'{self.population}.x'), s.get_value(f'{self.field}.x')),
            ),
            DynamicLaw(
                target=s.get_value(f'{self.population}.x'),
                rate=bilinear(-0.2, None, s.get_value(f'{self.population}.x'), s.get_value(f'{self.field}.x')),
            ),
        ]


class DecayInteraction(Interaction):
    """Decay of a density written as a rate law."""

    def __init__(
        self,
        label: str,
        *,
        population: Role,
    ) -> None:
        super().__init__(label)
        self.population = population

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value('population').x, rate=-context.get_value('population').x)]


def _profile():
    """Return a normalised initial profile peaked at a low activity."""
    grid = np.linspace(0.0, 1.0, CLASSES)
    profile = np.exp(-((grid - 0.3) ** 2) / 0.02)
    return profile / profile.sum()


def _system(*others, solver='auto'):
    """Return a wealth distribution over 9 classes with conservative encounters and other interactions."""
    space = LatticeSpace(CLASSES, boundary='fixed')
    return System(
        components=[
            AmountElement('wealth', x=_profile(), space=space),
            ExchangeInteraction('exchange', population='wealth'),
            *others,
        ],
        space=space,
        solver=solver,
    )


def _ode_solution(system):
    """Return the densities of the gain and loss equations at the horizon."""
    return system.prepare().simulate(horizon=np.arange(0.0, HORIZON + HORIZON / 2, HORIZON)).get_values('wealth.x')[-1]


def _mean_error(system, particles, solution, replicates):
    """Return the mean L1 error of the empirical densities against the ODE solution over an ensemble."""

    def error(trajectory):
        """Return the L1 error of the last frame."""
        return float(np.abs(trajectory.get_values('wealth.x')[-1] - solution).sum())

    result = ensemble(
        clone(system).set_params(solver=KineticSolver(n=particles, dt=0.002)),
        replicates=replicates,
        scoring={'error': error},
        random_state=0,
        horizon=np.arange(0.0, HORIZON + HORIZON / 2, HORIZON),
    )
    return float(np.mean(result['score_error']))


@pytest.mark.slow
def test_particles_converge_to_the_ode_solution():
    """Test that the mean error of the particles falls roughly as one over the square root of their number."""
    system = _system()
    solution = _ode_solution(system)
    errors = [_mean_error(system, particles, solution, 16) for particles in PARTICLES]
    slope = np.polyfit(np.log(PARTICLES), np.log(errors), 1)[0]
    assert -0.65 < slope < -0.35
    assert errors[0] > errors[1] > errors[2]


@pytest.mark.slow
def test_particles_keep_the_density_of_conservative_encounters():
    """Test that conservative encounters keep the number of particles, so the total density stays exact."""
    trajectory = (
        _system(solver=KineticSolver(n=2000)).set_params(random_state=1).prepare().simulate(horizon=_horizon(2, 0.5))
    )
    totals = np.asarray(trajectory.get_values('wealth.x')).sum(axis=1)
    np.testing.assert_allclose(totals, totals[0], rtol=1e-12)
    assert np.all(np.asarray(trajectory.get_values('wealth.x')) >= 0)


def test_particles_sample_proliferation_and_destruction():
    """Test that proliferation and destruction change the particle density at the net rate of the equations."""
    space = LatticeSpace(CLASSES, boundary='fixed')
    system = System(
        components=[
            AmountElement('wealth', x=_profile(), space=space),
            AmountElement('field', x=np.full(CLASSES, 1 / CLASSES), space=space),
            TurnoverInteraction('turnover', population='wealth', field='field'),
        ],
        space=space,
        solver=KineticSolver(n=50_000),
        random_state=2,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(2.0))
    total = float(np.sum(trajectory.get_values('wealth.x')[-1]))
    assert total == pytest.approx(np.exp(0.4), rel=0.02)


@pytest.mark.slow
def test_particle_solver_rejects_rate_laws_in_validation():
    """Test that validation reports a rate law with the particle solver."""
    system = _system(DecayInteraction('decay', population='wealth'), solver=KineticSolver())
    with pytest.raises(TagError, match=r'KineticSolver does not fit the law forms rate.*\[solver-unsupported\]'):
        system.prepare()
    assert isinstance(_system(solver=KineticSolver()).prepare().solver_, KineticSolver)


@pytest.mark.slow
def test_particle_solver_rejects_rate_laws_when_run():
    """Test that the particle solver refuses a compiled problem with rate laws."""
    problem = _system(DecayInteraction('decay', population='wealth')).prepare()._problem
    with pytest.raises(SolverError, match='encounter laws alone'):
        KineticSolver().prepare(dataclasses.replace(problem, random_state=0))


def test_kinetic_solver_supports_bilinear_laws():
    """Test that the kinetic solver supports the bilinear laws."""
    assert KineticSolver(n=1000).get_tags().solver_tags.law_forms == {'bilinear'}
