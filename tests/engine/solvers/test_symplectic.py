"""Test the symplectic solver."""

import dataclasses
import time
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, Expression, oo, sqrt
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import SymplecticSolver
from skcomplex.errors import SolverError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role, Step

from ...conftest import _horizon


def _partial(hamiltonian: Expression, state: Expression) -> Expression:
    """Return the partial derivative of a Hamiltonian with respect to a state, a symbol while it is taken."""
    symbol = SR.symbol()
    return hamiltonian.subs({state: symbol}).diff(symbol).subs({symbol: state})


def _hamiltonian_laws(energy: Callable[[SimpleNamespace], Expression], s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rates `dH/dp` of the coordinates `x` and `y` and `-dH/dq` of the momenta `px` and `py`."""
    hamiltonian = SR(energy(s))
    laws: list[BaseTerm] = []
    for q, p in ((s.get_value('mass.x'), s.get_value('mass.px')), (s.get_value('mass.y'), s.get_value('mass.py'))):
        laws += [
            DynamicLaw(target=q, rate=_partial(hamiltonian, p)),
            DynamicLaw(target=p, rate=-_partial(hamiltonian, q)),
        ]
    return laws


def _hamiltonian(label: str, energy: Callable[[SimpleNamespace], Expression]) -> Interaction:
    """Return the canonical equations of the Hamiltonian `energy` of the plane coordinates of the element `mass`."""
    return Interaction(label, laws=partial(_hamiltonian_laws, energy))


class SoftSphereInteraction(Interaction):
    """Soft repulsion `k * (cutoff - r) ** 2 / 2` between the members of a group within the cutoff."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: float = 1.0,
        k: Annotated[float, RealSet.open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the force of the neighbours within the cutoff on every member."""
        super()._prepare(context)
        s, x = context, context.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = s.get_value('k') * (self.cutoff - distance) ** 2 / 2
        slope = energy.diff(distance).subs({distance: r})
        force = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x', order=2), rate=force)]


def test_a_free_ball_moves_at_its_constant_speed():
    """A ball without forces keeps its speed."""
    ball = Element('ball', states={'x': [0.0], "x'": [2.0]}, space=ContinuousSpace(n_dim=1))
    problem = System(components=[ball]).prepare().simulate(horizon=0).problem
    stepper = SymplecticSolver(dt=0.1).prepare(dataclasses.replace(problem, random_state=0))
    step = Step(0.0, problem.initial_state, problem.initial_constants, 1.0)
    assert stepper.apply(step).state_.round(10).tolist() == [2.0, 2.0]


@pytest.mark.benchmark
def test_interacting_gas_of_100000_runs_in_real_time():
    """Test that 100000 soft spheres with velocity Verlet keep a real-time clock within 0.2 seconds."""
    n = 100_000
    size = float(np.sqrt(n))
    rng = np.random.default_rng(0)
    gas = Element(
        'gas',
        states={'x': rng.uniform(0, size, (n, 2)), "x'": rng.normal(0, 1, (n, 2))},
        constants={'n_members': n},
    )
    system = System(
        components=[gas, SoftSphereInteraction('soft', target='gas', cutoff=1.0)],
        space=ContinuousSpace(extent=(size, size), boundary='reflecting'),
        solver=SymplecticSolver(dt=0.01),
    )
    problem = system.prepare().simulate(horizon=0).problem
    solver = SymplecticSolver(dt=0.01).prepare(dataclasses.replace(problem, until=2.0))
    state, lags = solver.initial_state_, []
    start = time.perf_counter()
    for frame in range(200):
        step = Step(frame * 0.01, state, problem.initial_constants, (frame + 1) * 0.01)
        state = solver.apply(step, final=frame == 199).state_
        lags.append(time.perf_counter() - start - (frame + 1) * 0.01)
    assert max(lags) <= 0.2


class PlaneElement(Element):
    """Element with two canonical pairs of order 1."""

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        y: float = 0.0,
        px: float = 0.0,
        py: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.px = px
        self.py = py


def _oscillator() -> System:
    """Return a harmonic oscillator in the plane written with a Hamiltonian."""
    energy = _hamiltonian(
        'energy',
        lambda s: sum(s.get_value(f'mass.{name}') ** 2 for name in ('px', 'py', 'x', 'y')) / 2,
    )
    return System(components=[PlaneElement('mass'), energy])


def _final_error(backend: type, dt: float) -> float:
    """Return the error of the oscillator at time 10 for an internal step."""
    system = _oscillator().set_params(backend=backend(), solver=SymplecticSolver(order=4, dt=dt)).prepare()
    trajectory = system.simulate(horizon=_horizon(10, 10))
    return float(abs(trajectory.get_values('mass.x')[-1] - np.cos(10.0)))


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend], ids=['numpy', 'numba'])
def test_run_converges_at_fourth_order(backend):
    """Test that halving the step shrinks the error of a Hamiltonian oscillator by a factor between 14 and 18."""
    ratio = _final_error(backend, 0.1) / _final_error(backend, 0.05)
    assert 14 < ratio < 18


@pytest.mark.slow
def test_run_bounds_the_energy_of_a_long_run():
    """Test that the energy of the oscillator drifts by less than 1e-6 over a thousand periods."""
    system = _oscillator().set_params(solver=SymplecticSolver(order=4, dt=0.05)).prepare()
    trajectory = system.simulate(horizon=_horizon(6000, 100))
    energy = sum(trajectory.get_values(f'mass.{name}') ** 2 for name in ('x', 'y', 'px', 'py')) / 2
    assert np.ptp(energy) < 1e-6


def _rotating_energy(s):
    """Return the Hamiltonian of a mass in a rotating frame with a cubic potential."""
    x, y, px, py = (s.get_value(f'mass.{name}') for name in ('x', 'y', 'px', 'py'))
    return (px**2 + py**2) / 2 + py * x - px * y + x**2 * y


def test_prepare_rejects_a_hamiltonian_that_couples_momenta():
    """Test that a Coriolis term with a potential, whose momentum rates read momenta, raises an error with a fix."""
    rotating = _hamiltonian('rotating', _rotating_energy)
    system = System(components=[PlaneElement('mass'), rotating])
    with pytest.raises(SolverError, match=r'rate of mass\.p[xy] reads .*mass\.p[xy].*RungeKuttaSolver'):
        SymplecticSolver(order=4, dt=0.1).prepare(system.prepare()._problem)


def test_prepare_rejects_a_state_that_reads_itself():
    """Test that a damping rate, which reads its own state, admits no split."""
    damping = Interaction(
        'damping',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('mass.px').diff(s.get_value('time')), rate=-s.get_value('mass.px')),
        ],
    )
    system = _oscillator()
    system = System(components=[*system._get_elements(), *system._get_interactions(), damping])
    with pytest.raises(SolverError, match=r'rate of mass\.px reads mass\.px'):
        SymplecticSolver(order=4, dt=0.1).prepare(system.prepare()._problem)
