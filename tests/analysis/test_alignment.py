"""Test the alignment of agents, fields, and series: mean vector, mean rotation, axial order, and mean phase."""

import math
from collections.abc import Callable, Mapping
from dataclasses import FrozenInstanceError
from functools import partial
from types import SimpleNamespace
from typing import Any, Unpack

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import SR, cos, tanh
from scipy.spatial import cKDTree

from skcomplex.analysis import AlignmentResult, alignment
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import draw, mod, neighbors, shift_member
from skcomplex.components.spaces import ContinuousSpace, LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.errors import AnalysisError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, check_random_state

from ..conftest import (
    DrawingInteraction,
    SystemParams,
    _boids,
    _lattice_pairs,
    _poisson_process,
    _vicsek,
)
from .conftest import PhaseElement, _kuramoto, _swarmalators


def _xy_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the energy `-J sum cos(theta_i - theta_j)` of every spin over the temperature."""
    angle = s.get_value('spins.theta')
    energy = -s.get_value('J') * neighbors(cos(angle - s.get_value('spins.other').theta))
    return [StaticLaw(objective=SR(energy) / SR(s.get_value('temperature')), over=angle)]


def _xy_energy(pairs: npt.NDArray[np.intp], J: float, t: float, values: Mapping[str, object]) -> float:
    """Return the energy of the angles of an XY lattice over the pairs of neighbours."""
    del t
    angles = np.asarray(values['spins.theta'], dtype=float)
    return float(-J * np.cos(angles[pairs[:, 0]] - angles[pairs[:, 1]]).sum())


def _xy(
    *,
    shape: int = 64,
    temperature: float = 0.5,
    J: float = 1.0,
    width: float = 1.0,
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the planar spins `spins` of an XY lattice, sampled by rotating one angle at a time."""
    sides = (shape, shape)
    angles = check_random_state(system_params.get('random_state')).uniform(0, 2 * np.pi, size=sides)
    sampling = Interaction(
        'sampling',
        constants={'J': J, 'temperature': temperature},
        laws=_xy_laws,
    )
    return System(
        'system',
        components=[PhaseElement('spins', theta=angles.ravel(), space=LatticeSpace(sides)), sampling],
        solver=MetropolisSolver(moves={'spins.theta': 'rotate'}, width=width),
        observables=(Observable('energy', function=partial(_xy_energy, _lattice_pairs(sides), J)),),
        **system_params,
    )


def _memory_step_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the step `x' = x + v` of every walker and its velocity `v' = alpha v + xi`, with a normal kick."""
    x, v = s.get_value('walkers.x'), s.get_value('walkers.v')
    kick = draw('xi', 'norm', loc=0, scale=s.get_value('sigma'))
    return [
        DynamicLaw(target=x, update=x + v),
        DynamicLaw(target=v, update=s.get_value('alpha') * v + kick),
    ]


def _random_walk_with_memory(
    *,
    n_walkers: int = 2000,
    alpha: float = 0.5,
    sigma: float = 1.0,
    **system_params: Unpack[SystemParams],
) -> System:
    """Return the walkers `walkers` on a line, whose velocity remembers its last value."""
    walkers = Element(
        'walkers',
        states={'x': 0.0, 'v': 0.0},
        constants={'n_members': n_walkers},
        space=ContinuousSpace(n_dim=1),
    )
    step = DrawingInteraction(
        'step',
        constants={'alpha': alpha, 'sigma': sigma},
        laws=_memory_step_laws,
    )
    return System('system', components=[walkers, step], **system_params)


def _optimal_velocity_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the relaxation of every speed to the optimal speed `V0 (tanh(h - hc) + tanh(hc))` of its headway `h`."""
    x, t = s.get_value('cars.x'), s.get_value('time')
    headway = mod(shift_member(x, 1) - x, s.get_value('road_length'))
    goal = s.get_value('V0') * (tanh(headway - s.get_value('hc')) + tanh(s.get_value('hc')))
    return [DynamicLaw(target=x.diff(t, 2), rate=(goal - x.diff(t)) / (1 / s.get_value('a')))]


def _optimal_velocity(
    *,
    n_cars: int = 20,
    length: float = 40.0,
    a: float = 1.0,
    V0: float = 1.0,
    hc: float = 2.0,
    perturbation: float = 0.1,
) -> System:
    """Return the cars `cars` on a ring road, each adapting its speed to the optimal speed of its headway."""
    positions = np.arange(n_cars) * length / n_cars
    positions[0] += perturbation
    speed = V0 * (np.tanh(length / n_cars - hc) + np.tanh(hc))
    cars = Element(
        'cars',
        states={'x': [float(position) for position in positions], "x'": float(speed)},
        constants={'n_members': n_cars},
        space=ContinuousSpace(extent=(length,)),
    )
    following = Interaction(
        'follow',
        constants={'a': a, 'V0': V0, 'hc': hc, 'road_length': length},
        laws=_optimal_velocity_laws,
    )
    return System('system', components=[cars, following])


def _alignment(kind: str, source: object, variables: list[str] | None = None, **settings: object) -> AlignmentResult:
    """Return the alignment analysis of a source for one kind, run."""
    return alignment(source, kind=kind, kind_params=settings, variables=variables)


def _order(kind: str, source: object, **settings: Any) -> np.ndarray:
    """Return the order of every frame of a source for one kind."""
    return _alignment(kind, source, **settings).order


def _vicsek_headings(rng: np.random.Generator, agents: int, noise: float, steps: int) -> np.ndarray:
    """Return the headings of Vicsek agents of speed 0.5 at density 1 after relaxation."""
    side = math.sqrt(agents)
    positions = rng.random((agents, 2)) * side
    headings = rng.uniform(-np.pi, np.pi, agents)
    for _ in range(steps):
        pairs = cKDTree(positions, boxsize=side).query_pairs(1.0, output_type='ndarray')
        sines, cosines = np.sin(headings), np.cos(headings)
        total_sines, total_cosines = sines.copy(), cosines.copy()
        for first, second in ((0, 1), (1, 0)):
            np.add.at(total_sines, pairs[:, first], sines[pairs[:, second]])
            np.add.at(total_cosines, pairs[:, first], cosines[pairs[:, second]])
        headings = np.arctan2(total_sines, total_cosines) + noise * rng.uniform(-0.5, 0.5, agents)
        positions = np.mod(positions + 0.5 * np.column_stack([np.cos(headings), np.sin(headings)]), side)
    return headings


def _kuramoto_phases(rng: np.random.Generator, oscillators: int, coupling: float) -> np.ndarray:
    """Return Kuramoto phases with Lorentzian frequencies of width 1 after relaxation."""
    frequencies = np.tan(np.pi * (np.arange(1, oscillators + 1) / (oscillators + 1) - 0.5))
    phases = rng.uniform(-np.pi, np.pi, oscillators)
    for _ in range(2000):
        order = np.mean(np.exp(1j * phases))
        phases = phases + 0.025 * (frequencies + coupling * np.abs(order) * np.sin(np.angle(order) - phases))
    return phases


def _dorsogna_mill(rng: np.random.Generator, agents: int) -> tuple[np.ndarray, np.ndarray]:
    """Return positions and velocities of a D'Orsogna swarm started turning one way, which settles in a mill."""
    angles = rng.uniform(0, 2 * np.pi, agents)
    radii = rng.uniform(1, 4, agents)
    positions = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    velocities = 1.4 * np.column_stack([-np.sin(angles), np.cos(angles)])
    dt = 0.02
    for _ in range(5000):
        separation = positions[:, None, :] - positions[None, :, :]
        distance = np.linalg.norm(separation, axis=-1) + np.eye(agents)
        strength = (np.exp(-distance / 0.5) / 0.5 - 0.5 * np.exp(-distance / 2.0) / 2.0) / distance
        np.fill_diagonal(strength, 0.0)
        force = np.sum(strength[:, :, None] * separation, axis=1)
        speed_squared = np.sum(velocities**2, axis=1, keepdims=True)
        velocities = velocities + dt * ((1.0 - 0.5 * speed_squared) * velocities + force)
        positions = positions + dt * velocities
    return positions, velocities


@pytest.mark.slow
def test_mean_vector_vicsek_ordering():
    """Test that 1000 Vicsek agents order at noise 0.1 and stay disordered at noise 5."""
    rng = np.random.default_rng(0)
    assert _order('mean-vector', _vicsek_headings(rng, 1000, 0.1, 400))[0] > 0.9
    assert _order('mean-vector', _vicsek_headings(rng, 1000, 5.0, 100))[0] < 3 / math.sqrt(1000)


@pytest.mark.slow
def test_mean_phase_same_on_oscillators_and_headings():
    """Test that Kuramoto phases and Vicsek headings give the same order as unit vectors at those angles."""
    rng = np.random.default_rng(1)
    for angles in (_kuramoto_phases(rng, 2000, 4.0), _vicsek_headings(rng, 1000, 0.1, 400)):
        phases = _alignment('mean-phase', angles)
        order = phases.order[0]
        assert order > 0.6
        assert order * np.exp(1j * phases.phase[0]) == pytest.approx(np.mean(np.exp(1j * angles)), abs=1e-12)
        vectors = np.column_stack([np.cos(angles), np.sin(angles)])
        assert order == pytest.approx(_order('mean-vector', vectors, vectors=True)[0], abs=1e-12)
        assert _order('axial', angles)[0] >= 0


@pytest.mark.slow
def test_mean_rotation_of_a_mill():
    """Test that a D'Orsogna swarm in its mill state has mean rotation above 0.8 and mean vector below 0.2."""
    positions, velocities = _dorsogna_mill(np.random.default_rng(2), 100)
    assert _order('mean-rotation', np.hstack([positions, velocities]))[0] > 0.8
    assert _order('mean-vector', velocities, vectors=True)[0] < 0.2


def test_alignment_of_every_frame_of_a_trajectory():
    """Test that a flock gives one mean-vector, mean-rotation, and axial order per frame between 0 and 1."""
    trajectory = _boids(random_state=0).prepare().simulate(horizon=3)
    for kind in ('mean-vector', 'mean-rotation', 'axial'):
        order = _order(kind, trajectory)
        assert order.shape == (len(trajectory.times),)
        assert np.all((order >= 0) & (order <= 1 + 1e-12))


def test_alignment_checks_its_settings():
    """Test that an unknown kind and a setting the kind ignores raise errors, and that the result is frozen."""
    with pytest.raises(AnalysisError, match='mean-vector, mean-rotation, axial, mean-phase'):
        alignment(np.zeros(10), kind='swirl')
    with pytest.raises(AnalysisError, match="does not read 'vectors'"):
        alignment(np.zeros(10), kind='mean-rotation', kind_params={'vectors': True})
    with pytest.raises(FrozenInstanceError):
        alignment([0.0, 0.0]).order = np.zeros(1)


@pytest.mark.slow
def test_alignment_on_three_domains():
    """Test the mean vector of a Vicsek flock and of an XY lattice, and the mean phase of Kuramoto oscillators."""
    flock = _vicsek(random_state=0).prepare().simulate(horizon=3)
    spins = _xy(random_state=0).prepare().simulate(horizon=3)
    oscillators = _kuramoto(random_state=0).prepare().simulate(horizon=3)
    runs = (
        (_alignment('mean-vector', flock), flock),
        (_alignment('mean-vector', spins), spins),
        (_alignment('mean-phase', oscillators, variables=['oscillators.theta']), oscillators),
    )
    for analysis, trajectory in runs:
        assert analysis.order.shape == (len(trajectory.times),)
        assert np.all((analysis.order >= 0) & (analysis.order <= 1 + 1e-12))
    assert runs[0][0].order == pytest.approx(flock.get_values('polarization'), abs=1e-9)
    angles = spins.get_lattice('spins.theta')
    assert runs[1][0].order == pytest.approx(np.abs(np.exp(1j * angles).mean(axis=(1, 2))), abs=1e-12)
    phases = oscillators.get_values('oscillators.theta')
    assert runs[2][0].order == pytest.approx(np.abs(np.exp(1j * phases).mean(axis=1)), abs=1e-12)


def test_alignment_of_a_field_of_vectors():
    """Test that frames of a field of three-dimensional vectors give the length of their mean unit vector."""
    field = np.zeros((2, 4, 4, 3))
    field[0, ..., 2] = 2.0
    field[1, ..., 0] = np.where(np.arange(4) % 2, 1.0, -1.0)
    assert _order('mean-vector', field, vectors=True).tolist() == [1.0, 0.0]


def test_alignment_of_velocities_along_a_line():
    """Test that agents moving along a line align by the sign of their velocities, per frame and per member."""
    trajectory = _random_walk_with_memory(n_walkers=200, random_state=0).prepare().simulate(horizon=5.0)
    signs = np.sign(trajectory.get_values('walkers.v'))
    expected = np.abs(np.where(signs == 0, 0.0, signs).mean(axis=1))
    assert _alignment('mean-vector', trajectory).order == pytest.approx(expected, abs=1e-12)
    assert _alignment('mean-phase', _optimal_velocity().prepare().simulate(horizon=1.0)).order[-1] == 1.0


@pytest.mark.parametrize(
    ('system', 'state'),
    [pytest.param(_swarmalators, 'units.theta', marks=pytest.mark.slow), (_kuramoto, 'oscillators.theta')],
)
def test_alignment_reads_phases(system: Callable[..., System], state: str) -> None:
    """Test that particles and series of periodic values give the synchrony of their angles, not their observables."""
    trajectory = system(random_state=0).prepare().simulate(horizon=1.0)
    expected = np.abs(np.exp(1j * trajectory.get_values(state)).mean(axis=1))
    assert _alignment('mean-vector', trajectory).order == pytest.approx(expected, abs=1e-12)


def test_alignment_rejects_a_source_without_a_readable_kind():
    """Test that a trajectory with no agents, field, or series names the kinds read and the kinds held."""
    trajectory = _poisson_process(n_processes=1, random_state=0).prepare().simulate(3.0)
    with pytest.raises(AnalysisError, match='reads agents, field, series, but the trajectory holds path'):
        _alignment('mean-vector', trajectory)


def test_principal_axis_of_a_uniform_tensor_field():
    """A uniform tensor at an angle gives the axis at that angle and its scalar order at every site."""
    angle, order = 0.3, 0.8
    components = order / 2 * np.array([np.cos(2 * angle), np.sin(2 * angle)])
    field = np.tile(components, (1, 3, 4, 1))
    analysis = _alignment('principal-axis', field)
    assert analysis.order.shape == (1, 3, 4)
    assert np.allclose(analysis.order, order)
    assert np.allclose(np.abs(analysis.axes @ np.array([np.cos(angle), np.sin(angle)])), 1.0)


def test_principal_axis_of_a_three_dimensional_tensor():
    """A uniaxial tensor along an axis in 3 dimensions has the order and the axis of its construction."""
    axis = np.array([0.0, 0.0, 1.0])
    tensor = 0.6 * (np.outer(axis, axis) - np.eye(3) / 3)
    components = [tensor[0, 0], tensor[0, 1], tensor[0, 2], tensor[1, 1], tensor[1, 2]]
    analysis = _alignment('principal-axis', [components])
    assert np.allclose(analysis.order, 0.6)
    assert np.allclose(np.abs(analysis.axes[0, 0]), axis)


def test_principal_axis_rejects_a_number_of_components_of_no_symmetric_tensor():
    """A field whose number of components belongs to no symmetric tensor raises an error."""
    with pytest.raises(AnalysisError, match='independent components'):
        _alignment('principal-axis', np.zeros((3, 4)))
