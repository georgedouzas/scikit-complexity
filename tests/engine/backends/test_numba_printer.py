"""Test the `_numba_printer` module of `skcomplex.engine.backends`."""

from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import sqrt

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import laplacian, neighbors
from skcomplex.components.spaces import ContinuousSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import check_random_state

SOFTENING = 1e-12
SMALL_CROWD = {'n_agents': 30}


def _schnakenberg_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Schnakenberg reactions `u' = a - u + u^2 v`, `v' = b - u^2 v`, and the diffusions of both."""
    u, v = s.get_value('cells.u'), s.get_value('cells.v')
    autocatalysis = u**2 * v
    return [
        DynamicLaw(target=u, rate=s.get_value('a') - u + autocatalysis),
        DynamicLaw(target=v, rate=s.get_value('b') - autocatalysis),
        DynamicLaw(target=u.diff(s.get_value('time')), rate=s.get_value('Du') * laplacian(u)),
        DynamicLaw(target=v.diff(s.get_value('time')), rate=s.get_value('Dv') * laplacian(v)),
    ]


def _schnakenberg(
    *,
    shape: tuple[int, int] = (64, 64),
    a: float = 0.1,
    b: float = 0.9,
    Du: float = 1.0,
    Dv: float = 40.0,
    random_state: int | None = None,
    backend: BaseBackend | str = 'auto',
) -> System:
    """Return the Schnakenberg field `cells` on a periodic lattice, near its steady state with small noise."""
    noise = 0.01 * check_random_state(random_state).uniform(-1.0, 1.0, size=shape)
    u, v = (a + b) * (1 + noise), np.full(shape, b / (a + b) ** 2)
    cells = Element('cells', values={'u': u, 'v': v}, space=LatticeSpace(shape))
    reactions = Interaction(
        'equations',
        roles={'target': 'cells'},
        constants={'a': a, 'b': b, 'Du': Du, 'Dv': Dv},
        laws=_schnakenberg_laws,
    )
    return System(components=[cells, reactions], solver=RungeKuttaSolver(dt=0.005), backend=backend)


def _crowd_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the soft repulsion within `2 radius` and the flocking force of the velocities within `reach`."""
    x = s.get_value('agents.x')
    separation = x - s.get_value('agents.other').x
    r = sqrt(separation.dot_product(separation))
    push = s.get_value('epsilon') * (1 - r / (2 * s.get_value('radius'))) ** s.get_value('exponent') * separation / r
    repulsion = neighbors(push, neighborhood=Neighborhood('radius', {'radius': 0.05}))
    summed = neighbors(
        s.get_value('agents.other').x.diff(s.get_value('time')),
        neighborhood=Neighborhood('radius', {'radius': 0.1}),
    )
    flocking = summed / sqrt(summed.dot_product(summed) + SOFTENING)
    return [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=repulsion + flocking)]


def _crowd(*, n_agents: int, backend: BaseBackend, random_state: int) -> System:
    """Return agents in a periodic unit box that repel within 0.05 and flock with the velocities within 0.1."""
    rng = check_random_state(random_state)
    box = ContinuousSpace(extent=(1.0, 1.0), boundary='periodic')
    agents = Element(
        'agents',
        values={'x': rng.uniform(0.0, 1.0, (n_agents, 2)), "x'": rng.uniform(-1.0, 1.0, (n_agents, 2))},
        n_members=n_agents,
        space=box,
    )
    forces = Interaction(
        'forces',
        roles={'target': 'agents'},
        constants={'epsilon': 25.0, 'exponent': 1.5, 'radius': 0.025},
        laws=_crowd_laws,
    )
    return System(components=[agents, forces], space=box, backend=backend)


def test_member_kernels_of_a_small_field_run_serially(tmp_path):
    """Test that the kernels of a 40 by 40 field compile without parallel threads."""
    backend = NumbaBackend(cache_dir=tmp_path)
    _schnakenberg(shape=(40, 40), backend=backend, random_state=0).prepare().simulate(horizon=0.01)
    source = '\n'.join(path.read_text() for path in tmp_path.rglob('skcomplex_kernels_*.py'))
    assert 'parallel=False' in source
    assert 'parallel=True' not in source


@pytest.mark.slow
def test_reductions_of_the_components_of_a_vector_search_their_neighbours_once(tmp_path):
    """Test that the reductions of the two components of a force over the same neighbours run one search."""
    backend = NumbaBackend(cache_dir=tmp_path)
    numba = _crowd(backend=backend, random_state=0, **SMALL_CROWD).prepare().simulate(horizon=0.1)
    source = '\n'.join(path.read_text() for path in tmp_path.rglob('skcomplex_kernels_*.py'))
    numpy = _crowd(backend=NumpyBackend(), random_state=0, **SMALL_CROWD).prepare().simulate(horizon=0.1)
    assert source.count('_radius_neighbours(_pos') == 2
    np.testing.assert_allclose(numba.get_values('agents.x'), numpy.get_values('agents.x'))


@pytest.mark.slow
def test_schnakenberg_field_forms_turing_pattern():
    """Test that a 40 by 40 Schnakenberg field forms its pattern by time 40."""
    trajectory = _schnakenberg(shape=(40, 40), Dv=40.0, random_state=0).prepare().simulate(horizon=40.0)
    u = np.asarray(trajectory.get_values('cells.u'))[-1].reshape(40, 40)
    power = np.abs(np.fft.fft2(u - u.mean())) ** 2
    power[0, 0] = 0.0
    rows, columns = np.unravel_index(np.argmax(power), power.shape)
    wavelength = 40 / np.hypot(min(rows, 40 - rows), min(columns, 40 - columns))
    assert u.std() > 0.5
    assert 10.0 < wavelength < 20.0
