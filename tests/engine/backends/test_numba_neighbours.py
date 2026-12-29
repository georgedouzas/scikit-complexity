"""Test that compiled pair kernels find neighbours in the bounded cell grids of the neighbour search."""

from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR, oo, sqrt
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role

CUTOFF = 2.5


class SoftSphereInteraction(Interaction):
    """Repulsive pair potential `epsilon * (sigma / r) ** 12` between the members of a group within the cutoff."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: float = 1.0,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 1.0,
        sigma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.epsilon = epsilon
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the force of the neighbours within the cutoff on every member."""
        super()._prepare(context)
        s, x = context, context.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = s.get_value('epsilon') * (s.get_value('sigma') / distance) ** 12
        slope = energy.diff(distance).subs({distance: r})
        force = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=force)]


def _gas(positions, space, **settings):
    """Return a gas at positions in a space whose members repel within the cutoff."""
    gas = Element(
        'gas',
        states={'x': positions, "x'": np.zeros_like(positions)},
        constants={'n_members': len(positions)},
    )
    soft = SoftSphereInteraction('soft', target='gas', cutoff=CUTOFF, **settings)
    return System(components=[gas, soft], space=space)


@pytest.fixture(scope='module')
def numba_backend(tmp_path_factory):
    """Return a Numba backend with a test cache directory."""
    return NumbaBackend(cache_dir=tmp_path_factory.mktemp('kernels'))


def _accelerations(system, numba_backend):
    """Return the accelerations of a system at its initial state on the NumPy and the Numba backends."""
    accelerations = []
    for backend in (NumpyBackend(), numba_backend):
        problem = system.set_params(backend=backend).prepare()._problem
        drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
        accelerations.append(problem.states.read(drift, "gas.x'"))
    return accelerations


@pytest.mark.slow
def test_pair_kernel_bounds_grid_of_distant_particles(numba_backend):
    """Test that two particles 1000 cutoffs apart in three dimensions bin into a small grid and feel no force."""
    system = _gas(np.array([[0.0, 0.0, 0.0], [1000 * CUTOFF] * 3]), ContinuousSpace(n_dim=3))
    reference, compiled = _accelerations(system, numba_backend)
    np.testing.assert_array_equal(compiled, reference)
    assert not np.any(compiled)


@pytest.mark.parametrize(
    'period',
    [pytest.param(2.0, marks=pytest.mark.slow), 6.0, pytest.param(9.0, marks=pytest.mark.slow)],
)
def test_pair_kernel_visits_every_cell_of_narrow_periodic_box_once(numba_backend, period):
    """Test that periodic boxes of one, two, and three cells per side count every pair once on both backends."""
    rng = np.random.default_rng(0)
    space = ContinuousSpace(extent=(period, period), boundary='periodic')
    system = _gas(rng.uniform(0, period, (30, 2)), space, sigma=0.3)
    reference, compiled = _accelerations(system, numba_backend)
    assert np.any(reference)
    np.testing.assert_allclose(compiled, reference, rtol=1e-12, atol=1e-12)
