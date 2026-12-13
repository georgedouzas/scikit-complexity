"""Test the `_absorbing_processes` module of `skcomplex.systems.physics.statistical_mechanics`."""

import numpy as np

from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.systems.physics.statistical_mechanics import AbsorbingBirthDeathSystem

from ....conftest import _horizon


def test_absorbing_birth_death_metastable_and_absorbed():
    """Test that the active state fluctuates around `rho_0` and dies out below `nu`.

    The width of the fluctuations is that of Bertin.
    """
    active = (
        AbsorbingBirthDeathSystem(kappa=2.0, backend=NumbaBackend(), random_state=0)
        .prepare()
        .simulate(horizon=_horizon(1000, 0.5))
    )
    density = active.get_values('particles.n')[100:] / 100
    assert abs(density.mean() - 1.0) < 0.05
    assert abs(density.std() / density.mean() - np.sqrt(2.0 / 100)) < 0.02
    absorbed = (
        AbsorbingBirthDeathSystem(kappa=0.5, backend=NumbaBackend(), random_state=0)
        .prepare()
        .simulate(_horizon(100, 0.5))
    )
    assert absorbed.get_values('particles.n')[-1] == 0
