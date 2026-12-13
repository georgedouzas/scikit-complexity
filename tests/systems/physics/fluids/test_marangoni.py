"""Test the `_marangoni` module of `skcomplex.systems.physics.fluids`."""

import numpy as np
import pytest
from scipy.stats import skew

from skcomplex.core.analysis import domains
from skcomplex.systems.physics.fluids import BenardMarangoniSystem

from ....conftest import _horizon


def test_benard_marangoni_forms_hexagons_with_a_free_surface():
    """Test that the thermocapillary term turns isotropic, skewed hexagons out of what are rolls without it."""
    patterns = {}
    for g in (1.0, 0.0):
        system = BenardMarangoniSystem(shape=(32, 32), length=8 * np.pi, g=g, random_state=0)
        field = system.prepare().simulate(horizon=_horizon(200, 10)).get_lattice('layer.u')
        pattern = domains(field[-1], kind='wavelength', kind_params={'spacing': np.pi / 4})
        patterns[g] = (pattern, skew(field[-1].ravel()))
    (hexagons, hexagons_skew), (rolls, rolls_skew) = patterns[1.0], patterns[0.0]
    assert 2 * np.pi / hexagons.wavelength[0] == pytest.approx(1.0)
    assert 2 * np.pi / rolls.wavelength[0] == pytest.approx(1.0)
    assert hexagons.orientation[0] < 0.2
    assert rolls.orientation[0] > 0.9
    assert hexagons_skew > 0.5
    assert abs(rolls_skew) < 0.05
