"""Test the `_springs` module of `skcomplex.systems.physics.mechanics`."""

import numpy as np

from skcomplex.core.components.elements import Element
from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.systems import System
from skcomplex.systems.physics.common.particles import InertiaInteraction
from skcomplex.systems.physics.mechanics import ElasticLinkInteraction, TwoMassSpringDamperSystem

from ....conftest import _horizon
from ..conftest import _run, _series


def test_two_mass_spring_damper_conserves_energy_without_damping():
    """Test that the two masses between walls keep their energy without dampers and forces."""
    trajectory = _run(TwoMassSpringDamperSystem(k=2.0), 20.0, 0.1)
    x1, x2, v1, v2 = _series(trajectory, 'first.x', 'second.x', "first.x'", "second.x'")
    energy = 0.5 * (v1**2 + v2**2) + 0.5 * (x1 - 1) ** 2 + 0.5 * (x2 - 2) ** 2 + (x2 - x1 - 1) ** 2
    assert np.ptp(energy) < 1e-8


def test_elastic_link_conserves_energy_and_momentum():
    """Test that two masses joined by a spring keep their total energy and momentum."""
    masses = [Element('a', values={'x': 0.0}), Element('b', values={'x': 2.0})]
    inertias = [InertiaInteraction('a_inertia', target='a'), InertiaInteraction('b_inertia', target='b', mass=2.0)]
    labels = ('a_inertia', 'b_inertia')
    link = ElasticLinkInteraction('spring', first='a', second='b', k=3.0, length=1.0, inertia=labels)
    solver = ScipyODESolver(rtol=1e-10, atol=1e-12)
    system = System(elements=masses, interactions=[*inertias, link], solver=solver).prepare()
    trajectory = system.prepare({"a.x'": 1.0}).simulate(horizon=_horizon(5, 0.1))
    xa, xb, va, vb = (trajectory.get_values(name) for name in ('a.x', 'b.x', "a.x'", "b.x'"))
    energy = 0.5 * va**2 + 0.5 * 2.0 * vb**2 + 0.5 * 3.0 * (np.abs(xb - xa) - 1.0) ** 2
    np.testing.assert_allclose(energy, energy[0], rtol=1e-6)
    np.testing.assert_allclose(va + 2.0 * vb, 1.0, atol=1e-8)


def test_two_mass_spring_damper_reads_each_mass_from_its_inertia():
    """Test that a heavier second mass, set through its inertia, swings more slowly."""
    system = TwoMassSpringDamperSystem(x1=1.0, x2=2.5).set_params(m2=4.0)
    assert 'm2' in system.get_params()
    heavy = _series(_run(system, 0.5, 0.1), 'second.x')[0]
    light = _series(_run(TwoMassSpringDamperSystem(x1=1.0, x2=2.5), 0.5, 0.1), 'second.x')[0]
    assert heavy[-1] > light[-1]
