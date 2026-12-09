"""Test the `_criminality` module of `skcomplex.systems.social.crowds`."""

import numpy as np

from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.solvers import KineticSolver
from skcomplex.systems.social.crowds import CriminalitySystem

from ....conftest import _horizon


def test_security_forces_respond_to_criminality():
    """Test that recruitment reads the mean criminality, so security grows while crime is high and crime recedes."""
    trajectory = CriminalitySystem(random_state=0).prepare().simulate(horizon=_horizon(60, 2))
    security = trajectory.get_values('security_forces')
    assert security.max() > 5 * security[0]
    assert trajectory.get_values('mean_criminality')[-1] < trajectory.get_values('mean_criminality')[0]
    weak = (
        CriminalitySystem(deterrence=0.0, recruitment=0.0, random_state=0).prepare().simulate(horizon=_horizon(60, 60))
    )
    assert weak.get_values('mean_criminality')[-1] > 0.5


def test_criminality_needs_an_ode_solver():
    """Test that the macro-scale recruitment, a rate law, rules out the particle solver."""
    issues = PassCompiler(solver=KineticSolver()).prepare(CriminalitySystem().prepare().system_).report_.errors
    assert [issue.code for issue in issues] == ['solver-unsupported']


def test_recruitment_holds_the_share_of_every_efficacy_class():
    """Test that the recruitment holds the share of every class, and a class of no share only loses agents."""
    system = CriminalitySystem().prepare().system_
    shares = np.asarray(system.get_params()['recruitment__share'])
    assert shares.sum() == 1.0
    shares[0] = 0.0
    security = system.set_params(recruitment__share=shares).prepare().simulate(horizon=5.0).get_values('security.x')
    assert security[-1][0] < security[0][0]
