"""Test the `_external` module of `skcomplex.engine.solvers`."""

import pytest

from skcomplex.engine.solvers import LammpsSolver
from skcomplex.errors import BackendError

from ...conftest import _horizon
from ..compile.conftest import phase_system


@pytest.mark.extra('physics-particles')
def test_lammps_backend_rejects_complex_state():
    """Test that the LAMMPS backend names the complex state it cannot run."""
    with pytest.raises(BackendError, match=r'LAMMPS backend.*complex state osc\.z'):
        phase_system(solver=LammpsSolver()).prepare().simulate(horizon=_horizon(0.1, 0.1))
