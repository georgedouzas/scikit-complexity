"""Test the lowering of conserved noise to link processes on lattices, and its validation."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import NoiseTerm
from skcomplex.components.spaces import LatticeSpace, NetworkSpace
from skcomplex.engine._utils import symbol
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import SDESolver
from skcomplex.enums import NoiseKind
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System


def _conserved(element, amplitude='a'):
    """Return a system of one element with conserved noise whose amplitude is a value of the element."""
    noise = Interaction(
        'noise',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{element.label}.rho'),
                noise=s.get_value(f'{element.label}.{amplitude}'),
                noise_params={'conserved': True},
            ),
        ],
    )
    return System(components=[element, noise])


def _field(shape, boundary='periodic', spacing=1.0):
    """Return a system of one field with conserved noise on a lattice."""
    space = LatticeSpace(shape, spacing=spacing, boundary={'rho': boundary})
    return _conserved(Element('f', states={'rho': 0.0}, constants={'a': 2.0}, space=space))


def _noise_matrix(problem):
    """Return the noise matrix of a problem, one row per state and one column per process."""
    amplitudes = problem.diffusion(0.0, problem.initial_state, problem.initial_constants)
    matrix = np.zeros((problem.initial_state.size, problem.n_processes))
    np.add.at(matrix, (problem.noise_rows, problem.noise_columns), amplitudes)
    return matrix


def test_noise_rejects_conserved_process():
    """Test that a conserved noise law rejects a named process."""
    with pytest.raises(ValidationError, match='on every link'):
        NoiseTerm(symbol('rho'), 1.0, conserved=True, process='common')._check()


def test_compiler_gives_every_link_two_entries():
    """Test that every link process of a periodic lattice adds `a / h` to one site and takes it from its neighbour."""
    matrix = _noise_matrix(_field((4, 3), spacing=0.5).prepare()._problem)
    assert matrix.shape == (12, 24)
    np.testing.assert_allclose(np.sort(matrix, axis=0)[[0, -1]], [[-4.0] * 24, [4.0] * 24])
    np.testing.assert_array_equal(np.count_nonzero(matrix, axis=0), 2)
    np.testing.assert_allclose(matrix.sum(axis=0), 0.0)


def test_compiler_leaves_out_outer_links_of_zero_flux_edges():
    """Test that a zero-flux chain draws its inner links and a silent process for the links that leave it."""
    problem = _field((4,), boundary='zero-flux').prepare()._problem
    matrix = _noise_matrix(problem)
    (block,) = problem.noise_blocks
    np.testing.assert_array_equal(block.factor, [[0.0]])
    used = np.delete(matrix, [3, block.start], axis=1)
    np.testing.assert_array_equal(np.count_nonzero(used, axis=0), 2)
    np.testing.assert_allclose(used.sum(axis=0), 0.0)


def test_compiler_rejects_conserved_amplitude_of_state():
    """Test that a conserved noise whose amplitude reads the field is rejected as out of scope."""
    field = Element('f', states={'rho': 1.0}, space=LatticeSpace((4,)))
    system = _conserved(field, 'rho')
    with pytest.raises(ValidationError, match='reads the states'):
        system.prepare()


def test_validate_reports_conserved_noise_off_lattice():
    """Test that conserved noise on an element that is not a field reports `noise-unsupported` naming lattices."""
    (issue,) = (
        PassCompiler().prepare(_conserved(Element('c', states={'rho': 0.0}, constants={'a': 2.0}))).report_.issues
    )
    assert issue.code == 'noise-unsupported'
    assert 'c.rho' in issue.message
    assert 'LatticeSpace' in issue.fix


def test_validate_reports_conserved_noise_on_network():
    """Test that conserved noise on a field of a network reports `noise-unsupported`."""
    space = NetworkSpace(nx.cycle_graph(5))
    system = _conserved(Element('f', states={'rho': 0.0}, constants={'a': 2.0}, space=space))
    report = PassCompiler().prepare(system).report_
    issues = report.issues
    assert [issue.code for issue in issues] == ['noise-unsupported']


def test_validate_reports_milstein_with_conserved_noise():
    """Test that Milstein with conserved noise is reported with the solvers that draw link processes."""
    (issue,) = PassCompiler(solver=SDESolver(method='milstein')).prepare(_field((4,))).report_.issues
    assert issue.code == 'solver-unsupported'
    assert 'noise conserved' in issue.message
    assert "SDESolver(method='milstein')" in issue.message


def test_validate_accepts_conserved_noise_on_lattice():
    """Test that conserved noise on a lattice field validates under the default solver."""
    assert PassCompiler().prepare(_field((4, 4))).report_.ok


def test_declared_conserved_support():
    """Test that Euler-Maruyama and Heun declare conserved noise and Milstein does not."""
    assert NoiseKind.CONSERVED in SDESolver().get_tags().solver_tags.noise
    assert NoiseKind.CONSERVED in SDESolver(method='heun').get_tags().solver_tags.noise
    assert NoiseKind.CONSERVED not in SDESolver(method='milstein').get_tags().solver_tags.noise
