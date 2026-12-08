"""Test the `_linear_replicator` module of `skcomplex.systems.biology.evolution`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.biology.evolution import LinearReplicatorSystem

from ..conftest import _run_until
from .conftest import PRECISE


def _perron(matrix: np.ndarray) -> np.ndarray:
    """Return the Perron eigenvector of a matrix, normalised to sum 1."""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    vector = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
    return vector / vector.sum()


def test_two_type_quasispecies_approaches_the_perron_vector():
    """Test that the shares of a two-type matrix approach its Perron vector and keep their total 1."""
    matrix = np.array([[1.0, 0.05], [0.05, 0.9]])
    trajectory = _run_until(LinearReplicatorSystem(matrix=matrix), 100, dt=1.0, solver=PRECISE)
    shares = trajectory.get_values('population.x')
    assert np.abs(shares[-1] - _perron(matrix)).max() < 1e-4
    assert np.abs(shares.sum(axis=1) - 1).max() < 1e-8


def test_autocatalytic_attractor_drops_the_uncatalysed_species():
    """Test that a species without catalyst dies out and the others approach the Perron vector."""
    matrix = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    )
    trajectory = _run_until(LinearReplicatorSystem(matrix=matrix), 100, dt=1.0, solver=PRECISE)
    shares = trajectory.get_values('population.x')[-1]
    assert shares[3] < 1e-6
    assert np.abs(shares - _perron(matrix)).max() < 1e-4
    assert shares == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0], abs=1e-4)


def test_given_shares_start_the_flow():
    """Test that given shares are the first frame."""
    trajectory = _run_until(LinearReplicatorSystem(matrix=np.eye(2), x=[0.25, 0.75]), 1, dt=1.0)
    assert trajectory.get_values('population.x')[0] == pytest.approx([0.25, 0.75])


@pytest.mark.parametrize(
    ('params', 'name'),
    [
        ({'matrix': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}, 'matrix'),
        ({'matrix': [[1.0, -0.1], [0.1, 1.0]]}, 'matrix'),
        ({'matrix': np.eye(2), 'x': [0.2, 0.3, 0.5]}, 'x'),
        ({'matrix': np.eye(2), 'x': [1.2, -0.2]}, 'x'),
        ({'matrix': np.eye(2), 'x': [0.2, 0.3]}, 'x'),
    ],
)
def test_invalid_matrix_or_shares_raise(params, name):
    """Test that a matrix that is not square or Metzler, and shares off the simplex, raise naming the parameter."""
    with pytest.raises(ValidationError, match=f'LinearReplicatorSystem.*{name}|{name}.*LinearReplicatorSystem'):
        LinearReplicatorSystem(**params).prepare()


def test_negative_diagonal_is_allowed():
    """Test that a negative diagonal entry, a death rate, leaves the simplex invariant and passes the checks."""
    LinearReplicatorSystem(matrix=[[-0.5, 1.0], [1.0, 0.2]]).prepare()
