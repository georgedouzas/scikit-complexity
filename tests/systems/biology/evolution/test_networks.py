"""Test the `_networks` module of `skcomplex.systems.biology.evolution`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.biology.evolution import CompetitiveJainKrishnaSystem, JainKrishnaSystem, SoleManrubiaSystem

from ..conftest import _run

CATALYSIS = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=float)


def test_sole_manrubia_keeps_its_species_and_extinguishes_in_avalanches():
    """Test that extinct species are replaced, and extinctions come in avalanches of several species."""
    trajectory = _run(SoleManrubiaSystem(random_state=1), 200, 1.0)
    sizes = np.nansum(trajectory.get_values('species.age')[1:] == 0, axis=1)
    assert all(trajectory.get_network(frame).nodes.size == 100 for frame in (0, 100, 200))
    assert sizes.sum() > 50
    assert sizes[100:].max() > 1
    assert np.count_nonzero(sizes[100:] == 0) > 10


def test_jain_krishna_grows_an_autocatalytic_set_that_spans_the_species():
    """Test that the populated species jump from a few to nearly all once an autocatalytic set forms."""
    trajectory = _run(JainKrishnaSystem(random_state=1), 1500, 5.0)
    populated = np.nansum(trajectory.get_values('species.x') > 1e-3, axis=1)
    links = [trajectory.get_network(frame).sources.size for frame in (1, len(trajectory.times) - 1)]
    assert populated[1:40].min() < 20
    assert populated[-1] >= 35
    assert links[1] > links[0]


def test_competition_selects_cooperating_species():
    """Test Jain and Krishna with competition: the share of positive links grows from about a half."""

    def positive_share(links: np.ndarray) -> float:
        matrix = np.array(links, dtype=float)
        np.fill_diagonal(matrix, 0.0)
        return float((matrix[matrix != 0] > 0).mean())

    trajectory = CompetitiveJainKrishnaSystem(random_state=0).prepare().simulate(horizon=300)
    assert positive_share(trajectory.get_agents('species', 0).values['links']) < 0.55
    assert (
        np.mean([positive_share(trajectory.get_agents('species', frame).values['links']) for frame in (200, 250, 300)])
        > 0.65
    )


def _links(trajectory, frame: int) -> list[tuple[int, int]]:
    """Return the sorted links of the network of a frame."""
    snapshot = trajectory.get_network(frame)
    return sorted(zip(snapshot.sources.tolist(), snapshot.targets.tolist(), strict=True))


def test_jain_krishna_without_updates_keeps_its_network():
    """Test that no node or link changes over 100 steps when the network is fixed."""
    system = JainKrishnaSystem(n_species=10, p=0.2, network='fixed', random_state=0)
    links = sorted(system.prepare().system_.elements[0].space.graph.edges)
    trajectory = _run(system, 100, 1.0)
    assert trajectory.problem.topology is None
    assert sorted(system.system_.elements[0].space.graph.edges) == links
    assert not np.isnan(trajectory.get_values('species.x')).any()
    assert trajectory.get_values('species.x').shape == (101, 10)


def test_jain_krishna_on_a_fixed_matrix_reaches_the_perron_vector():
    """Test that the populations on a fixed catalytic matrix approach its Perron eigenvector."""
    system = JainKrishnaSystem(n_species=4, matrix=CATALYSIS, network='fixed', random_state=0)
    trajectory = _run(system, 100, 5.0)
    eigenvalues, eigenvectors = np.linalg.eig(CATALYSIS)
    perron = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
    assert np.abs(trajectory.get_values('species.x')[-1] - perron / perron.sum()).max() < 1e-3
    assert trajectory.problem.topology is None
    assert sorted(system.prepare().system_.elements[0].space.graph.edges) == [(0, 1), (1, 0), (2, 1)]


def test_jain_krishna_on_a_given_matrix_evolves():
    """Test that a given network is the first frame and that its least populated species are replaced."""
    trajectory = _run(JainKrishnaSystem(n_species=4, matrix=CATALYSIS, random_state=0), 30, 1.0)
    assert _links(trajectory, 0) == [(0, 1), (1, 0), (2, 1)]
    assert trajectory.get_network(len(trajectory.times) - 1).nodes.size == 4
    assert max(trajectory.get_network(len(trajectory.times) - 1).nodes.tolist()) >= 4


@pytest.mark.parametrize(
    ('params', 'name'),
    [
        ({'n_species': 4, 'matrix': np.ones((4, 3))}, 'matrix'),
        ({'n_species': 5, 'matrix': CATALYSIS}, 'matrix'),
        ({'network': 'static'}, 'network'),
    ],
)
def test_jain_krishna_rejects_a_bad_matrix_or_network(params, name):
    """Test that a matrix of the wrong size and an unknown network raise naming the system and the parameter."""
    with pytest.raises(ValidationError, match=f'{name} of the system JainKrishnaSystem'):
        JainKrishnaSystem(**params).prepare()


def test_jain_krishna_default_keeps_its_trajectory():
    """Test that the default system keeps the trajectory recorded before the given matrix with the same seed."""
    trajectory = _run(JainKrishnaSystem(n_species=10, random_state=1), 200, 5.0)
    x = trajectory.get_values('species.x')
    expected = {
        10: [
            0.333328208015,
            2.003039e-06,
            0.0,
            2.000435e-06,
            2.000435e-06,
            np.nan,
            0.333328208015,
            2.035833e-06,
            2.000435e-06,
            3.932866e-06,
            0.333327610492,
        ],
        40: [
            0.171571835492,
            0.121320818955,
            0.085786625187,
            0.085786625143,
            0.0,
            np.nan,
            0.121319815443,
            0.121319815443,
            0.121319815443,
            0.08578661595,
            0.085786625187,
        ],
    }
    for frame, values in expected.items():
        np.testing.assert_allclose(x[frame, :11], values, atol=1e-9)
    assert np.isnan(x[:, 11:]).all()
    assert trajectory.get_network(40).sources.tolist() == [0, 6, 8, 7, 10, 4, 0, 2, 1, 9, 1, 3]
    assert trajectory.get_network(40).targets.tolist() == [6, 0, 0, 0, 6, 10, 7, 7, 10, 6, 2, 7]
