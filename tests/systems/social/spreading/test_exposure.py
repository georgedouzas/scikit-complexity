"""Test the `_exposure` module of `skcomplex.systems.social.spreading`."""

import numpy as np
import pytest

from skcomplex.core.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.systems.social.spreading import HypergraphExposureSisSystem

from ..conftest import _run


def _prevalence(**settings) -> np.ndarray:
    """Return the share of infected participants at every frame of a run of 400 steps."""
    return (
        _run(HypergraphExposureSisSystem(**settings, random_state=0), 400, dt=1)
        .get_values('participants.infected')
        .mean(axis=1)
    )


@pytest.mark.slow
@pytest.mark.parametrize('backend', [NumpyBackend(), NumbaBackend()], ids=['numpy', 'numba'])
def test_hypergraph_exposure_sis_infects_with_the_probability_of_the_doses(backend):
    """Test that the share of runs in which a participant is infected after a step follows its doses."""
    system = HypergraphExposureSisSystem(
        n_nodes=60,
        share=0.4,
        rate=0.3,
        exponent=1.5,
        random_state=2,
        backend=backend,
    ).prepare()
    participants = system.system_.elements[0]
    infected = participants.infected
    doses = np.zeros(60)
    for hyperedge in participants.space.prepare().hyperedges_:
        members = list(hyperedge)
        doses[members] += 0.3 * ((infected[members].sum() - infected[members]) / (len(members) - 1)) ** 1.5
    expected = np.where(infected == 1, 0.95, 1 - np.exp(-doses))
    runs = 200
    hits = np.zeros(60)
    built = system.system_
    for seed in range(runs):
        hits += (
            built.set_params(random_state=seed)
            .prepare()
            .simulate(horizon=np.arange(2.0))
            .get_values('participants.infected')[1]
        )
    error = np.sqrt(np.maximum(expected * (1 - expected), 0.01) / runs)
    assert np.all(np.abs(hits / runs - expected) < 4 * error)


def test_hypergraph_exposure_sis_is_bistable_with_a_supralinear_kernel():
    """Test that with a supralinear kernel the epidemic dies out from a small seed and persists from a large one."""
    assert _prevalence(share=0.01)[-1] == 0
    assert _prevalence(share=0.5)[-50:].mean() > 0.5


def test_hypergraph_exposure_sis_has_one_endemic_state_with_a_linear_kernel():
    """Test that with a linear kernel a small and a large seed reach the same endemic prevalence."""
    small = _prevalence(share=0.01, exponent=1.0, rate=0.03, sizes=(5, 10, 15))
    large = _prevalence(share=0.5, exponent=1.0, rate=0.03, sizes=(5, 10, 15))
    assert small[-50:].mean() > 0.4
    assert abs(small[-50:].mean() - large[-50:].mean()) < 0.05
