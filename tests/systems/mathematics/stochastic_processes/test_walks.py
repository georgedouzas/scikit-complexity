"""Test the `_walks` module of `skcomplex.systems.mathematics.stochastic_processes`."""

import math
import time

import networkx as nx
import numpy as np
import pytest
from scipy import stats

from skcomplex.core.errors import ValidationError
from skcomplex.systems.mathematics.stochastic_processes import (
    AgeingRandomWalkSystem,
    OrnsteinUhlenbeckSystem,
    PersistentAgeingWalkSystem,
    PersistentRandomWalkSystem,
    RandomWalkSystem,
    RandomWalkWithMemorySystem,
    WeakeningOrnsteinUhlenbeckSystem,
)

from ....conftest import _horizon
from ..conftest import _final, _run


def _memory_msd(t, alpha, sigma):
    """Return the exact mean squared displacement of the random walk with memory after `t` steps from rest."""
    xx = xv = vv = 0.0
    for _ in range(t):
        xx, xv, vv = xx + 2 * xv + vv, alpha * (xv + vv), alpha**2 * vv + sigma**2
    return xx


def test_random_walk_spreads_diffusively_and_drifts_with_bias():
    """Test that the variance of unbiased walkers grows as `rate t` and biased walkers drift as `rate (2 bias - 1)`."""
    positions = _run(RandomWalkSystem(n_walkers=500, random_state=0), 50).get_values('walkers.x')[-1]
    assert abs(positions.mean()) < 1.0
    assert positions.var() == pytest.approx(50, rel=0.15)
    assert _run(RandomWalkSystem(n_walkers=500, bias=0.75, random_state=0), 50).get_values('walkers.x')[
        -1
    ].mean() == pytest.approx(
        25,
        rel=0.1,
    )


def test_weakening_ornstein_uhlenbeck_has_student_tails():
    """Test that the stationary density is Student's t with `2 nu - 1` degrees of freedom, `nu = k ℓ² / 2D`."""
    positions = _run(WeakeningOrnsteinUhlenbeckSystem(n_particles=500, D=0.25), 20, dt=0.1).get_values('particles.x')[
        -100:
    ]
    expected = stats.t(df=3).ppf(0.95) / math.sqrt(3)
    assert np.quantile(np.abs(positions), 0.9) == pytest.approx(expected, rel=0.1)


def test_ageing_random_walk_slows_its_up_steps():
    """Test that up steps grow linearly without ageing and as the square root of the steps for `nu = 1`."""
    ups = _run(AgeingRandomWalkSystem(n_walkers=200, nu=0.0), 100).get_agents('walkers', 100).values['ups']
    assert ups.mean() == pytest.approx(50, rel=0.05)
    ups = _run(AgeingRandomWalkSystem(n_walkers=200, nu=1.0), 100).get_agents('walkers', 100).values['ups']
    assert ups.mean() == pytest.approx(math.sqrt(100) - 1, rel=0.2)


@pytest.mark.slow
def test_ageing_random_walk_up_steps_grow_as_the_square_root():
    """Test that 2000 walkers with `p = 0.5` and `nu = 1` take about `sqrt(1000)` up steps in 1000 steps."""
    ups = _final(AgeingRandomWalkSystem(n_walkers=2000, p=0.5, nu=1.0), 1000).get_agents('walkers', 1).values['ups']
    assert ups.mean() == pytest.approx(math.sqrt(1000), rel=0.05)


@pytest.mark.slow
def test_persistent_ageing_walk_shares_its_decision_times():
    """Test that walkers with `beta = 0.5` share about 200 decisions, `t^(1 - beta) / (1 - beta)`, in 10,000 steps."""
    walkers = _final(PersistentAgeingWalkSystem(n_walkers=5, beta=0.5), 10_000).get_agents('walkers', 1).values
    assert np.unique(walkers['decisions']).size == 1
    assert walkers['decisions'][0] == pytest.approx(200, abs=2)


@pytest.mark.slow
def test_persistent_ageing_walk_without_ageing_is_a_simple_random_walk():
    """Test that walkers with `beta = 0` have a mean squared displacement of `t`."""
    positions = _final(PersistentAgeingWalkSystem(n_walkers=4000, beta=0.0), 100).get_agents('walkers', 1).values['x']
    assert np.mean(positions**2) == pytest.approx(100, rel=0.05)


def test_persistent_random_walk_diffuses_faster():
    """Test that persistent walkers have a mean squared displacement per step of `(1 + rho) / (1 - rho) = 4`."""
    positions = _final(PersistentRandomWalkSystem(n_walkers=2000, persistence=0.8, random_state=0), 1000).get_values(
        'walkers.x',
    )[-1]
    assert np.mean(positions**2) / 1000 == pytest.approx(4.0, rel=0.1)


def test_random_walk_with_memory_follows_the_exact_displacement():
    """Test that the mean squared displacement matches the exact second moments of the walk."""
    positions = _final(RandomWalkWithMemorySystem(n_walkers=4000), 500).get_values('walkers.x')[-1]
    assert np.mean(positions**2) == pytest.approx(_memory_msd(500, 0.5, 1.0), rel=0.1)


def test_discrete_random_walk_steps_once_per_unit_of_time():
    """Test that discrete walkers move by one at every step and spread with variance `t`."""
    positions = _run(RandomWalkSystem(n_walkers=2000, time='discrete', start=5, random_state=0), 100).get_values(
        'walkers.x',
    )
    assert (np.abs(np.diff(positions, axis=0)) == 1).all()
    assert positions[-1].mean() == pytest.approx(5, abs=1)
    assert positions[-1].var() == pytest.approx(100, rel=0.1)


def test_discrete_random_walk_gives_the_gamblers_ruin():
    """Test that fair walkers from 3 absorbed at 0 or 10 reach 10 with probability 0.3 and then stay."""
    walk = RandomWalkSystem(n_walkers=4000, time='discrete', start=3, absorbing=(0, 10), random_state=0)
    positions = _run(walk, 500).get_values('walkers.x')
    assert set(positions[-1].tolist()) == {0.0, 10.0}
    assert (positions[-1] == 10).mean() == pytest.approx(0.3, abs=0.03)
    assert ((positions[-2] == 10) <= (positions[-1] == 10)).all()


def test_discrete_random_walk_reflects_at_a_floor():
    """Test that walkers floored at 0 stay nonnegative and sit at 0 with the stationary share `1 - p / q`."""
    positions = _run(
        RandomWalkSystem(n_walkers=4000, time='discrete', bias=0.4, floor=0, random_state=0),
        300,
    ).get_values('walkers.x')
    assert positions.min() == 0
    assert (positions[-1] == 0).mean() == pytest.approx(1 - 0.4 / 0.6, abs=0.03)


@pytest.mark.benchmark
def test_discrete_random_walk_runs_many_long_paths_fast():
    """Test that a thousand walkers over ten thousand steps run in seconds."""
    start = time.perf_counter()
    positions = _run(RandomWalkSystem(n_walkers=1000, time='discrete', random_state=0), 10**4).get_values('walkers.x')
    assert positions.shape == (10**4 + 1, 1000)
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize('boundary', [{'absorbing': (0, 10)}, {'floor': 0}])
def test_random_walk_boundaries_need_discrete_time(boundary):
    """Test that absorbing ends or a floor in continuous time raise a validation error naming the discrete time."""
    with pytest.raises(ValidationError, match="time='discrete'"):
        RandomWalkSystem(**boundary).prepare()


def test_network_random_walk_visits_nodes_in_proportion_to_degree():
    """Test that random walkers occupy the nodes of a connected graph in proportion to their degrees."""
    graph = nx.karate_club_graph()
    trajectory = _run(RandomWalkSystem(walk='network', graph=graph, n_walkers=200, random_state=0), 100)
    nodes = np.concatenate([trajectory.get_agents('walkers', frame).locations for frame in range(20, 101)])
    visits = np.bincount(np.ravel(nodes).astype(int), minlength=graph.number_of_nodes())
    degrees = np.array([degree for _, degree in graph.degree()])
    assert np.corrcoef(visits, degrees)[0, 1] > 0.95


def test_network_walkers_start_together_at_the_start_node():
    """Test that walkers started at node 3 of a cycle sit there in the first frame and at 2 or 4 in the second."""
    trajectory = (
        RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, start=3, random_state=0)
        .prepare()
        .simulate(horizon=1)
    )
    nodes = trajectory.get_values('walkers.node')
    assert nodes[0].tolist() == [3] * 5
    assert set(nodes[1].tolist()) <= {2, 4}


def test_network_walkers_start_at_their_own_nodes_or_at_drawn_ones():
    """Test that a sequence of start nodes places one walker each, and that drawn nodes follow the seed."""
    graph = nx.cycle_graph(10)
    given = (
        RandomWalkSystem(walk='network', graph=graph, n_walkers=3, start=[1, 5, 7], random_state=0)
        .prepare()
        .simulate(horizon=0)
    )
    first = RandomWalkSystem(walk='network', graph=graph, n_walkers=20, random_state=1).prepare().simulate(horizon=0)
    again = RandomWalkSystem(walk='network', graph=graph, n_walkers=20, random_state=1).prepare().simulate(horizon=0)
    assert given.get_values('walkers.node')[0].tolist() == [1, 5, 7]
    assert first.get_values('walkers.node')[0].tolist() == again.get_values('walkers.node')[0].tolist()
    assert len(set(first.get_values('walkers.node')[0].tolist())) > 1


def test_network_walkers_take_their_nodes_from_the_initial_state():
    """Test that `initial_state` places the walkers at the nodes it names."""
    system = RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, random_state=0).prepare()
    trajectory = system.prepare({'walkers.node': [0, 0, 1, 1, 2]}).simulate(horizon=1)
    assert trajectory.get_agents('walkers', 0).locations.tolist() == [0, 0, 1, 1, 2]


def test_network_walkers_refuse_start_nodes_of_the_wrong_length():
    """Test that a sequence of start nodes needs one node per walker."""
    with pytest.raises(ValidationError, match='2 nodes, but there are 5 walkers'):
        RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, start=[0, 1], random_state=0).prepare()


def test_network_master_equation_tends_to_the_stationary_law_of_the_karate_club():
    """Test that `p(t + 1) = p(t) P` from node 0 stays normalized and ends within `1e-6` of `k_i / 2 L`."""
    graph = nx.karate_club_graph()
    system = RandomWalkSystem(walk='master', graph=graph, start=0, random_state=0).prepare()
    ranks = system.simulate(horizon=500).get_values('nodes.rank')
    degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
    assert ranks[0].tolist() == [1.0] + [0.0] * 33
    np.testing.assert_allclose(ranks.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(ranks[-1], degrees / degrees.sum(), atol=1e-6)


@pytest.mark.parametrize('graph', [nx.DiGraph([(0, 1), (1, 0)]), nx.empty_graph(3)])
def test_network_master_equation_refuses_graphs_without_a_stochastic_walk(graph):
    """Test that a directed graph or a graph with an isolated node raises an error in the master equation."""
    with pytest.raises(ValidationError, match='undirected graph without isolated nodes'):
        RandomWalkSystem(walk='master', graph=graph, random_state=0).prepare()


def test_random_walk_rejects_an_unknown_walk():
    """Test that an unknown walk raises an error that names the system and lists the walks."""
    with pytest.raises(ValidationError, match=r"walk 'fokker-planck' of RandomWalkSystem.*line, network, master"):
        RandomWalkSystem(walk='fokker-planck', random_state=0).prepare()


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'graph': nx.cycle_graph(3)}, r"graph of RandomWalkSystem needs a walk on a network"),
        ({'walk': 'network', 'time': 'discrete'}, r"floor of RandomWalkSystem need walk='line'"),
        ({'absorbing': (0, 10)}, r"floor of RandomWalkSystem need steps once per unit of time"),
        ({'bias': 1.5}, r'bias of RandomWalkSystem must lie in \[0, 1\]'),
    ],
)
def test_random_walk_rejects_settings_of_another_walk(settings, message):
    """Test that a setting of another walk or time, or a bias out of range, raises an error that names it."""
    with pytest.raises(ValidationError, match=message):
        RandomWalkSystem(**settings).prepare()


def test_ornstein_uhlenbeck_reaches_its_stationary_variance_at_a_coarse_step():
    """Test that 2000 particles sampled every 5 time units end with the variance D / k within 5%."""
    system = OrnsteinUhlenbeckSystem(n_particles=2000, k=1.0, D=0.25, random_state=2)
    positions = system.prepare().simulate(horizon=_horizon(50, 5)).get_values('particles.x')
    assert float(np.var(positions[-1])) == pytest.approx(0.25, rel=0.05)


def test_ornstein_uhlenbeck_mean_relaxes_exponentially():
    """Test that the mean of particles started at 1 decays as e^-kt to the mean 0 at every frame."""
    system = OrnsteinUhlenbeckSystem(n_particles=10000, k=1.0, mu=0.0, random_state=0)
    trajectory = system.prepare({'particles.x': 1.0}).simulate(horizon=_horizon(5, 0.5))
    means = trajectory.get_values('particles.x').mean(axis=1)
    np.testing.assert_allclose(means, np.exp(-trajectory.times), rtol=0, atol=0.02)
