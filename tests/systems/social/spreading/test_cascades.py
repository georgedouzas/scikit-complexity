"""Test the `_cascades` module of `skcomplex.systems.social.spreading`."""

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.social.spreading import WattsCascadesSystem

from ..conftest import _run, _values


def test_watts_cascades_depend_on_threshold():
    """Test that one seed on a ring activates every node at threshold 0.5 and only itself at threshold 0.6."""
    spread = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=0.5, random_state=0), 30)
    assert _values(spread, 'nodes', 'active').sum() == 20
    stuck = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=0.6, random_state=0), 30)
    assert _values(stuck, 'nodes', 'active').sum() == 1


def test_synchronous_watts_cascade_grows_by_two_nodes_per_step_on_a_cycle():
    """Test that every node reading the activations of the step start gives the counts 1, 3, 5, 7 on a cycle."""
    system = WattsCascadesSystem(
        graph=nx.cycle_graph(30),
        threshold=0.5,
        update='synchronous',
        random_state=0,
    ).prepare()
    trajectory = system.simulate(horizon=3)
    counts = [int(trajectory.get_agents('nodes', frame).values['active'].sum()) for frame in range(4)]
    assert counts == [1, 3, 5, 7]


def test_sequential_watts_cascade_crosses_several_nodes_in_one_step():
    """Test that nodes reading the activations set before them in a step grow the cascade faster than at once."""
    system = WattsCascadesSystem(graph=nx.cycle_graph(30), threshold=0.5, random_state=0).prepare()
    trajectory = system.simulate(horizon=3)
    assert int(trajectory.get_agents('nodes', 3).values['active'].sum()) > 7


def test_watts_cascades_reject_an_unknown_update():
    """Test that an unknown update raises an error that lists the updates."""
    with pytest.raises(ValidationError, match='random-sequential, synchronous'):
        WattsCascadesSystem(graph=nx.cycle_graph(5), update='parallel', random_state=0).prepare()


def test_watts_activation_holds_the_threshold():
    """Test that the activation holds the threshold, and a seed on a ring stays alone after it is set to 0.6."""
    system = WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=0.5, random_state=0).prepare().system_
    assert system.get_params()['activation__threshold'] == 0.5
    stuck = _run(system.set_params(activation__threshold=0.6), 30)
    assert _values(stuck, 'nodes', 'active').sum() == 1


def test_watts_cascades_take_a_threshold_per_node():
    """Test that a cascade on a ring stops at the first node whose own threshold is too high."""
    start = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), random_state=0), 1)
    seed = int(np.argmax(_values(start, 'nodes', 'active', 0)))
    thresholds = np.full(20, 0.5)
    thresholds[[(seed - 3) % 20, (seed + 3) % 20]] = 0.6
    trajectory = _run(WattsCascadesSystem(graph=nx.cycle_graph(20), threshold=thresholds, random_state=0), 30)
    assert _values(trajectory, 'nodes', 'active').sum() == 5
