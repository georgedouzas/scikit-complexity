"""Test the `_basin_stability` module of `skcomplex.experiments`."""

from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import NN

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace
from skcomplex.errors import ExperimentError, ValidationError
from skcomplex.experiments import basin_stability
from skcomplex.systems import Element, Interaction, System

from ..conftest import _logistic_growth, _logistic_map

BOUNDS = {'duffing.x': (-2.0, 2.0), "duffing.x'": (-2.0, 2.0)}
MAGNETS = [(1.0, 0.0), (-0.5, 0.866025403784), (-0.5, -0.866025403784)]


class ArrivalsElement(Element):
    """Count of arrivals, a whole number."""

    def __init__(self, label, *, count: Annotated[float, NN] = 0) -> None:
        super().__init__(label)
        self.count = count


def _double_well_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the damped double-well oscillator `x'' = -delta x' + x - x^3`."""
    x = s.get_value('duffing.x')
    return [
        DynamicLaw(
            target=x.diff(s.get_value('time'), 2),
            rate=-s.get_value('delta') * x.diff(s.get_value('time')) + x - x**3,
        ),
    ]


def _double_well() -> System:
    """Return the unforced Duffing oscillator `duffing` in a double well, at rest at `x = 1`."""
    well = Interaction('well', constants={'delta': 0.3}, laws=_double_well_laws)
    return System(components=[Element('duffing', states={'x': 1.0, "x'": 0.0}), well])


def _tipping_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the fold of every tipping element, pushed by its tipped neighbours."""
    x = s.get_value('elements.x')
    return [
        DynamicLaw(
            target=x.diff(s.get_value('time')),
            rate=-(x**3) + x + neighbors(s.get_value('d') * (s.get_value('elements.other').x + 1)),
        ),
    ]


def _tipping_network(graph: nx.Graph) -> System:
    """Return the tipping elements `elements` on the nodes of a graph, all untipped at `x = -1`."""
    elements = Element('elements', states={'x': np.full(len(graph), -1.0)}, space=NetworkSpace(graph))
    coupling = Interaction('coupling', constants={'d': 0.2}, laws=_tipping_laws)
    return System(components=[elements, coupling])


def _magnet_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the swing of the bob on its string, with friction, above three magnets on the unit circle."""
    x, y = s.get_value('bob.x'), s.get_value('bob.y')
    vx, vy = s.get_value('bob.x', order=1), s.get_value('bob.y', order=1)
    k, q, gamma, d = (s.get_value(name) for name in ('k', 'q', 'gamma', 'd'))
    forces = [
        [gamma * (x0 - x) / ((x0 - x) ** 2 + (y0 - y) ** 2 + d**2) ** 1.5 for x0, y0 in MAGNETS],
        [gamma * (y0 - y) / ((x0 - x) ** 2 + (y0 - y) ** 2 + d**2) ** 1.5 for x0, y0 in MAGNETS],
    ]
    return [
        DynamicLaw(target=s.get_value('bob.x', order=2), rate=-k * x - q * vx + sum(forces[0])),
        DynamicLaw(target=s.get_value('bob.y', order=2), rate=-k * y - q * vy + sum(forces[1])),
    ]


def magnetic_pendulum(*, x: float = 1.0, y: float = 1.5) -> System:
    """Return the bob `bob` of a magnetic pendulum that starts at rest at `(x, y)`, the factory of the runs."""
    params = {'k': 1.0, 'q': 0.2, 'gamma': 1.0, 'd': 0.3}
    swing = Interaction('swing', constants=params, laws=_magnet_laws)
    return System(components=[Element('bob', states={'x': x, 'y': y, "x'": 0.0, "y'": 0.0}), swing])


def _decay(s):
    """Return the decay `x' = -x`."""
    x = s.get_value('bob.x')
    return [DynamicLaw(target=x.diff(s.get_value('time')), rate=-x)]


def decaying_vector():
    """Return the decay of the element `bob`, whose state `x` of shape `(2,)` starts at `[1.0, 1.5]`."""
    decay = Interaction('decay', laws=_decay)
    return System(components=[Element('bob', states={'x': np.array([1.0, 1.5])}), decay])


def start(trajectory):
    """Return the state `bob.x` a run starts from, as a tuple label."""
    return tuple(float(value) for value in trajectory.get_values('bob.x')[0])


def start_of_nodes(trajectory):
    """Return the states `elements.x` of the nodes a run starts from, as a tuple label."""
    return tuple(float(value) for value in trajectory.get_values('elements.x')[0])


def quadrant(trajectory):
    """Return the quadrant the bob of the magnetic pendulum ends in."""
    return (bool(trajectory.get_values('bob.x')[-1] > 0), bool(trajectory.get_values('bob.y')[-1] > 0))


def side(trajectory):
    """Return the well an unforced double-well oscillator settles in."""
    return 'right' if trajectory.get_values('duffing.x')[-1] > 0 else 'left'


@pytest.mark.slow
def test_double_well_basins_are_symmetric():
    """Test that the damped double-well oscillator's two basins hold about half of the initial states each."""
    result = basin_stability(_double_well(), BOUNDS, side, n=80, random_state=0, horizon=np.arange(81) * 0.5)
    assert set(result.fractions) == {'left', 'right'}
    assert result.fractions['left'] == pytest.approx(0.5, abs=3 * result.errors['left'] + 0.05)
    assert len(result.labels) == 80
    assert len(result.rows) == 80


@pytest.mark.slow
def test_vectorised_basins_match_the_serial_runs():
    """Test that basin stability over 200 initial states run as one ensemble equals the serial runs."""
    settings = {'n': 200, 'horizon': np.arange(81) * 0.5, 'random_state': 0}
    serial = basin_stability(_double_well(), BOUNDS, side, **settings)
    vectorised = basin_stability(_double_well(), BOUNDS, side, vectorized=True, **settings)
    assert vectorised.fractions == serial.fractions


def test_invalid_number_of_initial_states_and_bounds():
    """Test that zero initial states or no bounds raise errors naming them."""
    with pytest.raises(ValidationError, match='n = 0'):
        basin_stability(_double_well(), BOUNDS, side, n=0)
    with pytest.raises(ValidationError, match='bounds of at least one initial state'):
        basin_stability(_double_well(), {}, side)


def test_counting_states_start_from_integers():
    """Test that the starts of a state whose domain holds integers are integers within the bounds."""
    arrivals = Interaction(
        'arrivals',
        laws=lambda s: [DynamicLaw(jumps={'jump': {'frequency': 1.0, 'change': {s.get_value('queue.count'): 1}}})],
    )
    system = System(components=[ArrivalsElement('queue'), arrivals])
    result = basin_stability(
        system,
        {'queue.count': (0, 5)},
        lambda trajectory: 'long' if trajectory.get_values('queue.count')[-1] > 5 else 'short',
        n=40,
        random_state=0,
        horizon=np.arange(3.0),
    )
    starts = [row['queue.count'] for row in result.rows]
    assert all(float(start).is_integer() and 0 <= start <= 5 for start in starts)
    assert {0, 5} <= set(starts)
    assert len(result.labels) == 40


def test_vectorised_basins_of_a_system_match_separate_runs():
    """Test that the basins of the logistic map run as one element of many members equal those of separate runs."""

    def phase(trajectory):
        return 'high' if trajectory.get_values('map.x')[-1] > 0.6 else 'low'

    settings = {'n': 20, 'horizon': np.arange(102.0), 'random_state': 0}
    serial = basin_stability(_logistic_map(r=3.2), {'map.x': (0.05, 0.95)}, phase, **settings)
    vectorised = basin_stability(_logistic_map(r=3.2), {'map.x': (0.05, 0.95)}, phase, vectorized=True, **settings)
    assert serial.labels == vectorised.labels
    assert set(serial.labels) == {'high', 'low'}


@pytest.mark.slow
def test_two_components_lie_off_the_diagonal():
    """Test that a range on a vector state draws every component on its own, and the runs start from the rows."""
    result = basin_stability(decaying_vector(), {'bob.x': (-2, 2)}, start, n=200, horizon=[0.0, 0.1], random_state=0)
    assert all(set(row) == {'bob.x[0]', 'bob.x[1]'} for row in result.rows)
    assert result.labels == [(row['bob.x[0]'], row['bob.x[1]']) for row in result.rows]
    diagonal = [row for row in result.rows if abs(row['bob.x[0]'] - row['bob.x[1]']) < 1e-9]
    assert len(diagonal) < 2


def test_vectorised_runs_of_a_vector_state_match_the_serial_runs():
    """Test that the vectorised runs of a vector state hold the same rows and labels as the serial runs."""
    settings = {'n': 20, 'horizon': [0.0, 0.1], 'random_state': 0}
    serial = basin_stability(decaying_vector(), {'bob.x': (-2, 2)}, start, **settings)
    vectorised = basin_stability(decaying_vector(), {'bob.x': (-2, 2)}, start, vectorized=True, **settings)
    assert vectorised.rows == serial.rows
    assert vectorised.labels == serial.labels


def test_nodes_of_a_network_element_start_from_their_own_values():
    """Test that the two nodes of a tipping network start from the two values of their row."""
    system = _tipping_network(nx.path_graph(2))
    result = basin_stability(system, {'elements.x': (-2, 2)}, start_of_nodes, n=5, horizon=0.1, random_state=0)
    assert result.labels == [(row['elements.x[0]'], row['elements.x[1]']) for row in result.rows]
    assert all(first != second for first, second in result.labels)


def test_per_component_ranges():
    """Test that every component of a vector state draws from the range of its indexed path."""
    bounds = {'bob.x[0]': (-2, 2), 'bob.x[1]': (5, 6)}
    result = basin_stability(decaying_vector(), bounds, start, n=20, horizon=[0.0, 0.1], random_state=0)
    assert all(-2 <= first <= 2 and 5 <= second <= 6 for first, second in result.labels)


def test_one_component_given():
    """Test that a component no path names keeps the initial value of the system."""
    result = basin_stability(decaying_vector(), {'bob.x[1]': (5, 6)}, start, n=10, horizon=[0.0, 0.1], random_state=0)
    assert all(first == 1.0 and 5 <= second <= 6 for first, second in result.labels)


@pytest.mark.parametrize('vectorized', [False, True])
def test_an_index_out_of_range_is_rejected(vectorized):
    """Test that an index out of range raises an error naming the path and the shape."""
    with pytest.raises(ValidationError, match=r'bob\.x\[2\].*\(2,\)'):
        basin_stability(decaying_vector(), {'bob.x[2]': (-2, 2)}, start, n=3, horizon=0.1, vectorized=vectorized)


def test_an_index_on_a_scalar_is_rejected():
    """Test that an index on a scalar state raises an error naming the path and the shape."""
    with pytest.raises(ValidationError, match=r'population\.x\[0\].*\(\)'):
        basin_stability(_logistic_growth(), {'population.x[0]': (0.1, 1)}, lambda run: 0, n=3, horizon=1)


def test_a_lambda_classifier_on_processes_is_rejected_before_any_run():
    """Test that a classifier that cannot be pickled raises an error saying what to do."""
    with pytest.raises(ExperimentError, match=r"<lambda>.*module level.*executor='thread'"):
        basin_stability(_logistic_growth(), {'population.x': (0.1, 10)}, lambda run: 0, n=2, executor='process')


@pytest.mark.slow
def test_a_module_level_classifier_runs_on_processes():
    """Test that a classifier defined at module level runs on processes, the regression of issue #121."""
    bounds = {'x': (-2, 2), 'y': (-2, 2)}
    result = basin_stability(magnetic_pendulum, bounds, quadrant, n=4, horizon=1, executor='process')
    assert sum(result.fractions.values()) == pytest.approx(1.0)


def test_labels_keep_their_type():
    """Test that a classifier that returns a tuple gives tuple labels and fractions keyed by them."""
    result = basin_stability(_logistic_growth(), {'population.x': (0.1, 10)}, lambda run: ('a', 1), n=3, horizon=1)
    assert result.labels == [('a', 1)] * 3
    assert result.fractions == {('a', 1): 1.0}


def test_an_unhashable_label_is_rejected():
    """Test that a label that is not hashable raises an error naming it."""
    with pytest.raises(ValidationError, match=r"\['a'\]"):
        basin_stability(_logistic_growth(), {'population.x': (0.1, 10)}, lambda run: ['a'], n=3, horizon=1)
