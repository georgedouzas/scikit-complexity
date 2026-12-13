"""Test the `_movement` module of `skcomplex.systems.general.agents`."""

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import networkx as nx
import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace, LatticeSpace, NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.general.agents import MovementInteraction


class BoldWalkInteraction(MovementInteraction):
    """Walk whose move probability is the parameter `boldness`."""

    def __init__(self, label: str, *, target: Role, boldness: float):
        super().__init__(label, target=target)
        self.boldness = boldness

    def _get_parameter(self, name: str) -> str:
        """Return `boldness` for the move probability."""
        return {'probability': 'boldness'}.get(name, name)


class SureWalkInteraction(MovementInteraction):
    """Walk whose move probability is fixed to 1 without a parameter."""

    def __init__(self, label: str, *, target: Role):
        super().__init__(label, target=target, probability=1.0)


def _walkers(space: BaseSpace, places: Sequence[object], **values: object) -> Element:
    """Return walkers that start at places of a space, given by their values named after its axes.

    A place is a point or a cell, or a node of a network.
    """
    axes = space.prepare().axes_
    points = [place if isinstance(place, tuple) else (place,) for place in places]
    located = {axis: [point[index] for point in points] for index, axis in enumerate(axes)}
    return Element('walkers', values={**values, **located}, n_members=len(places), space=space)


def _budget_walkers(space: BaseSpace, places: Sequence[object], level: object = 10.0) -> Element:
    """Return walkers with a level that their steps cost, ten by default, that start at places of a space."""
    return _walkers(space, places, level=np.broadcast_to(np.asarray(level, dtype=float), len(places)).copy())


def _run(walkers: Element, walk: MovementInteraction, until: int) -> TrajectoryResult:
    """Return the trajectory of walkers under a movement run to a time."""
    return System(elements=[walkers], interactions=[walk], random_state=0).prepare().simulate(until)


def _lattice_walk(until: int, walk: MovementInteraction, size: int = 4) -> TrajectoryResult:
    """Return the trajectory of walkers that start at the middle of a 9 by 9 lattice."""
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * size)
    return _run(walkers, walk, until)


@runtime_checkable
class BudgetView(Protocol):
    """View of a walker, with the level its steps cost."""

    level: float


def _cost(amount: float) -> Callable[[AgentViewProtocol, SystemViewProtocol], None]:
    """Return the cost of a step, which takes an amount of the level of a walker."""

    def pay(agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        del system
        assert isinstance(agent, BudgetView)
        agent.level -= amount

    return pay


@pytest.mark.slow
def test_move_gaussian_steps_spread_as_diffusion():
    """Test that 10,000 Gaussian walkers of variance `2 D` per step have the mean squared displacement `4 D t`."""
    D, until, size = 0.5, 20, 1000.0
    middle = (size / 2, size / 2)
    walkers = _walkers(ContinuousSpace(extent=(size, size), boundary='periodic'), [middle] * 10_000)
    walk = MovementInteraction('walk', target='walkers', step='gaussian', scale=np.sqrt(2 * D))
    trajectory = _run(walkers, walk, until)
    displacements = np.asarray(trajectory.get_agents('walkers', until).locations, dtype=float) - middle
    assert (displacements**2).sum(axis=1).mean() == pytest.approx(4 * D * until, rel=0.05)


def test_move_levy_steps_are_at_least_the_scale():
    """Test that every Lévy step moves a walker by at least the scale."""
    middle = (50.0, 50.0)
    walkers = _walkers(ContinuousSpace(extent=(100.0, 100.0), boundary='periodic'), [middle] * 200)
    walk = MovementInteraction('walk', target='walkers', step='levy', scale=0.5, exponent=1.5)
    trajectory = _run(walkers, walk, 1)
    lengths = np.linalg.norm(np.asarray(trajectory.get_agents('walkers', 1).locations, dtype=float) - middle, axis=1)
    assert lengths.min() >= 0.5


def test_move_neighbor_steps_move_to_adjacent_cells():
    """Test that neighbour steps on a lattice move every walker to one of the four adjacent cells."""
    trajectory = _lattice_walk(5, MovementInteraction('walk', target='walkers'))
    locations = np.asarray([trajectory.get_agents('walkers', frame).locations for frame in range(6)], dtype=int)
    steps = np.abs(np.diff(locations, axis=0)).sum(axis=-1)
    assert np.all(steps == 1)


def test_move_neighbor_steps_follow_the_edges_of_a_network():
    """Test that neighbour steps on a network move every walker along an edge of the graph."""
    graph = nx.path_graph(6)
    walkers = _walkers(NetworkSpace(graph), [2, 3, 4])
    walk = MovementInteraction('walk', target='walkers')
    trajectory = _run(walkers, walk, 10)
    nodes = np.asarray([trajectory.get_agents('walkers', frame).locations for frame in range(11)], dtype=int)
    assert np.all(np.abs(np.diff(nodes, axis=0)) == 1)


def test_move_charges_a_cost_for_every_step():
    """Test that every step takes the amount of the cost from the level of the walker."""
    trajectory = _lattice_walk(3, MovementInteraction('walk', target='walkers', cost=_cost(1.5)))
    assert trajectory.get_agents('walkers', 3).values['level'].tolist() == [5.5] * 4


def test_move_charges_a_function_for_every_step():
    """Test that every step runs a cost function of the walker and the system view."""

    def charge(walker, system):
        """Halve the level of a walker."""
        walker.level = walker.level / 2

    trajectory = _lattice_walk(2, MovementInteraction('walk', target='walkers', cost=charge))
    assert trajectory.get_agents('walkers', 2).values['level'].tolist() == [2.5] * 4


def test_move_without_probability_keeps_walkers_in_place():
    """Test that walkers whose step probability is zero never move or pay."""
    trajectory = _lattice_walk(5, MovementInteraction('walk', target='walkers', probability=0.0, cost=_cost(1.0)))
    assert np.all(np.asarray(trajectory.get_agents('walkers', 5).locations) == 4)
    assert trajectory.get_agents('walkers', 5).values['level'].tolist() == [10.0] * 4


def test_move_rate_draws_a_poisson_number_of_steps():
    """Test that walkers with a rate take a Poisson number of steps of that mean, as their spent level counts."""
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * 500, level=0.0)
    walk = MovementInteraction('walk', target='walkers', rate=2.0, cost=_cost(1.0))
    trajectory = _run(walkers, walk, 10)
    steps = -trajectory.get_agents('walkers', 10).values['level']
    assert steps.mean() == pytest.approx(20.0, rel=0.05)
    assert steps.var() == pytest.approx(20.0, rel=0.2)


def test_move_condition_moves_only_the_agents_where_it_holds():
    """Test that only the walkers whose condition holds move."""
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * 2, level=[1.0, 0.0])
    walk = MovementInteraction('walk', target='walkers', condition=lambda walker, system: walker.level > 0)
    trajectory = _run(walkers, walk, 1)
    locations = np.asarray(trajectory.get_agents('walkers', 1).locations)
    assert np.abs(locations - 4).sum(axis=1).tolist() == [1, 0]


def test_move_accept_rejects_every_step_of_zero_probability():
    """Test that an acceptance of zero keeps every walker in place."""
    walk = MovementInteraction('walk', target='walkers', accept=lambda walker, cell, system: 0.0)
    trajectory = _lattice_walk(3, walk)
    assert np.all(np.asarray(trajectory.get_agents('walkers', 3).locations) == 4)


def test_move_best_steps_climb_a_score():
    """Test that best steps move walkers up a score to its maximum and keep them there."""
    walk = MovementInteraction('walk', target='walkers', step='best', score=lambda walker, cell, system: cell[0])
    trajectory = _lattice_walk(6, walk, size=1)
    assert np.asarray(trajectory.get_agents('walkers', 4).locations).tolist() == [[8, 4]]


def test_move_exclusive_steps_never_share_a_cell():
    """Test that exclusive walkers on a crowded lattice never stand in one cell."""
    cells = [(row, column) for row in range(3) for column in range(3)][:6]
    walkers = _walkers(LatticeSpace((3, 3), metric='chebyshev'), cells)
    walk = MovementInteraction('walk', target='walkers', exclusive=True)
    trajectory = _run(walkers, walk, 10)
    for frame in range(11):
        locations = {tuple(cell) for cell in np.asarray(trajectory.get_agents('walkers', frame).locations).tolist()}
        assert len(locations) == 6


def test_move_function_steps_go_to_the_returned_location():
    """Test that a step function moves every walker to the location it returns."""
    walk = MovementInteraction('walk', target='walkers', step=lambda walker, system: (0, 0))
    trajectory = _lattice_walk(1, walk)
    assert np.asarray(trajectory.get_agents('walkers', 1).locations).tolist() == [[0, 0]] * 4


def test_move_best_steps_with_vision_look_along_the_axes():
    """Test that a best step with a vision of 3 reaches the cell 3 away along an axis, the nearest among ties."""
    walk = MovementInteraction(
        'walk',
        target='walkers',
        step='best',
        score=lambda walker, cell, system: min(cell[0], 7),
        vision=3,
    )
    trajectory = _lattice_walk(2, walk, size=1)
    assert np.asarray(trajectory.get_agents('walkers', 1).locations).tolist() == [[7, 4]]
    assert np.asarray(trajectory.get_agents('walkers', 2).locations).tolist() == [[7, 4]]


def _ring_score(walker: object, cell: tuple[int, int], system: object) -> float:
    """Return 1 for the four cells two steps from the middle of the lattice along an axis, and 0 elsewhere."""
    return float(sorted((abs(cell[0] - 4), abs(cell[1] - 4))) == [0, 2])


@pytest.mark.parametrize('ties', ['nearest', 'first', None])
def test_move_best_steps_with_vision_take_the_first_tied_cell_by_the_nearest_and_first_ties(ties):
    """Test that a best step with a vision takes the first of the tied cells by the ties `'nearest'` and `'first'`."""
    walk = MovementInteraction('walk', target='walkers', step='best', score=_ring_score, vision=2, ties=ties)
    trajectory = _lattice_walk(1, walk, size=20)
    assert {tuple(cell) for cell in np.asarray(trajectory.get_agents('walkers', 1).locations).tolist()} == {(6, 4)}


def test_move_best_steps_with_vision_draw_tied_cells_uniformly_by_the_random_ties():
    """Test that a best step with a vision and the ties `'random'` takes each tied cell equally often."""
    walk = MovementInteraction('walk', target='walkers', step='best', score=_ring_score, vision=2, ties='random')
    trajectory = _lattice_walk(1, walk, size=4000)
    cells, counts = np.unique(np.asarray(trajectory.get_agents('walkers', 1).locations), axis=0, return_counts=True)
    assert sorted(map(tuple, cells.tolist())) == [(2, 4), (4, 2), (4, 6), (6, 4)]
    np.testing.assert_allclose(counts / counts.sum(), [0.25] * 4, atol=0.03)


def test_move_member_schedule_charges_every_walker_in_its_activation():
    """Test that a movement of the member schedule moves every walker once and charges its cost."""
    walk = MovementInteraction('walk', target='walkers', cost=_cost(1.0), schedule='member')
    trajectory = _lattice_walk(3, walk)
    assert trajectory.get_agents('walkers', 3).values['level'].tolist() == [7.0] * 4


@pytest.mark.parametrize(
    'arguments',
    [
        {'schedule': 'parallel'},
        {'vision': 'far'},
        {'step': 'cauchy'},
        {'rate': 0.0},
        {'rate': True},
        {'step': 'best'},
        {'condition': 3},
        {'cost': 'level'},
        {'ties': 'last'},
    ],
)
def test_check_rejects_invalid_arguments(arguments):
    """Test that an unknown step, a bad rate, a best step without score, and bad functions are rejected."""
    with pytest.raises(ValidationError):
        MovementInteraction('walk', target='walkers', **arguments).prepare()


class StrollInteraction(MovementInteraction):
    """Stroll of every walker to a neighbouring cell, a movement whose role has a name of its own."""

    def __init__(
        self,
        label: str,
        *,
        strollers: Role,
        probability: float = 1.0,
        schedule: str = 'random-sequential',
    ) -> None:
        super().__init__(label, target=strollers, probability=probability, schedule=schedule)
        self.strollers = strollers

    def _get_role(self, role: str) -> str:
        """Return the strollers as the target."""
        return 'strollers' if role == 'target' else role


@pytest.mark.parametrize('schedule', ['random-sequential', 'member'])
def test_move_subclass_resolves_its_own_role_name(schedule):
    """Test that a subclass that names its role otherwise moves its agents under both schedules."""
    trajectory = _lattice_walk(1, StrollInteraction('stroll', strollers='walkers', schedule=schedule))
    assert [int(abs(cell - 4).sum()) for cell in trajectory.get_agents('walkers', 1).locations] == [1, 1, 1, 1]


def test_get_parameter_reads_a_renamed_move_probability():
    """Test that a walk that names its move probability `boldness` moves as the plain walk with that probability."""
    plain = _lattice_walk(10, MovementInteraction('walk', target='walkers', probability=0.3), size=50)
    bold = _lattice_walk(10, BoldWalkInteraction('walk', target='walkers', boldness=0.3), size=50)
    np.testing.assert_array_equal(plain.get_agents('walkers', 10).locations, bold.get_agents('walkers', 10).locations)


def test_get_parameter_value_reads_a_fixed_move_probability():
    """Test that a walk that fixes its move probability to 1 without a parameter moves every walker every step."""
    trajectory = _lattice_walk(1, SureWalkInteraction('walk', target='walkers'), size=50)
    locations = np.asarray(trajectory.get_agents('walkers', 1).locations)
    assert (np.abs(locations - 4).sum(axis=1) == 1).all()


def test_step_refuses_an_unknown_value_and_lists_what_it_takes():
    """Test that a step refuses a value that is no name and no function, and lists its names and functions."""
    with pytest.raises(ValidationError, match=r'Unknown step .*a function'):
        MovementInteraction('a', target='b', step=object()).prepare()


def test_move_functions_read_the_parameters_of_the_interaction():
    """Test that a cost reads a parameter of the movement, which `set_params` changes."""

    def pay(walker, system):
        """Take the fare of the movement from the level of a walker."""
        walker.level -= system.get_parameter('fare')

    walk = MovementInteraction('walk', target='walkers', cost=pay, params={'fare': 1.5})
    walkers = _budget_walkers(LatticeSpace((9, 9), metric='manhattan'), [(4, 4)] * 2)
    system = System(elements=[walkers], interactions=[walk], random_state=0)
    assert system.prepare().simulate(2).get_agents('walkers', 2).values['level'].tolist() == [7.0, 7.0]
    system.set_params(walk__fare=0.5)
    assert system.prepare().simulate(2).get_agents('walkers', 2).values['level'].tolist() == [9.0, 9.0]
