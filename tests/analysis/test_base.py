"""Test the base of analyses: the binding of settings and the readers of trajectories, arrays, and graphs."""

import dataclasses
import inspect
import sys
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import NN, cos, pi, sin
from sklearn.base import clone

import skcomplex.analysis
from skcomplex import get_tags
from skcomplex.analysis import (
    lyapunov,
    motifs,
    network_measures,
    renormalization,
)
from skcomplex.analysis._base import (
    _composite,
    _get_source_tags,
    _read_fields,
    _read_networks,
    _read_path,
    _read_series,
    _read_snapshots,
)
from skcomplex.analysis._discovery import ANALYSES
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, UpdateTerm
from skcomplex.components.laws.utils import neighbors, reduction, where
from skcomplex.components.spaces import BaseSpace, CellSpace, ContinuousSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.components.types import SystemViewProtocol
from skcomplex.errors import AnalysisError, TagError, ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Period, check_random_state

from ..conftest import (
    HeadingElement,
    _horizon,
    _ideal_gas,
    _ising,
    _logistic_growth,
    _logistic_map,
    _lotka_volterra,
    _poisson_process,
    _queue_run,
    _vicsek,
)
from .conftest import _network_diffusion, _on_off, _replicator, _swarmalators


class BirthDeathElement(Element):
    """Cells whose count `n` grows by births at the rate `birth` and falls by deaths at the rate `death` per cell."""

    def __init__(
        self,
        label: str,
        *,
        n: Annotated[float, NN] = 10.0,
        birth: float = 5.0,
        death: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.n = n
        self.birth = birth
        self.death = death


def _birth_death(label):
    """Return the system of the births and deaths of one count of cells."""

    def laws(s):
        """Return the births and the deaths."""
        n = s.get_value(f'{label}.n')
        return [
            DynamicLaw(jumps={'jump': {'frequency': s.get_value(f'{label}.birth'), 'change': {n: 1}}}),
            DynamicLaw(jumps={'jump': {'frequency': s.get_value(f'{label}.death') * n, 'change': {n: -1}}}),
        ]

    jumps = Interaction('jumps', laws=laws)
    return System(components=[BirthDeathElement(label), jumps])


class PhasedElement(Element):
    """Agent at a point of the plane, with a value named `phase` that is no heading and a periodic heading."""

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.0,
        y: float = 0.0,
        phase: float = 3.0,
        bearing: Annotated[float, Period(2 * pi)] = 0.5,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.y = y
        self.phase = phase
        self.bearing = bearing


class RobotElement(Element):
    """Robots at the points `(x, y)` of the plane, each with the periodic heading `phi`."""

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        y: object = 0.0,
        phi: Annotated[object, Period(2 * pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.y = y
        self.phi = phi


class ReactionSystem(BaseSystem):
    """Cells of a lattice whose amount `u` grows by autocatalysis, built as a `System` once per preparation."""

    def __init__(self, *, shape: tuple[int, ...] = (8,), label: str = 'system') -> None:
        super().__init__(label)
        self.shape = shape

    def _build_system(self) -> System:
        """Return the cells and their autocatalysis."""
        cells = Element('cells', constants={'u': np.ones(self.shape)}, space=LatticeSpace(self.shape))
        autocatalysis = Interaction(
            'autocatalysis',
            constants={'k': 1.0},
            laws=_autocatalysis_laws,
        )
        return System(self.label, components=[cells, autocatalysis])


def _autocatalysis_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the growth of the amount of every cell at the rate `k`."""
    return [DynamicLaw(target=s.get_value('cells.u'), rate=s.get_value('k') * s.get_value('cells.u'))]


def _charging_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the charging of every oscillator toward `S / gamma`."""
    x = s.get_value('oscillators.x')
    return [DynamicLaw(target=s.get_value('oscillators.x', order=1), rate=s.get_value('S') - s.get_value('gamma') * x)]


def _firing_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the firing at the crossing of 1 by the largest charge, which resets it and kicks the others."""
    x, epsilon = s.get_value('oscillators.x'), s.get_value('epsilon')
    reset = where(x >= reduction(x, kind='max'), 0, where(x + epsilon >= 1, 0, x + epsilon))
    return [DynamicLaw(events={'event': {'when': reduction(x, kind='max') - 1, 'reset': {x: reset}, 'direction': 1}})]


def _integrate_and_fire(*, n_oscillators: int = 5) -> System:
    """Return the group `oscillators` of integrate-and-fire oscillators coupled by pulses."""
    charges = check_random_state(0).uniform(0.0, 1.0, n_oscillators)
    return System(
        components=[
            Element('oscillators', states={'x': charges}, constants={'n_members': n_oscillators}),
            Interaction('charging', constants={'S': 2.0, 'gamma': 1.0}, laws=_charging_laws),
            Interaction('fire', constants={'epsilon': 0.1}, laws=_firing_laws),
        ],
    )


def _species_network(request: str) -> System:
    """Return the group `species` of the nodes of a network, which grows or loses nodes by the request `request`."""
    space = NetworkSpace(nx.complete_graph(4))
    species = Element('species', states={'x': [0.25] * 4}, space=space)
    links = Element('links', space=space.get_cells('edges'))
    if request == 'add-node':
        values = {'values': (('x', _draw_abundance),)}
        change = Interaction('change', laws=lambda s: [UpdateTerm(None, 1, request=request, request_params=values)])
    else:
        change = Interaction('change', space=CellSpace(kind='sites'), laws=_removal_laws)
    return System(components=[species, links, change])


def _removal_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the removal of every species with the probability 0.2 per step."""
    del s
    return [UpdateTerm(None, 0.2, request='remove-node')]


def _draw_abundance(rng: np.random.Generator) -> float:
    """Return the abundance of a new species."""
    return float(rng.uniform(0.0, 1.0))


def _drive_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the motion of every robot along its heading and the turn of its heading."""
    robot = s.get_value('robots')
    return [
        DynamicLaw(target=robot.x, rate=s.get_value('speed') * cos(robot.phi)),
        DynamicLaw(target=robot.y, rate=s.get_value('speed') * sin(robot.phi)),
        DynamicLaw(target=robot.phi, rate=s.get_value('turn')),
    ]


def _robots(*, n_robots: int = 6) -> System:
    """Return the robots `robots`, which leave the origin along their headings, spread around the circle."""
    robots = RobotElement(
        'robots',
        x=np.zeros(n_robots),
        y=np.zeros(n_robots),
        phi=np.linspace(0.0, 2 * np.pi, n_robots, endpoint=False),
        n_members=n_robots,
        space=ContinuousSpace(n_dim=2),
    )
    drive = Interaction('drive', constants={'speed': 1.0, 'turn': 0.1}, laws=_drive_laws)
    return System(components=[robots, drive])


def _following_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the acceleration of every car toward the speed `v0`."""
    x = s.get_value('cars.x')
    return [
        DynamicLaw(
            target=x.diff(s.get_value('time'), 2),
            rate=s.get_value('a') * (s.get_value('v0') - x.diff(s.get_value('time'))),
        ),
    ]


def _cars(*, n_cars: int = 10, length: float = 50.0) -> System:
    """Return the cars `cars` on a road of the length `length`, each with a scalar position and a speed."""
    cars = Element(
        'cars',
        states={'x': np.linspace(0.0, length, n_cars, endpoint=False), "x'": np.ones(n_cars)},
        constants={'n_members': n_cars},
        space=ContinuousSpace(extent=(length,)),
    )
    following = Interaction('follow', constants={'a': 1.0, 'v0': 2.0}, laws=_following_laws)
    return System(components=[cars, following])


def _ring_coupling_laws(neighborhood: Neighborhood, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the turn of every phase toward the phases of its neighbours on the ring."""
    theta = s.get_value('ring.theta')
    pull = neighbors(sin(s.get_value('ring.other').theta - theta), neighborhood=neighborhood)
    return [DynamicLaw(target=s.get_value('ring.theta', order=1), rate=s.get_value('omega') + s.get_value('K') * pull)]


def _ring(*, n_oscillators: int = 20, R: int = 3, random_state: int | None = None) -> System:
    """Return the phase oscillators `ring` on a periodic ring, each coupled to its `R` nearest on either side."""
    ring = HeadingElement(
        'ring',
        x=np.arange(n_oscillators, dtype=float).reshape(-1, 1),
        theta=check_random_state(random_state).uniform(0, 2 * np.pi, n_oscillators),
        n_members=n_oscillators,
        space=ContinuousSpace((float(n_oscillators),), boundary='periodic'),
    )
    coupling = Interaction(
        'coupling',
        constants={'omega': 0.0, 'K': 1 / (2 * R)},
        laws=partial(_ring_coupling_laws, Neighborhood('radius', {'radius': R + 0.5})),
    )
    return System(components=[ring, coupling], random_state=random_state)


def _rewiring_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rewiring of an edge whose two voters disagree."""
    return [
        UpdateTerm(
            None,
            (s.get_value('voters.opinion', at='source') - s.get_value('voters.opinion', at='target')) ** 2,
            request='rewire',
        ),
    ]


def _coevolving_voters(*, random_state: int | None = None) -> System:
    """Return the voters `voters` of a regular network, whose edges move away from voters who disagree."""
    graph = nx.random_regular_graph(4, 30, seed=1)
    voters = Element('voters', constants={'opinion': np.array([0.0, 1.0] * 15)}, space=NetworkSpace(graph))
    rewiring = Interaction('rewiring', space=CellSpace(kind='edges'), laws=_rewiring_laws)
    return System(components=[voters, rewiring], random_state=random_state)


def _write(system: SystemViewProtocol) -> None:
    """Repeat the first word and write a new one."""
    words = system.get_agents('words')
    words[0].set_value('count', words[0].get_value('count') + 1.0)
    system.create('words', count=1.0)


def _writing_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the writing of the words of one step."""
    return [DynamicLaw(target=s, update=_write)]


def _vocabulary(*, random_state: int | None = None) -> System:
    """Return the words `words` of a text, which gains a new word and repeats its first word at every step."""
    writing = Interaction('writing', laws=_writing_laws)
    words = Element('words', states={'count': 1.0, 'n_members': 1})
    return System(components=[words, writing], random_state=random_state)


def _noisy_drift_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return a cubic drift and a multiplicative noise of the variables."""
    x = s.get_value('variables.x')
    return [
        DynamicLaw(target=x, rate=0.1 * x - x**3),
        DynamicLaw(target=x, noise=x, noise_params={'convention': 'stratonovich'}),
    ]


def _noisy_drift(*, random_state: int | None = None) -> System:
    """Return the group `variables` of noisy variables, whose interaction is written as a function of laws."""
    drift = Interaction('drift', laws=_noisy_drift_laws)
    variables = Element('variables', states={'x': 1.0}, constants={'n_members': 4})
    return System(components=[variables, drift], random_state=random_state)


def test_analysis_reads_a_trajectory():
    """Test that the series of a trajectory are read by name."""
    trajectory = _lotka_volterra().prepare().simulate(horizon=1.0)
    series = _read_series(trajectory, ['prey.x'])
    assert series.labels == ['prey.x']
    assert series.values.mean(axis=0).tolist() == pytest.approx([trajectory.get_values('prey.x').mean()])


def test_analysis_reads_arrays_as_columns():
    """Test that a series is one column and a two-dimensional array is one series per column."""
    assert _read_series([1.0, 3.0]).values.mean(axis=0).tolist() == [2.0]
    assert _read_series(np.array([[1.0, 2.0], [3.0, 4.0]])).values.mean(axis=0).tolist() == [2.0, 3.0]


def test_analysis_reads_a_graph():
    """Test that a graph is the only frame of the networks of a source."""
    graphs = _read_networks(nx.cycle_graph(5))
    assert [2 * graph.number_of_edges() / graph.number_of_nodes() for graph in graphs] == [2.0]


def test_missing_data_kind_names_the_kinds():
    """Test that reading agents from an ODE trajectory names the data kinds it has."""
    trajectory = _lotka_volterra().prepare().simulate(horizon=1.0)
    with pytest.raises(AnalysisError, match=r'no agent group.*Its data kinds are: series'):
        _read_snapshots(trajectory)


def test_series_of_an_ode():
    """Test that the series of the prey and predators equal the trajectory's columns."""
    trajectory = _lotka_volterra().prepare().simulate(horizon=5.0)
    series = _read_series(trajectory, ['prey.x', 'predators.x'])
    assert series.values.shape == (len(trajectory.times), 2)
    np.testing.assert_array_equal(series.values[:, 0], trajectory.get_values('prey.x'))
    np.testing.assert_array_equal(series.values[:, 1], trajectory.get_values('predators.x'))
    np.testing.assert_array_equal(series.times, trajectory.times)


def test_series_labels_of_every_scalar_series():
    """Test that the series of a trajectory default to its scalar series, labelled by name."""
    trajectory = _lotka_volterra().prepare().simulate(horizon=1.0)
    assert _read_series(trajectory).labels == ['prey.x', 'predators.x']


def test_jump_path_of_a_gillespie_run():
    """Test that the jump path of a birth-death run keeps only the frames where the state changed."""
    trajectory = _birth_death('cells').set_params(random_state=0).prepare().simulate(horizon=_horizon(20, 0.01))
    path = _read_path(trajectory)
    assert path.label == 'cells.n'
    assert np.all(np.diff(path.states) != 0)
    assert np.all(np.abs(np.diff(path.states)) >= 1)
    assert path.times.size < len(trajectory.times)


def test_jump_path_of_an_array_of_states():
    """Test that a series of states keeps the first state and every change, and rejects a grid."""
    path = _read_path(np.array([0, 0, 1, 1, 0]))
    assert path.states.tolist() == [0, 1, 0]
    assert path.times.tolist() == [0.0, 2.0, 4.0]
    with pytest.raises(AnalysisError, match='one series of states'):
        _read_path(np.zeros((2, 2)))


@pytest.mark.slow
def test_fields_of_a_lattice():
    """Test that the frames of a 64 by 64 Ising run of 100 frames have the lattice shape."""
    trajectory = _ising(shape=64, random_state=0).prepare().simulate(horizon=99)
    frames = _read_fields(trajectory, 'spins.spin')
    assert frames.shape == (100, 64, 64)
    np.testing.assert_array_equal(frames, trajectory.get_lattice('spins.spin'))


@pytest.mark.slow
def test_snapshots_unwrap_agent_positions():
    """Test that walkers in a periodic square of side 10 are unwrapped so no step exceeds half the side."""
    trajectory = _vicsek(n_particles=50, v0=1.0, random_state=0).prepare().simulate(horizon=200)
    snapshots = _read_snapshots(trajectory)
    steps = np.linalg.norm(np.diff(snapshots.positions, axis=0), axis=-1)
    assert snapshots.periodic
    assert steps.max() < 5
    assert np.ptp(snapshots.positions) > 10
    assert snapshots.directions.shape == (201, 50)


@pytest.mark.slow
def test_snapshots_of_particle_groups():
    """Test that a particle group gives its positions and velocities in its periodic box."""
    trajectory = _ideal_gas(random_state=0).prepare().simulate(horizon=0.2)
    snapshots = _read_snapshots(trajectory)
    assert snapshots.positions.shape == snapshots.velocities.shape
    assert snapshots.positions.shape[0] == len(trajectory.times)


def test_snapshots_of_scalar_positions():
    """Test that a scalar position and a velocity role give one dimension per frame and member."""
    trajectory = _cars().prepare().simulate(horizon=0.5)
    snapshots = _read_snapshots(trajectory)
    assert snapshots.positions.ndim == 3
    assert snapshots.positions.shape == snapshots.velocities.shape
    assert snapshots.positions.shape[-1] == 1


def test_snapshots_stack_position_components():
    """Test that scalar states of the role position stack into dimensions, with a state of the role direction."""
    trajectory = _robots().prepare().simulate(horizon=0.5)
    snapshots = _read_snapshots(trajectory)
    assert snapshots.positions.shape[-1] == 2
    assert snapshots.directions is not None
    assert 'x' not in snapshots.states


def test_snapshots_refuse_a_group_without_a_position_role():
    """Test that a group with a state named `x` and no position role gives no snapshots."""
    trajectory = _replicator().prepare().simulate(horizon=0.5)
    with pytest.raises(AnalysisError, match='agent group'):
        _read_snapshots(trajectory)


@pytest.mark.parametrize(
    ('system', 'state'),
    [
        (_replicator, 'population.x'),
        (partial(_logistic_map, x=(0.2, 0.4, 0.6)), 'map.x'),
        (_on_off, 'variables.x'),
        (_integrate_and_fire, 'oscillators.x'),
    ],
)
def test_series_of_group_states(system, state):
    """Test that the scalar states of a group without positions are series, one column per member."""
    trajectory = system().prepare().simulate(1.0)
    series = _read_series(trajectory)
    np.testing.assert_array_equal(series.values, trajectory.get_values(state))
    assert series.labels[0] == f'{state}[0]'


def test_series_leave_out_particles_and_jump_paths():
    """Test that a group of particles or of jump paths has no series, while a single jump state keeps one."""
    particles = _ideal_gas(n_molecules=5, random_state=0).prepare().simulate(horizon=1.0)
    paths = _poisson_process(n_processes=2, random_state=0).prepare().simulate(1.0)
    for trajectory in (particles, paths):
        with pytest.raises(AnalysisError, match='no scalar series'):
            _read_series(trajectory)
    single = _birth_death('a').prepare().simulate(horizon=1.0)
    assert _read_series(single).labels == ['a.n']


@pytest.mark.parametrize('request_kind', ['add-node', 'remove-node'])
def test_series_leave_out_variable_groups(request_kind):
    """Test that a variable group has no default series, its rows holding no one member, but can be read by name."""
    trajectory = _species_network(request_kind).set_params(random_state=0).prepare().simulate(horizon=5.0)
    with pytest.raises(AnalysisError, match='no scalar series'):
        _read_series(trajectory)
    series = _read_series(trajectory, ['species.x'])
    np.testing.assert_array_equal(series.values, trajectory.get_values('species.x'))


def test_places_are_positions_and_periodic_values_headings():
    """Test that oscillators placed in a space are particles whose periodic phases are read as their headings."""
    trajectory = _ring(n_oscillators=20, R=3, random_state=0).prepare().simulate(horizon=0.5)
    assert trajectory.problem.elements[0].roles == {'theta': 'direction', 'x': 'position'}
    snapshots = _read_snapshots(trajectory)
    np.testing.assert_array_equal(snapshots.directions, trajectory.get_values('ring.theta'))


@pytest.mark.slow
def test_snapshots_of_headings():
    """Test that the periodic value of moving particles gives the headings of the snapshots, not another state."""
    trajectory = _swarmalators(random_state=0).prepare().simulate(horizon=0.5)
    snapshots = _read_snapshots(trajectory)
    np.testing.assert_array_equal(snapshots.directions, trajectory.get_values('units.theta'))
    assert snapshots.phases is None
    assert 'theta' not in snapshots.states


def test_networks_of_a_network_space():
    """Test that a field on a network gives its graph at every frame."""
    trajectory = _network_diffusion().prepare().simulate(horizon=0.5)
    graphs = _read_networks(trajectory)
    assert len(graphs) == len(trajectory.times)
    assert nx.is_isomorphic(graphs[0], nx.karate_club_graph())


def test_networks_of_a_changing_network_snapshot():
    """Test that a snapshot of a network whose topology changes is read as its graph."""
    trajectory = _coevolving_voters(random_state=0).prepare().simulate(horizon=2.0)
    snapshot = trajectory.get_network(-1)
    graph = _read_networks(snapshot)[0]
    assert sorted(graph.nodes()) == snapshot.nodes.tolist()
    assert graph.number_of_edges() == snapshot.get_graph().number_of_edges()


def test_surface_holds_analysis_functions_and_results():
    """Test that the public names of the analysis package are functions, frozen results, and frozen values."""
    for name in skcomplex.analysis.__all__:
        item = getattr(skcomplex.analysis, name)
        if inspect.isclass(item):
            assert dataclasses.is_dataclass(item)
            assert item.__dataclass_params__.frozen
        else:
            assert inspect.isfunction(item), name


def test_a_system_class_is_read_as_the_composite_of_its_components():
    """Test that a system class that builds its components is read as its composite, other sources as they are."""
    composite = _composite(ReactionSystem(shape=(8,)))
    assert [element.label for element in composite.elements] == ['cells']
    assert 'autocatalysis' in [interaction.label for interaction in composite.interactions]
    values = np.zeros(3)
    assert _composite(values) is values


def test_every_analysis_carries_valid_tags():
    """Test that every analysis carries its tags, with tags of kinds only for kinds of its family."""
    for function in ANALYSES:
        module = sys.modules[function.__module__]
        tags = get_tags(function)
        assert tags.kind == 'analysis', function.__name__
        tags._check()
        for kind in tags.analysis_tags.kinds:
            assert kind in module.KINDS, (function.__name__, kind)


def test_lyapunov_of_a_stochastic_system_names_the_randomness():
    """Test that the Lyapunov exponents of a stochastic system, or of a trajectory of one, raise an error naming it.

    A system whose laws are a function learns that they draw only when it is compiled, so the check prepares it first.
    """
    for system in (_on_off(n_realizations=4, random_state=0), _noisy_drift(random_state=0)):
        for source in (clone(system), system.prepare().simulate(horizon=1.0)):
            with pytest.raises(TagError, match='lyapunov does not fit the randomness stochastic'):
                lyapunov(source)


def test_network_analyses_of_a_system_without_a_network_name_the_space():
    """Test that network analyses of a trajectory of a system without a network space raise an error naming it."""
    trajectory = _logistic_growth().prepare().simulate(horizon=1.0)
    for analysis in (network_measures, motifs, renormalization):
        with pytest.raises(TagError, match=r'does not fit the space none'):
            analysis(trajectory)


def test_tags_are_not_checked_for_data_without_a_system():
    """Test that arrays and graphs carry no tags, so the analyses read them whatever they need."""
    assert _get_source_tags(np.zeros(4)) is None
    assert network_measures(nx.cycle_graph(4)).n_edges.tolist() == [4]
    assert lyapunov([0.5, -1.0]).exponents.tolist() == [0.5, -1.0]


def test_series_analysis_refuses_a_state_of_objects_by_name():
    """Test that an analysis that needs numbers names the state that holds objects."""
    trajectory = _queue_run()
    with pytest.raises(ValidationError, match='The state orders of the agents of queues holds objects'):
        _read_series(trajectory, ['queues.orders'])


def _stay(agent, system):
    """Leave the agent as it is."""


def test_snapshots_read_headings_from_roles_alone():
    """Test that a state named `phase` stays a state, and the state with the role is the heading."""
    walkers = PhasedElement('walkers', n_members=3, space=ContinuousSpace(extent=(1.0, 1.0)))
    still = Interaction(
        'still',
        laws=lambda s: [DynamicLaw(target=s.get_value('walkers'), update=_stay)],
    )
    trajectory = System(components=[walkers, still], random_state=0).prepare().simulate(horizon=2)
    snapshots = _read_snapshots(trajectory, 'walkers')
    assert np.all(snapshots.directions == 0.5)
    assert np.all(snapshots.states['phase'] == 3.0)


def test_series_of_a_growing_group_read_its_reported_size():
    """Test that the default series of a growing vocabulary is its reported number of words, one per frame."""
    trajectory = _vocabulary(random_state=0).prepare().simulate(horizon=20)
    series = _read_series(trajectory)
    assert series.labels == ['words.n_members']
    assert series.values[:, 0].tolist() == [frame['words.n_members'] for frame in trajectory.reporters]
