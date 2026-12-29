"""Test the Rerun observer and the visuals."""

import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import I

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, UpdateTerm
from skcomplex.components.laws.utils import contraction
from skcomplex.components.spaces import CellSpace, ContinuousSpace, LatticeSpace, NetworkSpace
from skcomplex.engine.problems import Frame
from skcomplex.engine.viz import (
    AgentsVisual,
    BaseVisual,
    ImageVisual,
    PointsVisual,
    RerunObserver,
    ScalarsVisual,
    SiteVisual,
)
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable

from ...conftest import (
    BodyElement,
    _boids,
    _exponential_growth_laws,
    _gray_scott,
    _horizon,
    _ideal_gas,
    _lotka_volterra,
    _schelling,
    _sir,
)
from .conftest import _prepared, _problem_of, _views, default_blueprint

GAS_VISUALS = {'gas': ('points', {'position': 'x', 'color_by': "x'", 'states': ()})}
N_SPECIES = 4
N_CELLS = 21


class PopulationElement(Element):
    """Population whose state `x` holds its size."""

    def __init__(self, label: str, *, x: float = 1.0) -> None:
        super().__init__(label)
        self.x = x


class VoterElement(Element):
    """Voter with a binary opinion, drawn as an agent colored by its opinion."""

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (0.0, 1.0)})

    def __init__(self, label: str, *, opinion: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.opinion = opinion


class IndividualElement(Element):
    """Individual of a finite population with a trait, drawn as an agent colored by its trait."""

    _visual = ('agents', {'color_by': 'trait'})

    def __init__(self, label: str, *, trait: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.trait = trait


def _stay(agent: SimpleNamespace, system: SimpleNamespace) -> None:
    """Leave an agent as it is."""


def _staying(label: str) -> Interaction:
    """Return the rule of the agents of a group that leaves them as they are."""
    return Interaction(
        f'{label}_rule',
        roles={'target': label},
        laws=lambda s: [DynamicLaw(target=s.get_value(label), update=_stay)],
    )


def _growth(label: str = 'g', target: str = 'a') -> Interaction:
    """Return the exponential growth at the rate `r` of the size `x` of a population."""
    return Interaction(label, roles={'target': target}, constants={'r': 1.0}, laws=_exponential_growth_laws)


def _growing() -> System:
    """Return a population `a` that grows exponentially."""
    return System(components=[PopulationElement('a'), _growth()])


def _triplet_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the growth of every species from the pairs of other species, read through a tensor of order 3."""
    x = s.target.x
    return [DynamicLaw(target=x, rate=x * contraction(s.a, x, x) / 2)]


def _higher_order_community() -> System:
    """Return a community of species with a growth rate and a coupling tensor of order 3."""
    rng = np.random.default_rng(0)
    tensor = rng.normal(0.0, 0.1, (N_SPECIES,) * 3)
    tensor = (tensor + tensor.transpose(0, 2, 1)) / 2
    species = Element('species', states={'x': rng.random(N_SPECIES)}, constants={'n_members': N_SPECIES})
    target = {'target': 'species'}
    return System(
        components=[
            species,
            Interaction('growth', roles=target, constants={'r': 1.0}, laws=_exponential_growth_laws),
            Interaction('triplets', roles=target, constants={'a': tensor}, laws=_triplet_laws),
        ],
    )


def _doubled_prey(s: SimpleNamespace) -> object:
    """Return twice the prey."""
    return 2 * s.prey.x


def _wolves_and_sheep() -> System:
    """Return the agents `grass`, `sheep`, and `wolves` on a periodic lattice, each with a rule of its own."""
    space = LatticeSpace((5, 5), boundary='periodic')
    labels = ('grass', 'sheep', 'wolves')
    return System(
        components=[
            *[Element(label, constants={'n_members': 3}, space=space) for label in labels],
            *[_staying(label) for label in labels],
        ],
    )


def _voters(graph: nx.Graph) -> System:
    """Return one voter per node of a network, half of them of opinion 1."""
    size = graph.number_of_nodes()
    voters = VoterElement('voters', opinion=(np.arange(size) % 2).astype(float), n_members=size)
    return System(components=[voters, _staying('voters')], space=NetworkSpace(graph))


def _flip_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the update that flips every cell."""
    return [DynamicLaw(target=s.get_value('cells.alive'), update=1 - s.get_value('cells.alive'))]


def _push_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the acceleration of a body by the constant force `F`."""
    return [DynamicLaw(target=s.get_value('ball.x').diff(s.get_value('time'), 2), rate=s.get_value('F'))]


def _elementary_automaton() -> System:
    """Return a ring of cells, one alive in the middle, whose rule flips every cell every step."""
    alive = np.zeros(N_CELLS)
    alive[N_CELLS // 2] = 1.0
    cells = Element('cells', states={'alive': alive}, space=LatticeSpace(N_CELLS))
    rule = Interaction('rule', laws=_flip_laws)
    return System(components=[cells, rule])


def _moran_population() -> System:
    """Return a population without a space of ten individuals, one of them a mutant, with a rule of its own."""
    traits = np.zeros(10)
    traits[0] = 1.0
    population = IndividualElement('population', trait=traits, n_members=10)
    return System(components=[population, _staying('population')])


class LoggedPaths:
    """Recording stand-in that keeps the entity paths and archetypes it receives."""

    def __init__(self):
        self.logs = []

    def log(self, path, archetype, static=False):
        """Keep a logged entity path and archetype, leaving out static styles."""
        if not static:
            self.logs.append((path, type(archetype).__name__))


def _run(system, observer, until=1.0, dt=0.1):
    """Return the trajectory of a system run with a Rerun observer."""
    return system.prepare().simulate(observers=[observer], horizon=np.arange(0.0, until + dt / 2, dt))


def _still(label):
    """Return a zero rate of the size `x` of a population, which keeps it a state."""
    return Interaction(
        f'{label}_still',
        roles={'target': label},
        laws=lambda s: [DynamicLaw(target=s.get_value(f'{label}.x'), rate=0)],
    )


def primary_view(system):
    """Return the primary view of a system or a compiled problem."""
    return _prepared(system).views_[0]


def _whole_run_series(blueprint):
    """Return whether every time series view of a blueprint shows the time range of the whole run."""
    series = [view for view in _views(blueprint) if isinstance(view, rrb.TimeSeriesView)]
    return bool(series) and all('TimeAxis' in view.properties for view in series)


def test_rerun_observer_saves_recording(tmp_path):
    """Test that a recording file is written."""
    path = tmp_path / 'run.rrd'
    system = _growing()
    _run(system, RerunObserver('test', save_path=path))
    assert path.exists()
    assert path.stat().st_size > 0


@pytest.mark.slow
def test_rerun_observers_release_the_threads_of_finished_recordings(tmp_path):
    """Test that many observers in one process, as in the docs build, do not accumulate recording threads.

    The recordings have a default blueprint, as in the gallery, which Rerun writes through a stream of its own.
    """
    psutil = pytest.importorskip('psutil')
    system = _growing()
    _run(system, RerunObserver('test', save_path=tmp_path / 'first.rrd', blueprint='default'))
    before = psutil.Process().num_threads()
    for index in range(20):
        _run(system, RerunObserver('test', save_path=tmp_path / f'run{index}.rrd', blueprint='default'))
    assert psutil.Process().num_threads() - before < 10


def test_rerun_observer_interval_thins_frames(tmp_path):
    """Test that only every n-th frame is logged."""
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd', interval=10)
    system = _growing()
    _run(system, observer, until=0.99, dt=0.01)
    assert observer.logged_frames_ == 10


def test_scalars_visual_logs_nested_paths():
    """Test that scalar states are logged under the element path."""
    recording = LoggedPaths()
    meadow = System('meadow', components=[PopulationElement('rabbits'), _still('rabbits')])
    system = System(components=[meadow])
    trajectory = system.prepare().simulate(horizon=0.0)
    element = trajectory.problem.elements[0]
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], trajectory.problem)
    ScalarsVisual(path=element.path, recording=recording).prepare(frame.problem).apply(frame)
    assert recording.logs == [('meadow/rabbits/x', 'Scalars')]


@pytest.mark.parametrize(('n_dim', 'archetype'), [(3, 'Points3D'), (2, 'Points2D'), (1, 'Scalars')])
def test_points_visual_logs_positions(n_dim, archetype):
    """Test that positions are logged as points of their dimension."""
    system = System(
        components=[
            BodyElement('ball', x=np.zeros(n_dim)),
            Interaction('push', constants={'F': 1.0}, laws=_push_laws),
        ],
        space=ContinuousSpace(n_dim=n_dim),
    )
    trajectory = system.prepare().simulate(horizon=0.0)
    recording = LoggedPaths()
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], trajectory.problem)
    (
        PointsVisual(position='x', path=trajectory.problem.elements[0].path, recording=recording)
        .prepare(trajectory.problem)
        .apply(frame)
    )
    assert recording.logs[0][1] == archetype
    assert ("ball/x\\'", 'Scalars') in recording.logs


def test_rerun_observer_logs_constants(monkeypatch, tmp_path):
    """Test that states are logged every frame and a constant constant once, besides static styles."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        if not kwargs.get('static'):
            logged.append(path)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    system = _growing()
    _run(system, RerunObserver('test', save_path=tmp_path / 'run.rrd'), until=0.2)
    assert logged.count('constants/g.r') == 1
    assert logged.count('a/x') == 3


def test_rerun_observer_logs_a_constant_again_when_it_changes(monkeypatch, tmp_path):
    """Test that a constant is logged again at the frame where its value changes, and not at the frames between."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        if not kwargs.get('static'):
            logged.append(path)
        return original(self, path, *args, **kwargs)

    system = _growing()
    trajectory = _run(system, RerunObserver('test', save_path=tmp_path / 'first.rrd'), until=0.1)
    problem, states, constants = trajectory.problem, trajectory.states[-1], np.asarray(trajectory.constants[-1])
    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd').prepare(problem)
    for step, values in enumerate([constants, constants, 2.0 * constants, 2.0 * constants]):
        observer.apply(Frame(step, 0.1 * step, states, values, problem))
    observer.apply(final=True)
    assert logged.count('constants/g.r') == 2


def test_rerun_observer_leaves_out_a_coupling_tensor(monkeypatch, tmp_path):
    """Test that a constant of order 3 is not logged, while the constants up to a matrix are."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        if not kwargs.get('static'):
            logged.append(path)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    _run(
        _higher_order_community(),
        RerunObserver('test', save_path=tmp_path / 'run.rrd'),
        until=0.2,
    )
    assert 'constants/triplets.a' not in logged
    assert 'constants/growth.r' in logged


def test_rerun_observer_spawns_viewer_next_to_interpreter(monkeypatch, tmp_path):
    """Test that spawning uses the viewer installed with the running interpreter."""
    monkeypatch.setenv('DISPLAY', ':0')
    viewer = tmp_path / 'rerun'
    viewer.touch()
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'python'))
    calls = []
    monkeypatch.setattr(rr, 'spawn', lambda **kwargs: calls.append(kwargs))
    observer = RerunObserver('test', spawn=True)
    _run(System(components=[PopulationElement('a')]), observer, until=0.0)
    assert calls[0]['executable_path'] == str(viewer)
    assert calls[0]['recording'] is observer.recording_


def test_rerun_observer_spawns_viewer_from_path(monkeypatch, tmp_path):
    """Test that spawning falls back to the viewer on `PATH`."""
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(sys, 'executable', str(tmp_path / 'python'))
    calls = []
    monkeypatch.setattr(rr, 'spawn', lambda **kwargs: calls.append(kwargs))
    _run(System(components=[PopulationElement('a')]), RerunObserver('test', spawn=True), until=0.0)
    assert calls[0]['executable_path'] is None


def test_rerun_observer_warns_when_a_viewer_cannot_be_reached(monkeypatch):
    """Test that a run streaming to a viewer waits for a limited time, then warns and keeps its results."""
    timeouts = []

    def flush(_, *, timeout_sec):
        timeouts.append(timeout_sec)
        error_msg = 'unable to connect'
        raise RuntimeError(error_msg)

    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setattr(rr, 'spawn', lambda **_: None)
    monkeypatch.setattr(rr.RecordingStream, 'flush', flush)
    with pytest.warns(UserWarning, match='unable to connect'):
        trajectory = _run(
            System(components=[PopulationElement('a')]),
            RerunObserver('test', spawn=True),
            until=0.0,
        )
    assert timeouts == [pytest.approx(30.0)]
    assert trajectory.get_values('a.x').size > 0


def test_rerun_observer_spawns_no_viewer_without_a_display(monkeypatch):
    """Test that a Linux machine without a display warns and runs without a viewer."""
    monkeypatch.setattr(sys, 'platform', 'linux')
    for name in ('DISPLAY', 'WAYLAND_DISPLAY', 'WAYLAND_SOCKET'):
        monkeypatch.delenv(name, raising=False)
    calls = []
    monkeypatch.setattr(rr, 'spawn', lambda **kwargs: calls.append(kwargs))
    with pytest.warns(UserWarning, match='needs a display'):
        trajectory = _run(
            System(components=[PopulationElement('a')]),
            RerunObserver('test', spawn=True),
            until=0.0,
        )
    assert calls == []
    assert trajectory.get_values('a.x').size > 0


def test_rerun_observer_waits_for_a_file_without_limit(monkeypatch, tmp_path):
    """Test that a run saving to a file only waits for the whole recording."""
    calls = []
    monkeypatch.setattr(rr.RecordingStream, 'flush', lambda _, **kwargs: calls.append(kwargs))
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd')
    _run(System(components=[PopulationElement('a')]), observer, until=0.0)
    assert calls == [{}]


def _gas():
    """Return a compiled gas of two particles."""
    gas = BodyElement('gas', x=np.zeros((2, 2)), n_members=2)
    return System(components=[gas], space=ContinuousSpace(n_dim=2)).prepare().simulate(horizon=0).problem


def test_rerun_observer_builds_the_visuals_the_elements_name():
    """Test that the observer builds the visual an element names with its options, its path, and its recording."""
    visuals = {'gas': ('points', {'position': 'x', 'radius': 0.2})}
    observer = RerunObserver(visuals=visuals).prepare(_gas())
    visual = observer.visuals_[0]
    assert isinstance(visual, PointsVisual)
    assert (visual.radius, visual.path, visual.recording_) == (0.2, 'gas', observer.recording_)
    with pytest.raises(KeyError, match='unknown'):
        RerunObserver(visuals={'gas': ('unknown', {})}).prepare(_gas())


def test_rerun_observer_draws_an_element_as_its_visuals_say():
    """Test that a drawing given to the observer by path replaces the drawing of the element."""
    visuals = {'gas': ('points', {'position': 'x', 'radius': 0.5})}
    observer = RerunObserver(visuals=visuals).prepare(_gas())
    visual = observer.visuals_[0]
    assert isinstance(visual, PointsVisual)
    assert visual.radius == pytest.approx(0.5)


def test_rerun_observer_rejects_visuals_of_an_unknown_path():
    """Test that a drawing given for a path that is not an element raises an error listing the elements."""
    observer = RerunObserver(visuals={'liquid': ('points', {'position': 'x'})})
    with pytest.raises(ValidationError, match=r"visuals names 'liquid'.*The elements are 'gas'"):
        observer.prepare(_gas())


def test_visual_base_log_is_abstract():
    """Test that the base visual must be subclassed."""
    trajectory = _lotka_volterra().prepare().simulate(horizon=0.0)
    problem = trajectory.problem
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], problem)
    recording = rr.RecordingStream('test_visual_base_log_is_abstract')
    with pytest.raises(NotImplementedError):
        BaseVisual(path=problem.elements[0].path, recording=recording).prepare(problem).apply(frame)


@pytest.mark.slow
def test_group_is_logged_as_one_batch(monkeypatch, tmp_path):
    """Test that a group of 10000 members is logged as one Points2D per frame."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, archetype, *args, **kwargs):
        logged.append((path, type(archetype).__name__, getattr(archetype, 'positions', None)))
        return original(self, path, archetype, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('test', save_path=tmp_path / 'gas.rrd', visuals=GAS_VISUALS)
    _ideal_gas(n_molecules=10_000, random_state=0).prepare().simulate(
        observers=[observer],
        horizon=_horizon(0.02, 0.01),
    )
    batches = [entry for entry in logged if entry[0] == 'gas']
    assert len(batches) == 3
    assert all(name == 'Points2D' and len(positions) == 10_000 for _, name, positions in batches)
    assert not [entry for entry in logged if entry[0].startswith('gas/')]


def test_points_colored_by_speed_follow_the_color_scale():
    """Test that faster members get colors further along the color scale."""
    gas = BodyElement('gas', x=np.zeros((3, 2)), states={"x'": [[0.1, 0.0], [1.0, 0.0], [2.0, 0.0]]}, n_members=3)
    inertia = Interaction(
        'inertia',
        laws=lambda s: [DynamicLaw(target=s.get_value('gas.x').diff(s.get_value('time'), 2), rate=0)],
    )
    system = System(components=[gas, inertia], space=ContinuousSpace(n_dim=2))
    trajectory = system.prepare().simulate(horizon=0.0)
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], trajectory.problem)
    recording = LoggedPaths()
    visual = PointsVisual(
        position='x',
        color_by="x'",
        color_range=(0.0, 2.0),
        states=(),
        path='gas',
        recording=recording,
    )
    visual.prepare(trajectory.problem)
    colors = []
    recording.log = lambda path, archetype: colors.append(archetype.colors.as_arrow_array().to_pylist())
    visual.apply(frame)
    rgb = [[(value >> shift) & 255 for shift in (24, 16, 8)] for value in colors[0]]
    assert rgb[0][2] > rgb[0][1]
    assert rgb[2][1] > rgb[0][1]
    assert rgb[2][0] > rgb[1][0]


def _agent_logs(monkeypatch, tmp_path, system, until=2):
    """Return the entity paths and archetypes logged while an agent system runs."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, archetype, *args, **kwargs):
        logged.append((path, archetype))
        return original(self, path, archetype, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('agents', save_path=tmp_path / 'agents.rrd')
    system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=until)
    return logged


def test_schelling_grid_logs_one_batch_per_frame(monkeypatch, tmp_path):
    """Test that Schelling residents are logged as one Points2D batch per frame at their cells."""
    logged = _agent_logs(monkeypatch, tmp_path, _schelling(shape=(20, 20), random_state=0))
    batches = [archetype for path, archetype in logged if path == 'residents']
    assert len(batches) == 3
    assert all(type(archetype).__name__ == 'Points2D' for archetype in batches)
    assert len(batches[0].positions.as_arrow_array()) == 320


def test_voter_network_logs_graph_with_opinion_colors(monkeypatch, tmp_path):
    """Test that a voter network is logged as graph edges once and colored graph nodes every frame."""
    logged = _agent_logs(monkeypatch, tmp_path, _voters(nx.cycle_graph(10)))
    kinds = [type(archetype).__name__ for path, archetype in logged if path == 'voters']
    assert kinds.count('GraphEdges') == 1
    assert kinds.count('GraphNodes') == 3
    nodes = next(archetype for path, archetype in logged if type(archetype).__name__ == 'GraphNodes')
    assert nodes.colors is not None


def test_removed_agents_disappear_from_logs(monkeypatch, tmp_path):
    """Test that an agent removed between frames is absent from the next batch."""

    def die(agent, system):
        """Remove agent 1."""
        if agent.id == 1:
            agent.remove()

    logged = _agent_logs(
        monkeypatch,
        tmp_path,
        System(
            components=[
                Element('mortals', states={'n_members': 3}),
                Interaction(
                    'death',
                    laws=lambda s: [DynamicLaw(target=s.get_value('mortals'), update=die)],
                ),
            ],
            space=LatticeSpace((5, 5), boundary='fixed'),
        ),
        1,
    )
    batches = [archetype for path, archetype in logged if path == 'mortals']
    labels = [archetype.labels.as_arrow_array().to_pylist() for archetype in batches]
    assert '1' in labels[0]
    assert '1' not in labels[1]


def _turning(label, z=1.0 + 0.0j, space=None):
    """Return a complex amplitude `z`, one or one per site of a space, that turns at unit frequency, `dz/dt = i z`."""
    turning = Interaction(
        'turning',
        roles={'target': label},
        laws=lambda s: [DynamicLaw(target=s.get_value(f'{label}.z'), rate=I * s.get_value(f'{label}.z'))],
    )
    return System(components=[Element(label, states={'z': z}, space=space), turning])


def _logged(monkeypatch, tmp_path, system):
    """Return the entity paths and archetypes logged to a saved recording while a system runs for one time unit."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, archetype, *args, **kwargs):
        logged.append((path, type(archetype).__name__))
        return original(self, path, archetype, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd')
    system.prepare().simulate(observers=[observer], horizon=_horizon(1, 0.5))
    return logged


def test_complex_field_logs_modulus_and_phase_images(monkeypatch, tmp_path):
    """Test that a complex field at `medium` logs a modulus and a phase image for every logged frame."""
    values = {'z': np.exp(1j * np.linspace(-np.pi, np.pi, 64)).reshape(8, 8)}
    logged = _logged(monkeypatch, tmp_path, _turning('medium', values['z'], LatticeSpace((8, 8))))
    assert logged.count(('medium/z/modulus', 'Image')) == 3
    assert logged.count(('medium/z/phase', 'Image')) == 3
    assert ('medium/z', 'Image') not in logged


def test_complex_scalar_logs_real_and_imaginary_series(monkeypatch, tmp_path):
    """Test that a complex state of a single element logs its real and imaginary parts as series."""
    logged = _logged(monkeypatch, tmp_path, _turning('osc'))
    assert logged.count(('osc/z/real', 'Scalars')) == 3
    assert logged.count(('osc/z/imag', 'Scalars')) == 3


def test_complex_field_has_modulus_and_phase_views():
    """Test that an image visual shows the modulus and the phase of a complex field in two views."""
    problem = _problem_of(_turning('medium', np.ones((4, 4), dtype=complex), LatticeSpace((4, 4))))
    views = ImageVisual(path=problem.elements[0].path).prepare(problem).views_
    assert [str(view.origin) for view in views] == ['medium/z/modulus', 'medium/z/phase']


def _logged_paths(monkeypatch, tmp_path, system, horizon):
    """Return the entity paths logged while a system runs with a Rerun observer, leaving out static styles."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        if not kwargs.get('static'):
            logged.append(path)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('paths', save_path=tmp_path / 'paths.rrd')
    system.prepare().simulate(horizon, observers=[observer])
    return logged, observer


def test_rerun_observer_logs_observables_of_elements_under_their_element(monkeypatch, tmp_path):
    """Test that an observable of an element of a stock and flow system is logged under its element, not blank."""
    system = _lotka_volterra(observables=(Observable('prey.doubled', _doubled_prey),))
    logged, _ = _logged_paths(monkeypatch, tmp_path, system, np.arange(11.0))
    assert 'prey/doubled' in logged
    assert 'prey.doubled' not in logged


def test_rerun_observer_logs_extra_entities_in_their_own_sanitised_namespace(monkeypatch, tmp_path):
    """Test that entities a user logs go under `extra/`, with spaces replaced so Rerun needs no escapes."""
    logged, observer = _logged_paths(monkeypatch, tmp_path, _lotka_volterra(), np.arange(3) * 0.5)
    observer._log_extra('chain angle/left side', rr.Scalars(1.0))
    assert logged[-1] == 'extra/chain_angle/left_side'


class _AllLogs:
    """Recording stand-in that keeps every entity path and archetype it receives."""

    def __init__(self):
        self.logs = []

    def log(self, path, archetype, static=False):
        """Keep a logged entity path and archetype."""
        self.logs.append((path, archetype))


@pytest.mark.parametrize('on_system', [False, True])
def test_changing_network_logs_present_nodes_and_changed_edges(on_system):
    """Test that a growing network logs its nodes and changed edges in a graph view, with its space on either owner."""
    space = NetworkSpace(nx.complete_graph(2))
    owned = {} if on_system else {'space': space}
    ageing = Interaction(
        'ageing',
        laws=lambda s: [DynamicLaw(target=s.get_value('nodes.age'), update=s.get_value('nodes.age') + 1)],
    )
    growth = Interaction(
        'growth',
        laws=lambda s: [UpdateTerm(None, 1, request='add-node', request_params={'edges': 1})],
    )
    system = System(
        components=[
            Element('nodes', states={'age': 0.0}, **owned),
            Element('links', space=CellSpace(space=None if on_system else space, kind='edges')),
            ageing,
            growth,
        ],
        space=space if on_system else None,
        random_state=0,
    )
    simulation = system.prepare().simulate(horizon=np.arange(4.0))
    trajectory, problem = simulation, simulation.problem
    element = next(item for item in problem.elements if item.path == 'nodes')
    recording = _AllLogs()
    visual = SiteVisual(path=element.path, recording=recording).prepare(problem)
    for index in range(len(trajectory.times)):
        frame = Frame(
            index,
            trajectory.times[index],
            trajectory.states[index],
            trajectory.constants[index],
            problem,
        )
        visual.apply(frame)
    nodes = [archetype for _, archetype in recording.logs if type(archetype).__name__ == 'GraphNodes']
    edges = [archetype for _, archetype in recording.logs if type(archetype).__name__ == 'GraphEdges']
    assert [len(item.node_ids.as_arrow_array()) for item in nodes] == [2, 3, 4, 5]
    assert len(edges) == 4
    assert [type(view).__name__ for view in visual.views_] == ['GraphView']


def test_default_blueprint_shows_one_dimensional_points_over_whole_run():
    """Test that the time series view of the positions of a one-dimensional gas shows the whole run."""
    blueprint = default_blueprint(_ideal_gas(n_molecules=10, n_dim=1), visuals=GAS_VISUALS)
    assert 'gas/x' in [str(view.origin) for view in _views(blueprint)]
    assert _whole_run_series(blueprint)


def test_default_blueprint_shows_other_states_of_points_over_whole_run():
    """Test that the time series view of the other states of two-dimensional points shows the whole run."""

    class WalkerElement(Element):
        """Walker element."""

        _visual = ('points', {'position': 'x'})

        def __init__(self, label: str, *, x: object = 0.0, energy: object = 0.0, n_members: int | None = None) -> None:
            super().__init__(label)
            self.n_members = n_members
            self.x = x
            self.energy = energy

    rest = Interaction(
        'rest',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('walkers.x'), rate=0 * s.get_value('walkers.x')),
            DynamicLaw(target=s.get_value('walkers.energy'), rate=0),
        ],
    )
    blueprint = default_blueprint(
        System(
            components=[WalkerElement('walkers', x=np.zeros((3, 2)), n_members=3), rest],
            space=ContinuousSpace(n_dim=2),
        ),
    )
    assert [type(view).__name__ for view in _views(blueprint)] == ['Spatial2DView', 'TimeSeriesView']
    assert _whole_run_series(blueprint)


def test_default_blueprint_of_ode_system():
    """Test that the populations share one time series view, without constants, collapsed, and following."""
    blueprint = default_blueprint(_lotka_volterra())
    views = _views(blueprint)
    assert len(views) == 1
    assert isinstance(views[0], rrb.TimeSeriesView)
    assert views[0].contents == ['/prey/**', '/predators/**']
    assert blueprint.collapse_panels
    assert blueprint.time_panel.play_state == 'following'
    assert blueprint.top_panel.state == 'hidden'


def test_default_blueprint_of_field_system():
    """Test that each field state gets a 2D view side by side."""
    blueprint = default_blueprint(_gray_scott(shape=(16, 16)))
    assert isinstance(blueprint.root_container, rrb.Horizontal)
    assert [str(view.origin) for view in _views(blueprint)] == ['cells/u', 'cells/v']


def test_default_blueprint_puts_spatial_views_above_series():
    """Test that agents share one spatial view above the time series of their counts."""
    blueprint = default_blueprint(_wolves_and_sheep())
    assert isinstance(blueprint.root_container, rrb.Vertical)
    spatial, series = _views(blueprint)
    assert spatial.contents == ['/grass/**', '/sheep/**', '/wolves/**']
    assert isinstance(series, rrb.TimeSeriesView)


def test_default_blueprint_splits_series_by_six():
    """Test that a type with more than six series is split over several views named after the class."""
    system = System(
        components=[
            *[PopulationElement(f'p{index}') for index in range(8)],
            *[_growth(f'g{index}', f'p{index}') for index in range(8)],
        ],
    )
    names = [str(view.name) for view in _views(default_blueprint(system))]
    assert names == ['PopulationElement 1', 'PopulationElement 2']


def test_default_blueprint_with_constants():
    """Test that constants get a time series view on request."""
    views = _views(default_blueprint(_lotka_volterra(), constants=True))
    assert [str(view.origin) for view in views][-1] == '/'
    assert views[-1].contents == ['/constants/**']


@pytest.mark.parametrize(
    ('builder', 'kind', 'origin'),
    [(_gray_scott, 'Spatial2DView', 'cells/u'), (_sir, 'TimeSeriesView', '/')],
)
def test_primary_view_is_first_view(builder, kind, origin):
    """Test that the primary view is the first view of the default blueprint."""
    system = builder()
    view = primary_view(system)
    assert (type(view).__name__, str(view.origin)) == (kind, origin)
    assert str(_views(default_blueprint(system))[0].origin) == origin


def test_views_are_empty_without_declared_views():
    """Test that a system with no declared views has no views and an empty default blueprint."""
    observer = _prepared(System(), blueprint='default')
    assert observer.views_ == []
    assert _views(observer.blueprint_) == []


@pytest.mark.parametrize('settings', [{'primary': 'cells/u'}, {'constants': True}, {'blueprint': 'grid'}])
def test_rerun_observer_check_rejects_settings_without_the_default_blueprint(settings):
    """Test that the settings of the default blueprint are rejected without it, as is an unknown blueprint name."""
    with pytest.raises(ValidationError, match='default'):
        RerunObserver(**settings).prepare()


def test_rerun_observer_saves_blueprint_next_to_recording(tmp_path):
    """Test that a saved recording gets its blueprint with the same stem."""
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd', blueprint='default')
    _lotka_volterra().prepare().simulate(observers=[observer], horizon=_horizon(1, 0.1))
    assert (tmp_path / 'run.rrd').exists()
    assert (tmp_path / 'run.rbl').exists()
    assert isinstance(observer.blueprint_, rrb.Blueprint)


def test_rerun_observer_without_blueprint_writes_recording_only(tmp_path):
    """Test that no blueprint is sent or saved when none is given."""
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd')
    _lotka_volterra().prepare().simulate(observers=[observer], horizon=_horizon(1, 0.1))
    assert observer.blueprint_ is None
    assert not (tmp_path / 'run.rbl').exists()


def test_rerun_observer_accepts_given_blueprint(tmp_path):
    """Test that a given blueprint is sent unchanged."""
    blueprint = rrb.Blueprint(rrb.TimeSeriesView(origin='/prey'))
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd', blueprint=blueprint)
    _lotka_volterra().prepare().simulate(observers=[observer], horizon=_horizon(1, 0.1))
    assert observer.blueprint_ is blueprint


def test_rerun_observer_rejects_unknown_blueprint(tmp_path):
    """Test that an unknown blueprint name is rejected."""
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd', blueprint='grid')
    with pytest.raises(ValidationError, match='default'):
        _lotka_volterra().prepare().simulate(observers=[observer], horizon=_horizon(1, 0.1))


def test_default_blueprint_puts_named_primary_view_first():
    """Test that a view named as primary comes first, with its row above the others."""
    views = _views(default_blueprint(_boids(), primary='reporters'))
    assert [str(view.name) for view in views] == ['reporters', 'flock']


def test_default_blueprint_rejects_unknown_primary_view():
    """Test that a primary view that matches no view is rejected with the names of the views."""
    with pytest.raises(ValidationError, match='The views are: u, v'):
        default_blueprint(_gray_scott(shape=(16, 16)), primary='cells/w')


def test_primary_view_of_one_dimensional_lattice_is_space_time():
    """Test that a one-dimensional lattice puts its space-time image first."""
    view = primary_view(_elementary_automaton())
    assert type(view).__name__ == 'Spatial2DView'
    assert str(view.origin) == 'cells/space_time/alive'
    assert str(view.name) == 'alive history'


def test_primary_view_of_agents_without_space_is_a_trait_series():
    """Test that agents without a space show the statistics of their colored trait first, not the reporters."""
    problem = _problem_of(_moran_population())
    assert problem.agent_space is None
    assert AgentsVisual(path=problem.agents[0].path).prepare(problem).views_ == []
    view = primary_view(problem)
    assert (type(view).__name__, str(view.name)) == ('TimeSeriesView', 'population trait')


def test_rerun_observer_reads_a_radius_from_the_constants_of_an_element():
    """Test that a radius written as an expression of a constant takes its value at the start of the run."""

    class CellElement(Element):
        """Cell drawn with half its diameter as radius."""

        _visual = ('points', {'position': 'x', 'radius': 'R_0 / 2'})

        def __init__(self, label: str, x: object = 0.0, R_0: float = 1.0, n_members: int | None = None) -> None:
            super().__init__(label)
            self.n_members = n_members
            self.x = x
            self.R_0 = R_0

    cells = CellElement('cells', x=np.zeros((2, 2)), R_0=3.0, n_members=2)
    problem = System(components=[cells], space=ContinuousSpace(n_dim=2)).prepare().simulate(horizon=0).problem
    visual = RerunObserver().prepare(problem).visuals_[0]
    assert visual.radius == pytest.approx(1.5)


def test_rerun_observer_reads_a_radius_from_the_constants_of_an_interaction():
    """Test that a radius written as an expression of a constant of an interaction of the element follows it."""

    class CellElement(Element):
        """Cell drawn with half the diameter the interaction `growth` holds as radius."""

        _visual = ('points', {'position': 'x', 'radius': 'R_0 / 2'})

        def __init__(self, label: str, x: object = 0.0, n_members: int | None = None) -> None:
            super().__init__(label)
            self.n_members = n_members
            self.x = x

    growth = Interaction('growth', roles={'target': 'cells'}, constants={'R_0': 3.0}, laws=lambda s: [])
    cells = CellElement('cells', x=np.zeros((2, 2)), n_members=2)
    system = System(components=[cells, growth], space=ContinuousSpace(n_dim=2))
    for diameter in (3.0, 5.0):
        problem = system.set_params(growth__R_0=diameter).prepare().simulate(horizon=0).problem
        assert RerunObserver().prepare(problem).visuals_[0].radius == pytest.approx(diameter / 2)


def test_rerun_observer_evaluates_an_expression_only_for_a_numeric_option():
    """Test that an expression of a constant is evaluated for a listed numeric option and kept for the others."""

    class LabelledPointsVisual(PointsVisual):
        """Points visual with a text option that is not numeric."""

        def __init__(self, position: str, *, title: str = '', **options: object) -> None:
            super().__init__(position, **options)
            self.title = title

    class CellElement(Element):
        """Cell drawn with an expression for both its radius and its title."""

        _visual = (LabelledPointsVisual, {'position': 'x', 'radius': 'R_0 / 2', 'title': 'R_0 / 2'})

        def __init__(self, label: str, x: object = 0.0, R_0: float = 1.0, n_members: int | None = None) -> None:
            super().__init__(label)
            self.n_members = n_members
            self.x = x
            self.R_0 = R_0

    cells = CellElement('cells', x=np.zeros((2, 2)), R_0=3.0, n_members=2)
    problem = System(components=[cells], space=ContinuousSpace(n_dim=2)).prepare().simulate(horizon=0).problem
    visual = RerunObserver().prepare(problem).visuals_[0]
    assert (visual.radius, visual.title) == (pytest.approx(1.5), 'R_0 / 2')
