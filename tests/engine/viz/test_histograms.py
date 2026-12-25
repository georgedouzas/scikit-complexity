"""Test the histogram visual of the variables of agents and of the states of groups without a space."""

from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import ZZ, oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.problems import AgentSnapshotResult
from skcomplex.engine.viz import AgentsVisual, HistogramVisual, RerunObserver
from skcomplex.systems import System

from .conftest import _problem_of

N_INDIVIDUALS = 50
N_DISCUSSANTS = 200
N_CARS = 100
LATTICE_SHAPE = (20, 20)


class IndividualElement(Element):
    """Individual of a finite population, with an integer trait and its fitness."""

    _visual = ('agents', {'color_by': 'trait'})

    def __init__(
        self,
        label: str,
        *,
        trait: Annotated[float | npt.ArrayLike, ZZ] = 0.0,
        fitness: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.trait = trait
        self.fitness = fitness


class OrganismElement(IndividualElement):
    """Organism drawn by its distinct genomes."""

    _visual = ('histograms', {'color_by': 'trait', 'shown': ('distinct',)})


class DiscussantElement(Element):
    """Agent with an opinion in the unit interval, drawn by the histogram of opinions first."""

    _visual = ('histograms', {'color_by': 'opinion', 'color_range': (0.0, 1.0), 'histogram_first': True})

    def __init__(self, label: str, *, opinion: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class ContenderElement(Element):
    """Agent on a lattice with a strength, drawn as an agent colored by its strength."""

    _visual = ('agents', {'color_by': 'strength'})

    def __init__(
        self,
        label: str,
        *,
        strength: object = 0.0,
        x: object = 0.0,
        y: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.strength = strength
        self.x = x
        self.y = y


class MotoristElement(Element):
    """Car on a road at the position `x` with the speed `v`, drawn as an agent at its position."""

    _visual = ('agents', {'position': 'x', 'color_by': 'v'})

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        v: object = 0.0,
        rank: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.v = v
        self.rank = rank


def _stay(agent: SimpleNamespace, system: SimpleNamespace) -> None:
    """Leave an agent as it is."""


def _staying(label: str) -> Interaction:
    """Return the rule of the agents of a group that leaves them as they are."""
    return Interaction(
        f'{label}_rule',
        roles={'target': label},
        laws=lambda s: [DynamicLaw(target=s.target, update=_stay)],
    )


def _moran_population(random_state: int | None = None) -> System:
    """Return a population without a space of `N_INDIVIDUALS` individuals, one of them a fitter mutant."""
    traits = np.zeros(N_INDIVIDUALS)
    traits[0] = 1.0
    population = IndividualElement('population', trait=traits, fitness=1.1**traits, n_members=N_INDIVIDUALS)
    return System(elements=[population], interactions=[_staying('population')], random_state=random_state)


def _organisms(n_organisms: int) -> System:
    """Return organisms without a space, all with one genome."""
    organisms = OrganismElement('organisms', trait=5.0, n_members=n_organisms)
    return System(elements=[organisms], interactions=[_staying('organisms')])


def _discussants() -> System:
    """Return `N_DISCUSSANTS` agents without a space with random opinions."""
    opinions = np.random.default_rng(0).random(N_DISCUSSANTS)
    people = DiscussantElement('people', opinion=opinions, n_members=N_DISCUSSANTS)
    return System(elements=[people], interactions=[_staying('people')])


def _contenders() -> System:
    """Return contenders on half the cells of a periodic lattice."""
    width, height = LATTICE_SHAPE
    size = width * height // 2
    cells = np.random.default_rng(0).permutation(width * height)[:size]
    contenders = ContenderElement(
        'contenders',
        x=cells % width,
        y=cells // width,
        n_members=size,
        space=LatticeSpace(LATTICE_SHAPE, boundary='periodic', capacity=1),
    )
    return System(elements=[contenders], interactions=[_staying('contenders')])


def _cars() -> System:
    """Return `N_CARS` cars without a space at random gaps along a road, all at rest."""
    positions = np.cumsum(np.random.default_rng(0).uniform(3.0, 17.0, N_CARS))
    cars = MotoristElement(
        'cars',
        x=positions,
        v=np.zeros(N_CARS),
        rank=np.arange(N_CARS, dtype=float),
        n_members=N_CARS,
    )
    return System(elements=[cars], interactions=[_staying('cars')])


class Logs:
    """Recording stand-in that keeps the entity paths and archetypes it receives."""

    def __init__(self):
        self.logs = []

    def log(self, path, archetype, static=False):
        """Keep a logged entity path and archetype, leaving out static styles."""
        if not static:
            self.logs.append((path, archetype))

    def of(self, path):
        """Return the archetypes logged under a path."""
        return [archetype for logged, archetype in self.logs if logged == path]


def _views(blueprint):
    """Return the views of a blueprint in layout order."""
    found = []
    stack = [blueprint.root_container]
    while stack:
        part = stack.pop(0)
        if isinstance(part, rrb.View):
            found.append(part)
        else:
            stack = list(part.contents) + stack
    return found


def _agents_visual(problem):
    """Return the visual a Rerun observer gives the first agent group of a problem."""
    return RerunObserver().prepare(problem).visuals_[len(problem.elements)]


def default_blueprint(problem):
    """Return the default blueprint of a compiled problem."""
    return RerunObserver(blueprint='default').prepare(problem).blueprint_


def test_traits_visual_is_the_default_of_agents_without_space():
    """Test that agents without a space take the traits visual, and agents in a space keep the agents visual."""
    problem = _problem_of(_moran_population())
    assert isinstance(_agents_visual(problem), HistogramVisual)
    problem = _problem_of(_contenders())
    assert not isinstance(_agents_visual(problem), HistogramVisual)


def test_traits_visual_logs_histogram_and_statistics(log_agents):
    """Test that a numeric trait logs a histogram, its mean, and its standard deviation."""
    visual, logs = HistogramVisual(color_by='fitness'), Logs()
    snapshot = AgentSnapshotResult(np.arange(4), {'fitness': np.array([1.0, 1.0, 2.0, 4.0])})
    log_agents(visual, logs, 'population', [snapshot])
    histogram = logs.of('population/fitness/histogram')[0]
    assert type(histogram).__name__ == 'BarChart'
    assert sum(histogram.values.as_arrow_array()[0].as_py()['buffer']) == 4
    assert logs.of('population/fitness/mean')[0].scalars.as_arrow_array().to_pylist() == [2.0]


def test_traits_visual_counts_collections(log_agents):
    """Test that a trait holding collections, such as the vocabularies of the naming game, logs their sizes."""
    visual, logs = HistogramVisual(), Logs()
    words = np.empty(3, dtype=object)
    words[:] = [['a'], ['a', 'b'], ['a', 'b', 'c']]
    log_agents(visual, logs, 'namers', [AgentSnapshotResult(np.arange(3), {'words': words})])
    assert logs.of('namers/words/mean')[0].scalars.as_arrow_array().to_pylist() == [2.0]


def test_default_blueprint_of_moran_process_shows_trait_statistics_and_histogram(monkeypatch, tmp_path):
    """Test that the Moran process shows its trait over time and its histogram, and logs the mean of every trait."""
    problem = _problem_of(_moran_population())
    views = [type(view).__name__ for view in _views(default_blueprint(problem))]
    assert views[:2] == ['TimeSeriesView', 'BarChartView']
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        logged.append(path)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('moran', save_path=tmp_path / 'moran.rrd')
    _moran_population(random_state=0).prepare().simulate(observers=[observer], horizon=10)
    assert 'population/trait/mean' in logged
    assert 'population/fitness/mean' in logged


def test_traits_visual_counts_distinct_integer_values(log_agents):
    """Test that an integer trait such as a genome label logs its number of distinct values."""
    visual, logs = HistogramVisual(), Logs()
    snapshot = AgentSnapshotResult(np.arange(5), {'trait': np.array([3.0, 3.0, 17.0, 200.0, 17.0])})
    log_agents(visual, logs, 'organisms', [snapshot])
    assert logs.of('organisms/trait/distinct')[0].scalars.as_arrow_array().to_pylist() == [3.0]


def test_traits_visual_logs_each_agent_of_small_groups(log_agents):
    """Test that a group of at most ten agents logs every agent's trait as its own series, and larger ones do not."""
    visual, logs = HistogramVisual(), Logs()
    log_agents(visual, logs, 'trials', [AgentSnapshotResult(np.arange(3), {'successes': np.array([1.0, 2.0, 0.0])})])
    assert logs.of('trials/successes/agents')[0].scalars.as_arrow_array().to_pylist() == [1.0, 2.0, 0.0]
    log_agents(visual, logs, 'crowd', [AgentSnapshotResult(np.arange(11), {'successes': np.ones(11)})])
    assert not logs.of('crowd/successes/agents')


def test_traits_visual_shows_chosen_statistics_first():
    """Test that the first view shows the chosen statistics of the colored trait."""
    problem = _problem_of(_organisms(20))
    view = (
        HistogramVisual(color_by='trait', shown=('distinct',), path=problem.agents[0].path).prepare(problem).views_[0]
    )
    assert view.contents == ['+ /organisms/trait/distinct']


def test_traits_visual_can_show_the_histogram_first():
    """Test that a traits visual can put the histogram of its trait before its time series."""
    problem = _problem_of(_discussants())
    views = (
        HistogramVisual(color_by='opinion', histogram_first=True, path=problem.agents[0].path).prepare(problem).views_
    )
    assert [type(view).__name__ for view in views] == ['BarChartView', 'TimeSeriesView', 'TimeSeriesView']


def test_traits_visual_totals_rows_of_numbers(log_agents):
    """Test that a trait holding a row of numbers per agent, such as an inventory of known words, logs its total."""
    visual, logs = HistogramVisual(), Logs()
    words = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    log_agents(visual, logs, 'namers', [AgentSnapshotResult(np.arange(3), {'words': words})])
    assert logs.of('namers/words/mean')[0].scalars.as_arrow_array().to_pylist() == [2.0]


def test_agents_visual_logs_one_dimensional_positions_as_series(log_agents):
    """Test that agents whose position state has one coordinate log one position series per agent."""
    visual, logs = AgentsVisual(position='x', color_by='v'), Logs()
    snapshot = AgentSnapshotResult(np.arange(3), {'x': np.array([1.0, 4.0, 9.0]), 'v': np.array([0.0, 1.0, 2.0])})
    log_agents(visual, logs, 'cars', [snapshot])
    assert logs.of('cars/x')[0].scalars.as_arrow_array().to_pylist() == [1.0, 4.0, 9.0]


def test_charbonneau_traffic_has_a_space_time_view():
    """Test that the cars of Charbonneau's traffic system keep the agents visual and get a space-time view."""
    problem = _problem_of(_cars())
    visual = _agents_visual(problem)
    assert not isinstance(visual, HistogramVisual)
    views = visual.views_
    assert (type(views[0]).__name__, str(views[0].origin)) == ('TimeSeriesView', 'cars/x')


def test_traits_visual_logs_the_states_of_a_group(monkeypatch, tmp_path):
    """Test that a group of members without a space logs the histogram of every state and can show it first."""

    class WalkerElement(Element):
        """Walker element."""

        _visual = ('histograms', {'color_by': 'x', 'histogram_first': True})

        def __init__(self, label: str, *, x: float = 0.0, n_members: int | None = None) -> None:
            super().__init__(label, n_members=n_members)
            self.x = x

    walk = Interaction(
        'walk',
        roles={'target': 'walkers'},
        laws=lambda s: [
            DynamicLaw(target=s.target.x, update=s.target.x + draw('step', 'uniform', loc=-1, scale=1 - (-1))),
        ],
    )
    system = System(elements=[WalkerElement('walkers', n_members=50)], interactions=[walk])
    views = [type(view).__name__ for view in _views(default_blueprint(_problem_of(system)))]
    assert views[:2] == ['BarChartView', 'TimeSeriesView']
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        logged.append(path)
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('walkers', save_path=tmp_path / 'walkers.rrd')
    system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=3)
    assert 'walkers/x/histogram' in logged
    assert 'walkers/x/mean' in logged


def test_traits_visual_bins_every_trait_by_its_own_range(log_agents):
    """Test that the color range only starts the colored trait, so an integer trait outside it keeps every value."""
    visual, logs = HistogramVisual(color_by='strategy', color_range=(0.0, 1.0)), Logs()
    values = {'strategy': np.array([0.0, 1.0, 1.0]), 'equity': np.array([-3.0, 0.0, 2.0])}
    log_agents(visual, logs, 'traders', [AgentSnapshotResult(np.arange(3), values)])
    equity = logs.of('traders/equity/histogram')[0]
    assert sum(equity.values.as_arrow_array()[0].as_py()['buffer']) == 3
    assert visual.spans_['traders/equity'] == (-3.0, 2.0)
    assert visual.spans_['traders/strategy'] == (0.0, 1.0)
