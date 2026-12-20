"""Test the listing of the ready-made systems, and that every system conforms to the generic interface."""

import multiprocessing
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from skcomplex.core import Tags
from skcomplex.core.engine.problems import Problem
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import RegistryError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.systems import _catalog, all_systems
from skcomplex.systems._catalog import _SystemClasses
from skcomplex.systems.biology.common.populations import (
    ExponentialGrowthInteraction,
    MortalityInteraction,
    PopulationElement,
    PredationInteraction,
)
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.economics.finance import OrderBookSystem
from skcomplex.systems.mathematics.stochastic_processes import PoissonProcessSystem
from skcomplex.systems.physics.active_matter import ActiveGelsSystem
from skcomplex.systems.physics.statistical_mechanics import IdealGasSystem
from skcomplex.systems.social.opinion_dynamics import AxelrodSystem

from ..conftest import _horizon
from .conftest import _system_params

CONFORMANCE_FRAMES = 10
EXTRA_CLASSES = """
class LotkaSystem:
    _topics = ('ecology',)

class SpinsSystem:
    _topics = ('quantum',)
    _extras = ('physics-quantum',)

class GasSystem:
    _topics = ('gas',)
    _extras = ('physics-particles',)
"""
CONFORMANCE_SPACING = 0.05
SLOW = {
    'ActiveGelsSystem',
    'CocoaSystem',
    'CometsSystem',
    'CommunityFBASystem',
    'DynamicMultispeciesFBASystem',
    'GrigorchukAutomatonSystem',
    'HigherOrderRandomLotkaVolterraSystem',
    'HyperbolicChemotaxisSystem',
    'InterdependentNetworkCascadeSystem',
    'KerrFrameDraggingSystem',
    'KochCurveSystem',
    'KoopmanModelPredictiveControlSystem',
    'LifeInATreeSystem',
    'NetworkSuperpositionSystem',
    'SmallWorldLifeSystem',
    'SpatialTriadicPercolationSystem',
    'WilhiteTradeNetworksSystem',
}
FIELDS = [
    'biology',
    'chemistry',
    'computer_science',
    'economics',
    'engineering',
    'mathematics',
    'physics',
    'social',
]
PROBED_COLUMNS = 40


def _short_run(system: BaseSystem, path: Path) -> tuple[TrajectoryResult, RerunObserver]:
    """Return a run of a few frames of a system and its recording, in whole steps where its form takes only those."""
    prepared = system.prepare()
    for spacing in (CONFORMANCE_SPACING, 1.0):
        observer = RerunObserver(type(system).__name__, save_path=path)
        try:
            trajectory = prepared.simulate(np.arange(CONFORMANCE_FRAMES + 1) * spacing, observers=[observer])
        except ValidationError as error:
            if 'not a whole step' not in str(error):
                raise
            continue
        return trajectory, observer
    error_msg = f'{type(system).__name__} runs neither {CONFORMANCE_SPACING} apart nor in whole steps.'
    raise AssertionError(error_msg)


def _undeclared_laws(compiled: object) -> list[str]:
    """Return the laws an interaction of the compiled components of a system returned that its class does not list."""
    found = [
        f'{interaction.label}: {type(law).__name__}'
        for interaction in getattr(compiled, 'interactions', ())
        for law in getattr(interaction, 'laws_', ())
        if interaction.get_requirements().laws and not isinstance(law, interaction.get_requirements().laws)
    ]
    return found + [item for child in getattr(compiled, 'systems', ()) for item in _undeclared_laws(child)]


def test_tuned_solver_depends_on_the_model_parameters():
    """Test that a system class whose tuned solver depends on its model parameters gives it for these."""
    assert ActiveGelsSystem(shape=(4, 4), random_state=0).prepare().solver_.dt == 5e-4
    polar = ActiveGelsSystem(shape=(4, 4), order='polar', random_state=0).prepare()
    assert polar.solver_.dt == 0.05
    assert polar.simulate(horizon=2.0).times[-1] == 2.0


def test_simulate_reads_the_run_settings_of_an_instance():
    """Test that the observables and invariants of an instance are those `simulate` records and checks."""
    system = AxelrodSystem(shape=(4, 4), random_state=0).prepare()
    trajectory = system.simulate(horizon=1)
    assert system.observables_
    assert all(len(trajectory.get_values(spec.label)) == len(trajectory.times) for spec in system.observables_)
    assert OrderBookSystem(random_state=0).invariants == {'total_money': 1e-6, 'total_shares': 1e-6}


def test_importing_the_systems_imports_no_system_module():
    """Test that importing the systems package loads no module of a field."""
    code = """
import sys
import skcomplex.systems
fields = {'biology', 'chemistry', 'computer_science', 'economics', 'engineering', 'mathematics', 'physics', 'social'}
loaded = [name for name in sys.modules if name.startswith('skcomplex.systems.') and name.split('.')[2] in fields]
assert loaded == [], loaded
"""
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code, {}))
    process.start()
    process.join()
    assert process.exitcode == 0


def test_all_systems_lists_system_classes_by_field_and_topics():
    """Test that the system classes of a field or with topics are listed by class name, sorted, and imported alone."""
    code = """
import sys
from skcomplex.systems import all_systems
from skcomplex.core.systems import BaseSystem
listed = all_systems(field='chemistry/pattern_formation')
assert [name for name, _ in listed] == ['BrusselatorSystem', 'GrayScottSystem', 'SchnakenbergSystem'], listed
assert all(issubclass(system, BaseSystem) and system.__name__ == name for name, system in listed)
loaded = [name for name in sys.modules if name.startswith('skcomplex.systems.chemistry.kinetics')]
assert loaded == [], loaded
assert [name for name, _ in all_systems(field='chemistry', topics=('oscillation', 'pde'))] == ['BrusselatorSystem']
"""
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code, {}))
    process.start()
    process.join()
    assert process.exitcode == 0


def test_all_systems_filters_by_capability_tags():
    """Test that filtering by capability tags keeps the system classes whose tags hold every wanted value."""
    stochastic = all_systems(field='chemistry', tags={'randomness': 'stochastic'})
    assert [name for name, _ in stochastic] == ['ChemicalLangevinEquationSystem', 'ChemicalLangevinNetworkSystem']
    lattice = all_systems(field='chemistry', tags={'space': 'lattice', 'laws': ['update']})
    assert [name for name, _ in lattice] == ['CyclicCellularAutomatonSystem', 'HodgepodgeSystem']
    with pytest.raises(ValidationError, match="The tag 'spaces' is unknown"):
        all_systems(field='chemistry', tags={'spaces': 'lattice'})


def test_listing_rejects_a_system_class_without_suffix_or_with_computed_topics(tmp_path: Path):
    """Test that a class giving `_topics` needs the suffix `System` and literal topics."""
    module = tmp_path / 'physics' / 'mechanics' / '_classes.py'
    module.parent.mkdir(parents=True)
    module.write_text("class Pendulum:\n    _topics = ('pendulum',)\n")
    with pytest.raises(RegistryError, match='Name it with the suffix `System`'):
        _SystemClasses(tmp_path).get_classes()
    module.write_text("class PendulumSystem:\n    _topics = tuple(['pendulum'])\n")
    with pytest.raises(RegistryError, match="defines the class variable '_topics' with a value computed at run time"):
        _SystemClasses(tmp_path).get_classes()


def _write_extra_classes(root: Path) -> _SystemClasses:
    """Write a package with a core class, a `quantum` class, and a `particles` class."""
    module = root / 'catalog_extras' / 'physics' / '_classes.py'
    module.parent.mkdir(parents=True)
    for folder in (root / 'catalog_extras', module.parent):
        (folder / '__init__.py').write_text('')
    module.write_text(EXTRA_CLASSES)
    return _SystemClasses(root / 'catalog_extras', package='catalog_extras')


def test_get_classes_selects_by_extras(tmp_path: Path, monkeypatch):
    """Test that extras select core classes, given extras, or installed extras."""
    monkeypatch.syspath_prepend(tmp_path)
    classes = _write_extra_classes(tmp_path)
    assert [name for name, _ in classes.get_classes()] == ['GasSystem', 'LotkaSystem', 'SpinsSystem']
    assert [name for name, _ in classes.get_classes(extras=())] == ['LotkaSystem']
    assert [name for name, _ in classes.get_classes(extras=['physics-quantum'])] == ['LotkaSystem', 'SpinsSystem']
    monkeypatch.setattr(_catalog, 'has_extra', lambda extra: extra == 'physics-quantum')
    assert [name for name, _ in classes.get_classes(extras='installed')] == ['LotkaSystem', 'SpinsSystem']


def test_get_classes_rejects_an_unknown_extra(tmp_path: Path, monkeypatch):
    """Test that an unknown extra is named along with the known extras."""
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ValidationError, match=r"no extra 'quantm'\. Use 'installed' or some of physics-particles"):
        _write_extra_classes(tmp_path).get_classes(extras=['quantm'])


def test_listing_rejects_an_unknown_declared_extra(tmp_path: Path):
    """Test that a class declaring an unknown extra is refused."""
    module = tmp_path / 'physics' / '_classes.py'
    module.parent.mkdir(parents=True)
    module.write_text("class GasSystem:\n    _topics = ('gas',)\n    _extras = ('viz',)\n")
    with pytest.raises(RegistryError, match="gives '_extras' as \\('viz',\\)"):
        _SystemClasses(tmp_path).get_classes()


def _probe_pattern(problem, x, p, rng):
    """Check that the central differences of a drift in sampled columns lie inside the derived Jacobian pattern."""
    pattern = problem.jacobian.get_pattern()
    if pattern is None:
        return
    pattern = pattern.tocsc()
    rates = np.abs(problem.drift(0.0, x, p))
    size = x.size
    for column in rng.choice(size, min(size, PROBED_COLUMNS), replace=False):
        step = 1e-6 * max(1.0, abs(x[column]))
        shift = np.zeros(size)
        shift[column] = step
        with np.errstate(all='ignore'):
            derivative = (problem.drift(0.0, x + shift, p) - problem.drift(0.0, x - shift, p)) / (2 * step)
        found = np.flatnonzero(np.isfinite(derivative) & (np.abs(derivative) > 1e-8 + 1e-7 * rates))
        allowed = pattern[:, [column]].nonzero()[0]
        assert set(found) <= set(allowed), f'column {column} reaches rows {sorted(set(found) - set(allowed))}'


def test_all_systems_filters_by_field():
    """Test that the systems of a field or subfield are listed, each with its field, references, and description."""
    ecology = all_systems(field='biology/ecology')
    names = [name for name, _ in ecology]
    assert {'ExponentialGrowthSystem', 'LogisticGrowthSystem', 'LotkaVolterraSystem', 'WolfSheepSystem'} <= set(names)
    assert all(
        system.get_field() == 'biology/ecology' and '\nReferences:\n' in str(system.__doc__) for _, system in ecology
    )
    biology = all_systems(field='biology')
    assert set(names) < {name for name, _ in biology}
    assert {system.get_field().partition('/')[0] for _, system in biology} == {'biology'}


def test_every_system_has_one_field_path():
    """Test that every ready-made system lives in one subfield, named by a field path of a known field."""
    library = all_systems()
    assert len({name for name, _ in library}) == len(library)
    assert {system.get_field().split('/')[0] for _, system in library} == set(FIELDS)
    assert all(len(system.get_field().split('/')) == 2 for _, system in library)


def test_all_systems_filters_by_topic():
    """Test that listing by a topic keeps only the systems with it."""
    assert {name for name, _ in all_systems(topics='agents')} >= {'WolfSheepSystem', 'SchellingSystem', 'VoterSystem'}


def test_system_class_matches_components():
    """Test that a system class runs like the same system built from its components."""
    built = System(
        elements=[PopulationElement('prey', x=40.0), PopulationElement('predators', x=9.0)],
        interactions=[
            ExponentialGrowthInteraction('growth', target='prey', r=1.1),
            PredationInteraction('predation', predator='predators', prey='prey', a=0.2, b=0.1),
            MortalityInteraction('death', target='predators', d=0.4),
        ],
    )
    first = LotkaVolterraSystem(a=0.2).prepare().system_.prepare().simulate(horizon=_horizon(5, 0.1)).states
    second = built.prepare().simulate(horizon=_horizon(5, 0.1)).states
    assert np.array_equal(first, second)


@pytest.mark.parametrize('system', _system_params(SLOW))
def test_system_conforms(system: type[BaseSystem], tmp_path: Path):
    """Test that a ready-made system is built, validated, compiled, simulated, logged, and cloned generically."""
    built = system()
    trajectory, observer = _short_run(built.set_params(random_state=0), tmp_path / 'run.rrd')
    assert _undeclared_laws(built.system_._composite) == []
    problem = trajectory.problem
    assert observer.logged_frames_ == len(trajectory.times)
    for name in problem.states.names:
        assert len(trajectory.get_values(name)) == len(trajectory.times)
    for scope, observable in problem.observables:
        assert len(trajectory.get_values(f'{scope}/{observable.label}' if scope else observable.label)) == len(
            trajectory.times,
        )
    copy = clone(built)
    assert copy is not built
    assert copy.prepare().simulate(0).problem.states.names == problem.states.names


@pytest.mark.parametrize('system', _system_params(SLOW, sample=False))
def test_system_gives_its_tags_before_prepare(system: type[BaseSystem]):
    """Test that every ready-made system gives its tags without being prepared."""
    assert isinstance(system().get_tags(), Tags)


@pytest.mark.parametrize('system', _system_params(SLOW))
def test_jacobian_pattern_holds_finite_differences(system: type[BaseSystem]):
    """Test that the Jacobian pattern of every ODE system holds finite differences.

    The finite differences are taken at random states.
    """
    built = system()
    problem = built.prepare().system_._problem
    if not isinstance(problem, Problem) or problem.jacobian is None or problem.delays or problem.drift is None:
        pytest.skip('The system has no ODE form without delays.')
    rng = np.random.default_rng(0)
    for _ in range(3):
        x = problem.initial_state * (1 + 0.1 * rng.random(problem.initial_state.size))
        x = x + 0.01 * rng.random(x.size)
        _probe_pattern(problem, x, problem.initial_parameters, rng)


@pytest.mark.slow
def test_seeded_runs_of_a_stochastic_system_repeat():
    """Test that seeded runs repeat, for random initial conditions and for stochastic dynamics."""
    gas = IdealGasSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.01).get_values("gas.x'")
    np.testing.assert_array_equal(
        gas,
        IdealGasSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.01).get_values("gas.x'"),
    )
    assert not np.array_equal(
        gas,
        IdealGasSystem(random_state=None).prepare().simulate(horizon=np.arange(201) * 0.01).get_values("gas.x'"),
    )
    counts = PoissonProcessSystem(random_state=0).prepare().simulate(30.0).get_values('counters.count')
    np.testing.assert_array_equal(
        counts,
        PoissonProcessSystem(random_state=0).prepare().simulate(30.0).get_values('counters.count'),
    )
    assert not np.array_equal(
        counts,
        PoissonProcessSystem(random_state=None).prepare().simulate(30.0).get_values('counters.count'),
    )


def test_all_systems_lists_no_general_class():
    """Test that the listing of the systems holds no class of `systems/general`, which holds realizations only."""
    assert not [name for name, system in all_systems() if system.__module__.startswith('skcomplex.systems.general')]
