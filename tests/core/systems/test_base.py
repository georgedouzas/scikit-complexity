"""Test the `_base` module of `skcomplex.core.systems`."""

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import pytest
from sklearn.base import clone

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, ObjectiveLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.errors import NotPreparedError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.computer_science.neural_networks import ElmanNetworkSystem


class MeadowSystem(BaseSystem):
    """System of one Lotka-Volterra meadow whose prey grow at the rate `r`."""

    def __init__(
        self,
        label: str = 'system',
        *,
        r: float = 1.1,
        until: float | None = 4.0,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            until=until,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.r = r

    def _prepare(self, context: Sequence[Observable] | None = None) -> None:
        """Set the system of the meadow."""
        super()._prepare(context)
        self.system_ = System(self.label, systems=[LotkaVolterraSystem(label='meadow', r=self.r)])


def test_simulate_returns_trajectory() -> None:
    """Simulating a prepared system returns a trajectory up to the end time."""
    trajectory = MeadowSystem().prepare().simulate(until=2.0)
    assert isinstance(trajectory, TrajectoryResult)
    assert trajectory.times[-1] == pytest.approx(2.0)


def test_simulate_uses_tuned_end_time() -> None:
    """A run without an end time uses the tuned one."""
    assert MeadowSystem().prepare().simulate().times[-1] == pytest.approx(4.0)


def test_simulate_runs_many_times() -> None:
    """One prepared system simulates twice with different end times and initial states."""
    system = MeadowSystem().prepare()
    short = system.simulate(until=1.0)
    other = system.simulate(until=2.0, initial_state={'meadow/prey.x': 10.0})
    assert short.times[-1] == pytest.approx(1.0)
    assert other.get_values('meadow/prey.x')[0] == pytest.approx(10.0)


def test_simulate_before_prepare_raises() -> None:
    """Simulating a system that was never prepared raises an error that asks for prepare."""
    with pytest.raises(NotPreparedError, match='Call `prepare\\(\\)` first'):
        MeadowSystem().simulate(until=1.0)


def test_simulate_after_set_params_raises() -> None:
    """Simulating after a parameter changed raises an error that names the parameter."""
    system = MeadowSystem().prepare().set_params(r=1.5)
    with pytest.raises(NotPreparedError, match=r'parameters r of the system'):
        system.simulate(until=1.0)


def test_prepare_reaches_run() -> None:
    """A model parameter set before prepare reaches the components of the run."""
    slow = MeadowSystem(r=0.1).prepare().simulate(until=2.0).get_values('meadow/prey.x')[-1]
    fast = MeadowSystem().set_params(r=2.0).prepare().simulate(until=2.0).get_values('meadow/prey.x')[-1]
    assert fast > slow


def test_clone_keeps_model_parameters() -> None:
    """Cloning a system keeps its model parameters."""
    assert clone(MeadowSystem(r=0.7)).get_params() == {
        'backend': 'auto',
        'backend_params': None,
        'label': 'system',
        'r': 0.7,
        'solver': 'auto',
        'solver_params': None,
        'until': 4.0,
    }


def test_get_params_lists_the_solver_and_the_backend() -> None:
    """A ready-made system lists the solver and the backend among its parameters, and a clone keeps them."""
    system = MeadowSystem(r=0.7, solver=RungeKuttaSolver(dt=0.01), backend=NumbaBackend())
    params = system.get_params(deep=False)
    assert isinstance(params['solver'], RungeKuttaSolver)
    assert isinstance(params['backend'], NumbaBackend)
    assert isinstance(clone(system).get_params()['backend'], NumbaBackend)


def test_prepare_passes_the_solver_and_the_backend_to_the_built_system() -> None:
    """The solver and the backend of a ready-made system reach the system it builds and the run."""
    system = MeadowSystem(solver=RungeKuttaSolver(dt=0.01), backend=NumbaBackend()).prepare()
    assert isinstance(system.solver_, RungeKuttaSolver)
    assert isinstance(system.backend_, NumbaBackend)
    assert isinstance(system.system_.backend, NumbaBackend)
    numba = system.simulate(until=1.0).get_values('meadow/prey.x')
    numpy = MeadowSystem(solver=RungeKuttaSolver(dt=0.01), backend=NumpyBackend()).prepare().simulate(until=1.0)
    assert numba == pytest.approx(numpy.get_values('meadow/prey.x'), rel=1e-9)


class TunedMeadowSystem(MeadowSystem):
    """System of one meadow whose built system chooses its own solver."""

    def _prepare(self, context: Sequence[Observable] | None = None) -> None:
        """Set the system of the meadow with the RK4 solver."""
        super()._prepare(context)
        self.system_ = System(
            self.label,
            systems=[LotkaVolterraSystem(label='meadow', r=self.r)],
            solver=RungeKuttaSolver(dt=0.01),
        )


def test_prepare_keeps_the_solver_of_the_built_system_for_auto() -> None:
    """A ready-made system left at `'auto'` keeps the solver its built system chooses, and a given one wins."""
    assert isinstance(TunedMeadowSystem().prepare().solver_, RungeKuttaSolver)
    assert TunedMeadowSystem(solver=RungeKuttaSolver(dt=0.02)).prepare().solver_.dt == 0.02


def test_prepare_builds_the_solver_and_the_backend_a_name_gives() -> None:
    """A solver and a backend given by name, with their arguments, reach the built system and the run."""
    system = MeadowSystem(solver='runge_kutta', solver_params={'dt': 0.01}, backend='numba').prepare()
    assert isinstance(system.solver_, RungeKuttaSolver)
    assert system.solver_.dt == 0.01
    assert isinstance(system.backend_, NumbaBackend)
    named = system.simulate(until=1.0).get_values('meadow/prey.x')
    given = MeadowSystem(solver=RungeKuttaSolver(dt=0.01), backend=NumbaBackend()).prepare().simulate(until=1.0)
    assert named == pytest.approx(given.get_values('meadow/prey.x'), rel=1e-12)


def test_prepare_replaces_the_tuned_solver_by_a_named_one() -> None:
    """A solver given by name replaces the solver the built system chooses."""
    system = TunedMeadowSystem(solver='runge_kutta', solver_params={'dt': 0.02}).prepare()
    assert system.solver_.dt == 0.02


def test_clone_keeps_the_arguments_of_a_named_solver() -> None:
    """A clone keeps the name of the solver and its arguments."""
    params = clone(MeadowSystem(solver='runge_kutta', solver_params={'dt': 0.01})).get_params()
    assert (params['solver'], params['solver_params']) == ('runge_kutta', {'dt': 0.01})


@pytest.mark.parametrize(
    ('settings', 'match'),
    [
        ({'solver': 'fast'}, "solver of the system 'system' must be 'auto', a BaseSolver, or one of the names"),
        ({'backend': 'cuda'}, "backend of the system 'system' must be 'auto', a BaseBackend, or one of the names"),
        ({'solver_params': {'dt': 0.01}}, "solver_params of the system 'system' must be a mapping"),
        ({'solver': RungeKuttaSolver(), 'solver_params': {'dt': 0.01}}, 'given with the name of a solver'),
        ({'solver': 'runge_kutta', 'solver_params': [0.01]}, 'must be a mapping'),
        ({'backend': 'numba', 'backend_params': {'speed': 1}}, "backend_params of the system 'system' do not fit"),
        ({'solver': 'scipy_ode', 'solver_params': {'method': 'bogus'}}, "method of ScipyODESolver is 'bogus'"),
    ],
)
def test_prepare_rejects_a_bad_name_or_bad_arguments(settings: dict[str, object], match: str) -> None:
    """A name no solver or backend has, or arguments that do not fit, fail at prepare with the parameter named."""
    with pytest.raises(ValidationError, match=match):
        MeadowSystem(**settings).prepare()


def test_set_params_changes_the_backend() -> None:
    """Setting the backend of a prepared ready-made system asks to prepare it again."""
    system = MeadowSystem().prepare().set_params(backend=NumbaBackend())
    with pytest.raises(NotPreparedError, match='parameters backend'):
        system.simulate(until=1.0)
    assert isinstance(system.prepare().backend_, NumbaBackend)


def test_prepare_exposes_what_the_built_system_learned() -> None:
    """A ready-made system exposes the states, equations, form, and solver of the system it builds."""
    system = MeadowSystem().prepare()
    assert system.states_ == ('meadow/prey.x', 'meadow/predators.x')
    assert system.form_ == 'ordinary differential equations'
    assert system.equations_ == system.system_.equations_
    assert system.solver_ is system.system_.solver_


class CountInteraction(Interaction):
    """Interaction that adds one to a count at every step."""

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'counter') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next count as the law."""
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target.n, context.target.n + 1)]


def test_get_tags_reads_the_domains_of_values_from_the_laws() -> None:
    """The tags of a system whose element is given by values name the domains of the states its laws change."""
    counter = Element('counter', values={'n': 0.0, 'step': 0.5})
    tags = System(elements=[counter], interactions=[CountInteraction('count')]).get_tags().system_tags
    assert tags.domains == {'real'}
    assert tags.laws == {'update'}


def test_get_tags_reads_the_laws_of_a_one_off_interaction_once_prepared() -> None:
    """The kinds of laws a one-off interaction learns only when it is prepared are unknown until the system is."""
    flip = Interaction('flip', roles={'target': 'voter'}, laws=lambda s: [UpdateLaw(s.target.n, 1 - s.target.n)])
    system = System(elements=[Element('voter', values={'n': 0})], interactions=[flip])
    assert system.get_tags().system_tags.laws is None
    tags = system.prepare().get_tags().system_tags
    assert (tags.laws, tags.law_forms, tags.time, tags.form) == ({'update'}, {'map'}, {'discrete'}, 'discrete map')


def test_get_tags_drops_the_learned_tags_once_a_parameter_changes() -> None:
    """A parameter set after `prepare` makes the system give its declared tags, not the tags of the old compile."""
    flip = Interaction('flip', roles={'target': 'voter'}, laws=lambda s: [UpdateLaw(s.target.n, 1 - s.target.n)])
    system = System(elements=[Element('voter', values={'n': 0})], interactions=[flip]).prepare()
    assert system.get_tags().system_tags.laws == {'update'}
    assert system.set_params(dt=0.5).get_tags().system_tags.laws is None


def test_get_tags_of_a_system_that_trains_reads_its_form() -> None:
    """The tags of a prepared system that trains a nested network name the form of learning by gradient steps."""
    assert ElmanNetworkSystem(random_state=0).prepare().get_tags().system_tags.form == 'learning by gradient steps'


def test_simulate_a_static_system_needs_no_end_time():
    """Test that a system that only minimises an objective simulates with no `until` to its one frame."""
    bowl = Interaction('bowl', roles={'target': 'p'}, laws=lambda s: [ObjectiveLaw((s.target.x - 2) ** 2, s.target.x)])
    trajectory = System(elements=[Element('p', values={'x': 0.0})], interactions=[bowl]).prepare().simulate()
    assert trajectory.times.tolist() == [0.0]
    assert trajectory.get_values('p.x')[-1] == pytest.approx(2.0, abs=1e-6)


class SettingsMeadowSystem(BaseSystem):
    """System of one Lotka-Volterra meadow whose run settings are constructor parameters with tuned defaults."""

    def __init__(
        self,
        r: float = 1.1,
        *,
        label: str = 'system',
        random_state: int | None = None,
        until: float | None = 3.0,
        dt: float | None = 0.5,
        observables: Sequence[Observable] = (),
        invariants: dict[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.r = r

    def _prepare(self, context: None = None) -> None:
        """Set the system of the meadow."""
        super()._prepare(context)
        self.system_ = System(self.label, systems=[LotkaVolterraSystem(label='meadow', r=self.r)])


def test_run_settings_of_a_ready_made_system_are_parameters():
    """Test that `simulate` reads the run settings a ready-made system takes, which `set_params` and `clone` see."""
    system = SettingsMeadowSystem()
    assert {'until', 'dt', 'observables', 'invariants', 'random_state'} <= set(system.get_params())
    assert system.prepare().simulate().times.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    longer = clone(system).set_params(until=4.0, dt=1.0).prepare().simulate()
    assert longer.times.tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
