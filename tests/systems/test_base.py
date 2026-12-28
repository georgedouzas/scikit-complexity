"""Test the `_base` module of `skcomplex.systems`."""

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm, UpdateTerm
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import BaseSolver, GradientDescentSolver, RungeKuttaSolver
from skcomplex.errors import NotPreparedError, ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

from ..conftest import QueueInteraction, _lorenz, _lotka_volterra


def _decay_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the decay of the unit at the rate `k`."""
    return [DynamicLaw(target=s.target.x, rate=-s.k * s.target.x)]


def _squared_level(s: SimpleNamespace) -> object:
    """Return the square of the level of the unit."""
    return s.unit.x**2


class PredatorPreySystem(BaseSystem):
    """System of prey and predators whose prey grow at the rate `r`, with every setting of a system."""

    def __init__(
        self,
        *,
        r: float = 1.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.r = r

    def _build_system(self) -> System:
        """Return the system of prey and predators."""
        return _lotka_volterra(r=self.r, label=self.label)


class LorenzFlowSystem(BaseSystem):
    """System of the Lorenz flow started at `(x, y, z)`, which learns from data by the option `learning`."""

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
        label: str = 'system',
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, learning=learning, learning_params=learning_params)
        self.x = x
        self.y = y
        self.z = z

    def _build_system(self) -> System:
        """Return the system of the Lorenz flow."""
        return _lorenz(x=self.x, y=self.y, z=self.z, label=self.label)


class MeadowSystem(BaseSystem):
    """System of one Lotka-Volterra meadow whose prey grow at the rate `r`."""

    def __init__(
        self,
        label: str = 'system',
        *,
        r: float = 1.1,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.r = r

    def _build_system(self) -> System:
        """Return the system of the meadow."""
        return System(self.label, components=[_lotka_volterra(label='meadow', r=self.r)])


def test_simulate_returns_trajectory() -> None:
    """Simulating a prepared system returns a trajectory up to the end time."""
    trajectory = MeadowSystem().prepare().simulate(horizon=2.0)
    assert isinstance(trajectory, TrajectoryResult)
    assert trajectory.times[-1] == pytest.approx(2.0)


def test_simulate_ends_at_the_end_time_of_the_call() -> None:
    """A run with an end time ends at it."""
    assert MeadowSystem().prepare().simulate(horizon=4).times[-1] == pytest.approx(4.0)


def test_simulate_runs_many_times() -> None:
    """One prepared system simulates twice with different end times and initial states."""
    system = MeadowSystem().prepare()
    short = system.simulate(horizon=1.0)
    other = system.prepare({'meadow/prey.x': 10.0}).simulate(horizon=2.0)
    assert short.times[-1] == pytest.approx(1.0)
    assert other.get_values('meadow/prey.x')[0] == pytest.approx(10.0)


def test_simulate_before_prepare_raises() -> None:
    """Simulating a system that was never prepared raises an error that asks for prepare."""
    with pytest.raises(NotPreparedError, match='Call `prepare\\(\\)` first'):
        MeadowSystem().simulate(horizon=1.0)


def test_simulate_after_set_params_raises() -> None:
    """Simulating after a constant changed raises an error that names the constant."""
    system = MeadowSystem().prepare().set_params(r=1.5)
    with pytest.raises(NotPreparedError, match=r'params r of the system'):
        system.simulate(horizon=1.0)


def test_prepare_reaches_run() -> None:
    """A model constant set before prepare reaches the components of the run."""
    slow = MeadowSystem(r=0.1).prepare().simulate(horizon=2.0).get_values('meadow/prey.x')[-1]
    fast = MeadowSystem().set_params(r=2.0).prepare().simulate(horizon=2.0).get_values('meadow/prey.x')[-1]
    assert fast > slow


def test_clone_keeps_model_constants() -> None:
    """Cloning a system keeps its model constants."""
    assert clone(MeadowSystem(r=0.7)).get_params() == {
        'backend': 'auto',
        'backend_params': None,
        'label': 'system',
        'r': 0.7,
        'solver': 'auto',
        'solver_params': None,
    }


def test_get_params_lists_the_solver_and_the_backend() -> None:
    """A ready-made system lists the solver and the backend among its constants, and a clone keeps them."""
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
    numba = system.simulate(horizon=1.0).get_values('meadow/prey.x')
    numpy = MeadowSystem(solver=RungeKuttaSolver(dt=0.01), backend=NumpyBackend()).prepare().simulate(horizon=1.0)
    assert numba == pytest.approx(numpy.get_values('meadow/prey.x'), rel=1e-9)


class TunedMeadowSystem(MeadowSystem):
    """System of one meadow whose built system chooses its own solver."""

    def _build_system(self) -> System:
        """Return the system of the meadow with the RK4 solver."""
        return System(
            self.label,
            components=[_lotka_volterra(label='meadow', r=self.r)],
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
    named = system.simulate(horizon=1.0).get_values('meadow/prey.x')
    given = MeadowSystem(solver=RungeKuttaSolver(dt=0.01), backend=NumbaBackend()).prepare().simulate(horizon=1.0)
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
def test_prepare_rejects_a_bad_name_or_bad_arguments(settings: dict[str, Any], match: str) -> None:
    """A name no solver or backend has, or arguments that do not fit, fail at prepare with the constant named."""
    with pytest.raises(ValidationError, match=match):
        MeadowSystem(**settings).prepare()


def test_set_params_changes_the_backend() -> None:
    """Setting the backend of a prepared ready-made system asks to prepare it again."""
    system = MeadowSystem().prepare().set_params(backend=NumbaBackend())
    with pytest.raises(NotPreparedError, match='params backend'):
        system.simulate(horizon=1.0)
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

    _law_classes = (UpdateTerm,)

    def __init__(self, label: str, *, target: Role = 'counter') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next count as the law."""
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context.get_value(f'{self.target}.n'), update=context.get_value(f'{self.target}.n') + 1),
        ]


def test_get_tags_reads_the_domains_of_values_from_the_laws() -> None:
    """The tags of a system whose element is given by values name the domains of the states its laws change."""
    counter = Element('counter', values={'n': 0.0, 'step': 0.5})
    tags = System(components=[counter, CountInteraction('count')]).get_tags().system_tags
    assert tags.domains == {'real'}
    assert tags.laws == {'update'}


def test_get_tags_reads_the_laws_of_a_one_off_interaction_once_prepared() -> None:
    """The kinds of laws a one-off interaction learns only when it is prepared are unknown until the system is."""
    flip = Interaction(
        'flip',
        roles={'target': 'voter'},
        laws=lambda s: [DynamicLaw(target=s.get_value('voter.n'), update=1 - s.get_value('voter.n'))],
    )
    system = System(components=[Element('voter', values={'n': 0}), flip])
    assert system.get_tags().system_tags.laws is None
    tags = system.prepare().get_tags().system_tags
    assert (tags.laws, tags.law_forms, tags.time, tags.form) == ({'update'}, {'map'}, {'discrete'}, 'discrete map')


def test_get_tags_drops_the_learned_tags_once_a_constant_changes() -> None:
    """A constant set after `prepare` makes the system give its declared tags, not the tags of the old compile."""
    flip = Interaction(
        'flip',
        roles={'target': 'voter'},
        laws=lambda s: [DynamicLaw(target=s.get_value('voter.n'), update=1 - s.get_value('voter.n'))],
    )
    system = System(components=[Element('voter', values={'n': 0}), flip]).prepare()
    assert system.get_tags().system_tags.laws == {'update'}
    assert system.set_params(random_state=1).get_tags().system_tags.laws is None


@pytest.mark.extra('learning')
def test_get_tags_of_a_system_that_trains_reads_its_form() -> None:
    """The tags of a prepared system that trains a nested network name the form of learning by gradient steps."""
    net = System(
        'net',
        components=[
            Element('unit', values={'x': 1.0}),
            Interaction('decay', roles={'target': 'unit'}, constants={'k': 0.5}, laws=_decay_laws),
        ],
    )
    solver = GradientDescentSolver(system='net', trained=['decay.k'], loss=Observable('error', _squared_level))
    system = System('trainer', components=[net], solver=solver, random_state=0)
    assert system.prepare().get_tags().system_tags.form == 'learning by gradient steps'


def test_simulate_a_static_system_needs_no_end_time():
    """Test that a system that only minimises an objective simulates with no horizon to its one frame."""
    bowl = Interaction(
        'bowl',
        roles={'target': 'p'},
        laws=lambda s: [StaticLaw(objective=(s.get_value('p.x') - 2) ** 2, over=s.get_value('p.x'))],
    )
    trajectory = System(components=[Element('p', values={'x': 0.0}), bowl]).prepare().simulate()
    assert trajectory.times.tolist() == [0.0]
    assert trajectory.get_values('p.x')[-1] == pytest.approx(2.0, abs=1e-6)


def test_simulate_runs_through_the_frames_of_an_array_horizon():
    """Test that an array horizon gives the frame times of the run."""
    system = MeadowSystem().prepare()
    assert system.simulate(horizon=np.arange(7) * 0.5).times.tolist() == pytest.approx(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
    )
    assert system.simulate(horizon=np.arange(5.0)).times.tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])


def test_get_params_of_a_ready_made_system_hold_no_run_setting():
    """Test that the settings of a ready-made system are constants, with no end time, spacing, or schedule."""
    params = PredatorPreySystem().get_params()
    assert {'observables', 'invariants', 'random_state', 'bindings', 'learning', 'learning_params'} <= set(params)
    assert not {'until', 'dt', 'schedule'} & set(params)
    assert not hasattr(BaseSystem, 'schedule')


def _double(s):
    """Return twice the level of the tank."""
    return 2 * s.tank.x


def _tank(**settings: Any) -> System:
    """Return a tank that drains at the rate `k` of the interaction `drain`, with the observable `double`."""
    drain = Interaction(
        'drain',
        roles={'target': 'tank'},
        constants={'k': 0.5},
        laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t), rate=-s.k * s.target.x)],
    )
    return System(
        'pond',
        components=[Element('tank', values={'x': 1.0}), drain],
        observables=[Observable('double', _double)],
        **settings,
    )


def test_simulate_without_a_horizon_raises():
    """Test that a system that is not static asks for a horizon when `simulate` is given none."""
    with pytest.raises(ValidationError, match=r"system 'pond' runs to the horizon of the call. Pass one to `simulate`"):
        _tank().prepare().simulate()


def test_ready_made_systems_keep_no_default_horizon():
    """Test that a ready-made system asks for a horizon, since no class keeps a default."""
    assert not hasattr(BaseSystem, '_horizon')
    with pytest.raises(ValidationError, match='runs to the horizon of the call'):
        PredatorPreySystem().prepare().simulate()


@pytest.mark.parametrize(
    ('settings', 'match'),
    [
        ({'bindings': [('rain', 'tank.x')]}, "The bindings of the system 'pond' are"),
        ({'bindings': {'rain': 'tank.x'}}, "The binding 'rain': 'tank.x' of the system 'pond' is not a pair"),
        ({'bindings': {'rain': ('tank.x', 'flood')}}, "of the system 'pond' is not a pair of a dotted system variable"),
        ({'learning': 'magic'}, "The learning of the system 'pond' is 'magic'"),
        ({'learning_params': {'strength': 2.0}}, "The learning_params of the system 'pond'"),
        ({'learning': 'nudging', 'learning_params': {'speed': 2.0}}, "The learning_params of the system 'pond'"),
        ({'learning': 'nudging', 'learning_params': {'strength': -1.0}}, "strength of nudging of the system 'pond'"),
    ],
)
def test_prepare_rejects_bad_data_settings(settings: dict[str, Any], match: str):
    """Test that invalid bindings, learning, or learning settings fail at prepare, naming the system and the setting."""
    with pytest.raises(ValidationError, match=match):
        _tank(**settings).prepare()


def test_prepare_gives_the_default_roles():
    """Test that a constant drives, a state at one time starts, and an observable over time compares."""
    system = _tank().prepare({'drain.k': ([0.0, 1.0], [0.5, 0.2]), 'tank.x': 3.0, 'double': ([0.0, 1.0], [6.0, 4.0])})
    assert system.bindings_ == {
        'drain.k': ('drain.k', 'drive'),
        'tank.x': ('tank.x', 'start'),
        'double': ('double', 'compare'),
    }
    assert system.initial_state_ == {'tank.x': 3.0}
    assert system.start_time_ == 0.0


def test_prepare_starts_at_the_time_of_the_start_data():
    """Test that a state given at one time starts the run at that time, and a state over time compares."""
    system = _tank().prepare({'tank.x': ([2.0], [3.0])})
    assert system.bindings_ == {'tank.x': ('tank.x', 'start')}
    assert system.start_time_ == 2.0
    trajectory = system.simulate(horizon=[3.0])
    assert trajectory.times.tolist() == [2.0, 3.0]
    assert trajectory.get_values('tank.x')[-1] == pytest.approx(3.0 * np.exp(-0.5), rel=1e-4)
    assert _tank().prepare({'tank.x': ([0.0, 1.0], [1.0, 0.6])}).bindings_ == {'tank.x': ('tank.x', 'compare')}


def test_prepare_binds_a_free_name_to_a_constant_of_an_interaction():
    """Test that a data variable bound to the constant of an interaction reaches its laws as the constant does."""
    system = _tank(bindings={'rate': ('drain.k', 'drive')}).prepare({'rate': ([0.0, 1.0], [0.0, 0.0])})
    assert system.bindings_ == {'rate': ('drain.k', 'drive')}
    assert system.simulate(horizon=2.0).get_values('tank.x')[-1] == pytest.approx(1.0)
    assert _tank().prepare().simulate(horizon=2.0).get_values('tank.x')[-1] == pytest.approx(np.exp(-1.0), rel=1e-4)


def test_prepare_rejects_an_unbound_free_name():
    """Test that a data variable that names no variable of the system raises an error that lists the variables."""
    with pytest.raises(ValidationError, match=r"'rain' names no variable of the system 'pond'.*tank\.x"):
        _tank().prepare({'rain': 1.0})


def test_prepare_rejects_start_data_of_the_wrong_number_of_members():
    """Test that start data with another number of values along `member` than the group raise an error."""
    grow = Interaction(
        'grow',
        roles={'target': 'cells'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('cells.x').diff(s.get_value('time')), rate=s.get_value('cells.x')),
        ],
    )
    cells = Element('cells', values={'x': [1.0, 2.0, 3.0]}, n_members=3)
    system = System(components=[cells, grow])
    with pytest.raises(ValidationError, match=r'give cells\.x 2 values along member, but the group of cells\.x has 3'):
        system.prepare({'cells.x': [1.0, 2.0]})


def test_prepare_compiles_once_across_new_data(monkeypatch: pytest.MonkeyPatch):
    """Test that preparing again with other start values does not compile again, and each run follows its data."""
    calls: list[object] = []
    prepare = MeadowSystem._prepare

    def count(self: MeadowSystem, context: None = None) -> None:
        calls.append(context)
        prepare(self, context)

    monkeypatch.setattr(MeadowSystem, '_prepare', count)
    system = MeadowSystem().prepare({'meadow/prey.x': 10.0})
    built = system.system_
    first = system.simulate(horizon=1.0).get_values('meadow/prey.x')
    second = system.prepare({'meadow/prey.x': 20.0}).simulate(horizon=1.0).get_values('meadow/prey.x')
    assert len(calls) == 1
    assert system.system_ is built
    assert (first[0], second[0]) == (10.0, 20.0)
    system.set_params(r=1.5).prepare()
    assert len(calls) == 2


@pytest.mark.parametrize(
    ('data', 'role'),
    [({'meadow/prey.x': 20.0}, 'start'), ({'meadow/prey.x': ([0.0, 1.0], [20.0, 30.0])}, 'compare')],
)
def test_simulate_rejects_start_or_compare_data(data: dict[str, Any], role: str):
    """Test that data of `simulate` that start or compare a variable raise an error that points to `prepare`."""
    with pytest.raises(ValidationError, match=rf'hold meadow/prey.x, whose role is {role}.*pass {role} values to'):
        MeadowSystem().prepare().simulate(horizon=1.0, data=data)


def test_prepare_learns_nothing_by_default():
    """Test that the default learning option leaves the start alone, and compare data leave the run unchanged."""
    system = PredatorPreySystem().prepare({'prey.x': ([0.0, 1.0, 2.0], [40.0, 50.0, 60.0])})
    assert (system.learning, system.initial_state_, system.start_time_) == (None, None, 0.0)
    plain = PredatorPreySystem().prepare().simulate(horizon=2.0)
    np.testing.assert_allclose(system.simulate(horizon=2.0).get_values('prey.x'), plain.get_values('prey.x'))


@pytest.mark.slow
def test_prepare_nudges_a_lorenz_system_toward_its_observations():
    """Test that nudging a Lorenz system started far away toward observed `x` until 20 ends near the true state."""
    frames = np.arange(2001) * 0.01
    truth = LorenzFlowSystem().prepare().simulate(horizon=frames)
    system = LorenzFlowSystem(x=-8.0, y=7.0, z=15.0, learning='nudging', learning_params={'strength': 10.0})
    system.prepare({'lorenz.x': (frames, truth.get_values('lorenz.x'))})
    assert system.bindings_ == {'lorenz.x': ('lorenz.x', 'compare')}
    assert system.start_time_ == pytest.approx(20.0)
    for name in ('lorenz.x', 'lorenz.y', 'lorenz.z'):
        assert system.initial_state_[name] == pytest.approx(truth.get_values(name)[-1], rel=0.05)
    assert system.simulate(horizon=[21.0]).times.tolist() == pytest.approx([20.0, 21.0])


def _agent(**settings: Any) -> System:
    """Return an agent whose update law adds half the driven reward to its adaptive weight `w`."""
    learn = Interaction(
        'learn',
        roles={'target': 'agent'},
        constants={'reward': 0.0, 'rate': 0.5},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('agent.w'),
                update=s.get_value('agent.w') + s.get_value('rate') * s.get_value('reward'),
            ),
        ],
    )
    return System(components=[Element('agent', values={'w': 1.0}), learn], **settings)


def test_prepare_runs_an_agent_over_its_history():
    """Test that `learning='run'` keeps the weight the update laws reach over the rewards of the history."""
    system = _agent(learning='run').prepare({'learn.reward': ([0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 1.0])})
    assert system.initial_state_ == {'agent.w': pytest.approx(2.5)}
    assert system.start_time_ == 3.0
    trajectory = system.simulate(horizon=5)
    assert trajectory.times.tolist() == [3.0, 4.0, 5.0]
    assert trajectory.get_values('agent.w').tolist() == pytest.approx([2.5, 3.0, 3.5])
    assert _agent().prepare({'learn.reward': ([0.0, 1.0], [1.0, 0.0])}).initial_state_ is None


def test_prepare_rejects_nudging_of_a_form_without_rates():
    """Test that nudging a discrete map or a jump process raises an error that names the form."""
    history = {'agent.w': ([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])}
    with pytest.raises(ValidationError, match='is a discrete map, but nudging needs rate laws'):
        _agent(learning='nudging').prepare(history)
    decay = Interaction(
        'decay',
        roles={'target': 'atoms'},
        laws=lambda s: [
            DynamicLaw(jumps={'jump': {'frequency': s.get_value('atoms.n'), 'change': {s.get_value('atoms.n'): -1}}}),
        ],
    )
    atoms = System(components=[Element('atoms', values={'n': 10.0}), decay], learning='nudging')
    with pytest.raises(ValidationError, match='is a jump process, but nudging needs rate laws'):
        atoms.set_params(random_state=0).prepare({'atoms.n': ([0.0, 1.0], [10.0, 9.0])})


def test_data_compare_a_report_of_agent_based_rules():
    """Test that data over time named after a report of agent-based rules compare with it."""
    orders = np.empty(2, dtype=object)
    orders[:] = [(), (7,)]
    queues = Element('queues', values={'orders': orders}, n_members=2)
    system = System(components=[queues, QueueInteraction('queue', target='queues')], random_state=0)
    system.prepare({'queue.longest': ([1.0, 2.0], [0.1, 0.2])})
    assert system.bindings_ == {'queue.longest': ('queue.longest', 'compare')}
