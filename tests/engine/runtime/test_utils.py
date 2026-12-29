"""Test the `_utils` module of `skcomplex.engine.runtime`."""

from collections.abc import Mapping, Sequence

import numpy as np
import pytest
from scipy import stats

from skcomplex import SystemTags, Tags
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import JaxBackend
from skcomplex.engine.runtime import RecorderObserver, TrajectoryResult
from skcomplex.engine.runtime._simulations import Simulation
from skcomplex.engine.runtime._utils import run_problem
from skcomplex.engine.solvers import FractionalEulerMaruyamaSolver, GillespieSolver, LatticeSolver, RootSolver
from skcomplex.errors import ConservationError, TagError, ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

LEAKY_INVARIANTS = {'tank.level': 1e-9}


def _decay(label: str = 'decay', target: str = 'tank', k: float = 1.0) -> Interaction:
    """Return an interaction that makes the level of a tank decay at the rate `k`."""
    return Interaction(
        label,
        roles={'target': target},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{target}.x').diff(s.get_value('time')),
                rate=-k * s.get_value(f'{target}.x'),
            ),
        ],
    )


def _double(namespace):
    """Return twice the state of a tank."""
    return 2 * namespace.x


DECAY_OBSERVABLES = (Observable('double', _double, element='tank'),)


class DecaySystem(BaseSystem):
    """System of exponential decay."""

    def __init__(
        self,
        label: str = 'decay',
        k: float = 1.0,
        observables: Sequence[Observable] = DECAY_OBSERVABLES,
    ) -> None:
        super().__init__(label, observables=observables)
        self.k = k

    def _build_system(self) -> System:
        """Return the system of one decaying tank."""
        tank = Element('tank', states={'x': 1.0})
        return System(self.label, components=[tank, _decay(k=self.k)])

    def _prepare(self, context=None):
        """Prepare the tank and start it from a tuned level."""
        super()._prepare(context)
        self.initial_state_ = {'tank.x': 4.0}


def _level(namespace):
    """Return the level of a tank."""
    return namespace.x


LEAKY_OBSERVABLES = (Observable('level', _level, element='tank'),)


class LeakySystem(BaseSystem):
    """System of one leaky tank, with tuned invariants and default drive data that stop the leak."""

    def __init__(
        self,
        label: str = 'system',
        observables: Sequence[Observable] = LEAKY_OBSERVABLES,
        invariants: Mapping[str, float] | None = LEAKY_INVARIANTS,
    ) -> None:
        super().__init__(label, observables=observables, invariants=invariants)

    def _build_system(self) -> System:
        """Return the system of one tank that leaks at the rate `k` of the leak."""
        leak = Interaction(
            'leak',
            constants={'k': 1.0},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('tank.x').diff(s.get_value('time')),
                    rate=-s.get_value('k') * s.get_value('tank.x'),
                ),
            ],
        )
        return System(self.label, components=[Element('tank', states={'x': 1.0}), leak])

    def _get_default_data(self):
        """Return the drive data that hold the rate of the leak at 0."""
        return {'leak.k': ([0.0], [0.0])}


def _jump_system(solver: GillespieSolver | str = 'auto') -> System:
    """Return a system of one jump interaction."""
    jump = Interaction(
        'drop',
        laws=lambda s: [
            DynamicLaw(jumps={'jump': {'frequency': s.get_value('tank.x'), 'change': {s.get_value('tank.x'): -1.0}}}),
        ],
    )
    return System(components=[Element('tank', states={'x': 5.0}), jump], solver=solver)


def test_simulate_returns_the_trajectory_through_a_horizon():
    """Test that simulating a system returns its trajectory through the end time of a horizon."""
    system = System(components=[Element('tank', states={'x': 1.0}), _decay()]).prepare()
    trajectory = system.simulate(horizon=1.0)
    assert isinstance(trajectory, TrajectoryResult)
    assert trajectory.times[-1] == pytest.approx(1.0)
    assert trajectory.get_values('tank.x')[-1] == pytest.approx(np.exp(-1.0), rel=1e-3)


def test_simulate_reads_the_settings_of_the_system():
    """Test that the start values and the observables come from the system, and the frames from the horizon."""
    trajectory = DecaySystem(k=0.5).prepare().simulate(horizon=np.arange(5) * 0.5)
    assert trajectory.times.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert trajectory.get_values('tank.x')[0] == 4.0
    assert trajectory.get_values('tank.double')[-1] == pytest.approx(8.0 * np.exp(-1.0), rel=1e-3)
    assert DecaySystem().prepare({'tank.x': 1.0}).simulate(horizon=1.0).get_values('tank.x')[0] == 1.0


def test_simulate_takes_frame_times_and_observers():
    """Test that given frame times are the frames of the run, and that observers receive every frame."""
    recorder = RecorderObserver()
    trajectory = DecaySystem().prepare().simulate(np.arange(3.0), observers=[recorder])
    assert trajectory.times.tolist() == [0.0, 1.0, 2.0]
    assert recorder.trajectory_.times.tolist() == [0.0, 1.0, 2.0]


def test_simulate_requires_a_horizon():
    """Test that a system that is not static needs a horizon."""
    system = System(components=[Element('tank', states={'x': 1.0}), _decay()]).prepare()
    with pytest.raises(ValidationError, match=r'runs to the horizon of the call\. Pass one to `simulate`'):
        system.simulate()


@pytest.mark.extra('learning')
def test_prepare_rejects_a_backend_of_other_spaces():
    """Test that a backend that does not support the space of a system is rejected, naming the space."""
    cells = Element('cells', states={'x': 1.0}, space=LatticeSpace((3,)))
    system = System(components=[cells, _decay(target='cells')], backend=JaxBackend())
    with pytest.raises(TagError, match='The backend JaxBackend does not fit the space lattice'):
        system.prepare()


def test_simulate_runs_a_solver_that_supports_the_tags():
    """Test that a jump system runs with a jump solver."""
    trajectory = _jump_system(GillespieSolver()).set_params(random_state=0).prepare().simulate(horizon=100.0)
    assert trajectory.get_values('tank.x')[-1] == 0.0


def test_tags_choose_the_default_solver_by_their_form():
    """Test that the form in the tags chooses the default solver, with fractional noise and objectives refining it."""
    static = Tags('system', system_tags=SystemTags(form='static solution', laws=frozenset({'constraint'})))
    sampling = Tags('system', system_tags=SystemTags(form='Monte Carlo sampling'))
    fractional = Tags(
        'system',
        system_tags=SystemTags(form='stochastic differential equations', noise=frozenset({'fractional'})),
    )
    assert isinstance(Simulation._get_default_solver(static), RootSolver)
    assert isinstance(Simulation._get_default_solver(sampling), LatticeSolver)
    assert isinstance(Simulation._get_default_solver(fractional), FractionalEulerMaruyamaSolver)


def test_simulate_reads_the_tuned_invariants_and_default_data():
    """Test that the default drive data hold the level, which the tuned invariant checks."""
    system = LeakySystem().prepare()
    leaking = {'leak.k': ([0.0], [1.0])}
    assert system.simulate(horizon=np.arange(5) * 0.5).get_values('tank.x').tolist() == [1.0] * 5
    with pytest.raises(ConservationError, match=r'invariant tank\.level'):
        system.simulate(horizon=np.arange(5) * 0.5, data=leaking)
    assert (
        system.set_params(invariants={})
        .prepare()
        .simulate(horizon=np.arange(5) * 0.5, data=leaking)
        .get_values('tank.x')[-1]
        < 1.0
    )


@pytest.mark.extra('learning')
def test_prepare_rejects_a_tuned_backend_of_other_spaces():
    """Test that a backend of a ready-made system that does not support its space is rejected, naming the space."""

    class CellsSystem(BaseSystem):
        """System of decaying cells on a lattice."""

        def _build_system(self) -> System:
            """Return the system of the cells."""
            cells = Element('cells', states={'x': 1.0}, space=LatticeSpace((3,)))
            return System(self.label, components=[cells, _decay(target='cells')])

    with pytest.raises(TagError, match='The backend JaxBackend does not fit the space lattice'):
        CellsSystem(backend=JaxBackend()).prepare()


def test_simulate_runs_nested_systems_as_partitions():
    """Test that a system of nested systems runs, with co-simulation chosen from its tags."""
    left = System('left', components=[Element('tank', states={'x': 1.0}), _decay()])
    trajectory = System(components=[left]).prepare().simulate(horizon=1.0)
    assert trajectory.get_values('left/tank.x')[-1] == pytest.approx(np.exp(-1.0), rel=1e-3)


def _kicked(deviation: float, label: str = 'walker') -> System:
    """Return a system of one element whose state takes a normal kick of a deviation at every step."""
    kick = Interaction(
        'kick',
        roles={'target': label},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{label}.x'),
                update=s.get_value(f'{label}.x')
                + draw(f'{label}_kick', 'norm', loc=0, scale=s.get_value(f'{label}.s')),
            ),
        ],
    )
    return System(components=[Element(label, states={'x': 0.0}, constants={'s': deviation}), kick]).prepare()


def test_simulate_records_the_draws_of_a_law():
    """Test that a noisy map run with `record_draws=True` holds 100 kicks, each with its scale."""
    trajectory = _kicked(0.5).set_params(random_state=0).prepare().simulate(100, record_draws=True)
    record = trajectory.draws.draws['kick.walker_kick']
    assert record.values.size == 100
    assert record.steps.tolist() == list(range(1, 101))
    assert np.all(record.arguments['scale'] == 0.5)
    np.testing.assert_allclose(np.cumsum(record.values), trajectory.get_values('walker.x')[1:])
    assert trajectory.log_probability == pytest.approx(stats.norm.logpdf(record.values, 0, 0.5).sum())


def test_simulate_without_recording_holds_no_draws():
    """Test that a run that neither records nor replays holds no draws."""
    trajectory = _kicked(0.5).set_params(random_state=0).prepare().simulate(horizon=3)
    assert trajectory.draws is None
    assert trajectory.log_probability is None


def test_replay_forces_the_recorded_draws_and_scores_them():
    """Test that a replay keeps the recorded states and scores the draws under its own constants."""
    recorded = _kicked(0.5).set_params(random_state=0).prepare().simulate(50, record_draws=True)
    same = _kicked(0.5).set_params(random_state=0).prepare().simulate(50, replay=recorded)
    other = _kicked(1.0).set_params(random_state=7).prepare().simulate(50, replay=recorded)
    values = recorded.draws.draws['kick.walker_kick'].values
    np.testing.assert_allclose(same.get_values('walker.x'), recorded.get_values('walker.x'))
    np.testing.assert_allclose(other.get_values('walker.x'), recorded.get_values('walker.x'))
    assert same.log_probability == pytest.approx(recorded.log_probability)
    assert other.log_probability == pytest.approx(stats.norm.logpdf(values, 0, 1.0).sum())


def test_replay_rejects_a_system_whose_draws_have_other_names():
    """Test that a replay names the draws the system makes and the trajectory lacks."""
    recorded = _kicked(0.5).set_params(random_state=0).prepare().simulate(5, record_draws=True)
    with pytest.raises(ValidationError, match=r"draws 'kick\.hopper_kick', which the replayed trajectory lacks"):
        _kicked(0.5, label='hopper').set_params(random_state=0).prepare().simulate(5, replay=recorded)


def test_replay_needs_a_trajectory_with_draws():
    """Test that replaying a trajectory recorded without its draws raises a named error."""
    recorded = _kicked(0.5).set_params(random_state=0).prepare().simulate(horizon=5)
    with pytest.raises(ValidationError, match='holds no draws'):
        _kicked(0.5).set_params(random_state=0).prepare().simulate(5, replay=recorded)


def test_run_problem_starts_at_the_start_time_with_start_values_and_drive_data():
    """Test that a run starts at its start time from the given values, with the drive data set from their time."""
    system = LeakySystem().prepare().system_
    trajectory = run_problem(
        system._composite,
        None,
        horizon=[3.0, 4.0],
        start_time=2.0,
        initial_state={'tank.x': 2.0},
        drive={'leak.k': ([2.0], [0.0])},
    )
    assert trajectory.times.tolist() == [2.0, 3.0, 4.0]
    assert trajectory.get_values('tank.x').tolist() == [2.0, 2.0, 2.0]
