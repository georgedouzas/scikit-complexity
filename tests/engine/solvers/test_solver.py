"""Test the `Solver` class."""

import dataclasses
import itertools
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import rerun as rr

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import draw, reduction
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.problems._renewal_kernel import _RenewalRecord
from skcomplex.engine.problems._steps import step_count
from skcomplex.engine.solvers import (
    GillespieSolver,
    GradientFlowSolver,
    IterationSolver,
    MetropolisSolver,
    MinimizeSolver,
    RenewalSolver,
    RungeKuttaSolver,
    ScipyODESolver,
    SDESolver,
    Solver,
    SymplecticSolver,
)
from skcomplex.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.engine.viz import RerunObserver
from skcomplex.enums import FormKind
from skcomplex.errors import SolverError, TagError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role, Step

from ...conftest import _exponential_growth_laws


def _cobweb_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next price `(a - c - d * price) / b`, at which demand buys the supply of the last price."""
    return [
        DynamicLaw(
            target=s.get_value('m.price'),
            update=(s.get_value('a') - s.get_value('c') - s.get_value('d') * s.get_value('m.price')) / s.get_value('b'),
        ),
    ]


def _growth_problem():
    """Return the compiled problem of exponential growth."""
    system = System(
        components=[
            Element('a', states={'x': 1.0}),
            Interaction('g', constants={'r': 1.0}, laws=partial(_exponential_growth_laws, 'a')),
        ],
    )
    return system.prepare()._problem


def test_stepper_wrong_form_raises_error():
    """Test that a stepper refuses a problem of another form."""
    with pytest.raises(TagError, match='GillespieSolver does not fit the form ordinary differential equations'):
        GillespieSolver().prepare(dataclasses.replace(_growth_problem(), random_state=0))


@pytest.mark.parametrize(
    ('t', 'until', 'dt', 'count'),
    [(0.1, 0.4, 0.1, 3), (0.0, 1.0, 0.3, 4), (0.0, 1e-20, 0.1, 1), (0.0, 1.0, 1.0, 1), (0.0, 1.0 + 1e-12, 0.1, 10)],
)
def test_step_count_rounds_up_beyond_rounding(t, until, dt, count):
    """Test that the step count rounds up, takes at least one step, and ignores a span just above whole steps."""
    assert step_count(t, until, dt) == count


def _bead_laws(s):
    """Return the laws of the beads, `x' = v` and `v' = -x^3`."""
    x, v = s.get_value('beads.x'), s.get_value('beads.v')
    return [
        DynamicLaw(target=s.get_value('beads.x', order=1), rate=v),
        DynamicLaw(target=s.get_value('beads.v', order=1), rate=-(x**3)),
    ]


def _walker_laws(s):
    """Return the laws of the walkers, a cubic drift and a multiplicative noise."""
    x = s.get_value('walkers.x')
    return [DynamicLaw(target=s.get_value('walkers.x', order=1), rate=-(x**3)), DynamicLaw(target=x, noise=0.5 * x)]


def _system(kind, backend):
    """Return a nonlinear system of the oscillator, noise, or map kind on a backend."""
    start = [1.0, 0.5, -0.2]
    if kind == 'ode':
        beads = Element('beads', states={'x': start, 'v': [0.0, 0.0, 0.0]}, constants={'n_members': 3})
        motion = Interaction('motion', laws=_bead_laws)
        return System(components=[beads, motion], backend=backend)
    if kind == 'sde':
        walkers = Element('walkers', states={'x': start}, constants={'n_members': 3})
        motion = Interaction('motion', laws=_walker_laws)
        return System(components=[walkers, motion], backend=backend)
    return System(
        components=[
            Element('m', states={'price': 1.0}),
            Interaction('c', constants={'a': 10, 'b': 2, 'c': 1, 'd': 1}, laws=_cobweb_laws),
        ],
        backend=backend,
    )


@pytest.mark.parametrize(
    ('stepper', 'kind'),
    [
        (RungeKuttaSolver(dt=0.1), 'ode'),
        (SymplecticSolver(dt=0.1), 'ode'),
        (SDESolver(dt=0.1), 'sde'),
        (SDESolver(method='milstein', dt=0.1), 'sde'),
        (SDESolver(method='heun', dt=0.1), 'sde'),
        (IterationSolver(), 'map'),
    ],
)
def test_fixed_step_steppers_agree_on_both_backends(stepper, kind):
    """Test that every fixed-step stepper takes the same steps and draws on the NumPy and Numba backends."""
    states, generators = [], []
    for backend in (NumpyBackend(), NumbaBackend()):
        problem = _system(kind, backend).prepare()._problem
        rng = np.random.default_rng(0)
        stepper.prepare(dataclasses.replace(problem, random_state=rng))
        states.append(stepper.apply(Step(0.1, problem.initial_state, problem.initial_constants, 3.4)).state_)
        generators.append(rng.bit_generator.state)
    np.testing.assert_allclose(states[0], states[1], rtol=1e-12)
    assert generators[0] == generators[1]


class Well(Interaction):
    """Interaction whose objective is a quadratic well around a centre."""

    def __init__(self, label: str, *, target: Role = 'ball', centre: float = 2.0) -> None:
        super().__init__(label)
        self.target = target
        self.centre = centre

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the well as the objective."""
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_: list[BaseTerm] = [StaticLaw(objective=(x - context.get_value('centre')) ** 2, over=x)]


@pytest.mark.parametrize('solver', [MinimizeSolver, GradientFlowSolver, MetropolisSolver])
def test_objective_solvers_read_the_objective_and_its_gradient(solver):
    """Test that every objective solver gives the value and the gradient of the objective at a state."""
    assert issubclass(solver, Solver)
    system = System(components=[Element('ball', states={'x': 0.0}), Well('well')], solver=solver())
    prepared = system.prepare().solver_
    prepared.prepare(system._problem)
    value, gradient = prepared._get_objective_function(system._problem)(
        np.array([0.0]),
        system._problem.initial_constants,
    )
    assert (value, gradient.tolist()) == (pytest.approx(4.0), [pytest.approx(-4.0)])


def _counter_laws(label, s):
    """Return the renewals that count up."""
    n = s.get_value(f'{label}.n')
    return [DynamicLaw(jumps={'ticks': {'waiting': draw('wait', 'expon'), 'reset': {n: n + 1}}})]


def _resetting_laws(label, s):
    """Return the renewals that reset the value to a normal draw."""
    return [
        DynamicLaw(
            jumps={
                'jump': {
                    'waiting': draw('wait', 'expon'),
                    'reset': {s.get_value(f'{label}.x'): draw('value', 'norm', loc=2, scale=3)},
                },
            },
        ),
    ]


def _kicked_laws(label, s):
    """Return the renewals that kick two values by one draw in opposite directions."""
    a, b = s.get_value(f'{label}.a'), s.get_value(f'{label}.b')
    return [
        DynamicLaw(
            jumps={
                'jump': {
                    'waiting': draw('wait', 'expon'),
                    'reset': {a: draw('kick', 'norm', loc=0, scale=1), b: -draw('kick', 'norm', loc=0, scale=1)},
                },
            },
        ),
    ]


def _waiting_laws(label, s):
    """Return the renewals that count up after Pareto waits."""
    n = s.get_value(f'{label}.n')
    return [
        DynamicLaw(
            jumps={'jump': {'waiting': draw('wait', 'pareto', b=s.get_value(f'{label}.alpha')), 'reset': {n: n + 1}}},
        ),
    ]


def _flier_laws(label, s):
    """Return the flight at the velocity and the renewals that draw a new sign of the velocity."""
    v = s.get_value(f'{label}.v')
    return [
        DynamicLaw(target=s.get_value(f'{label}.x', order=1), rate=v),
        DynamicLaw(
            jumps={
                'jump': {
                    'waiting': draw('flight', 'pareto', b=1.5, scale=0.5),
                    'reset': {v: 2 * draw('sign', 'bernoulli', p=0.5) - 1},
                },
            },
        ),
    ]


def _following_laws(label, s):
    """Return the pull towards the mean and the renewals that jump by a normal draw."""
    x = s.get_value(f'{label}.x')
    return [
        DynamicLaw(target=s.get_value(f'{label}.x', order=1), rate=reduction(x, kind='mean') - x + 1),
        DynamicLaw(jumps={'jump': {'waiting': draw('wait', 'expon'), 'reset': {x: x + draw('jump', 'norm')}}}),
    ]


LAWS = {
    'c': (_counter_laws, {'n': 0.0}),
    'r': (_resetting_laws, {'x': 0.0}),
    'k': (_kicked_laws, {'a': 0.0, 'b': 0.0}),
    'w': (_waiting_laws, {'n': 0.0, 'alpha': 0.5}),
    'flier': (_flier_laws, {'x': 0.0, 'v': 1.0}),
    'following': (_following_laws, {'x': 0.0}),
}


def _renewal_system(kind, size=None, label=None, solver='auto'):
    """Return an element, or a group of a size, with the laws of a kind, labelled `f` or the kind."""
    laws, values = LAWS[kind]
    label = label or kind
    renewal = Interaction('renewal', laws=partial(laws, label))
    return System(components=[Element(label, states=values, constants={'n_members': size}), renewal], solver=solver)


def _trajectory(system, until, dt, **settings):
    """Return the trajectory of a system run with a seed."""
    return system.set_params(random_state=0).prepare().simulate(**settings, horizon=np.arange(0.0, until + dt / 2, dt))


def _member_times(trajectory, label, member):
    """Return the renewal times of one member of a renewal law."""
    return np.asarray(
        [
            time
            for record in trajectory.events
            if record.label == label
            for time, renewing in zip(record.times, record.members, strict=True)
            if renewing == member
        ],
    )


def test_renewal_stepper_draws_reset_values_from_scipy():
    """Test that 100000 reset values of a SciPy normal draw have mean 2 and scale 3."""
    trajectory = _trajectory(
        _renewal_system('r', 1000),
        100,
        100,
    )
    values = np.concatenate([record.after[:, 0] for record in trajectory.events])
    assert values.size > 99000
    assert abs(values.mean() - 2) < 0.05
    assert abs(values.std() - 3) < 0.05


def test_renewal_stepper_shares_a_draw_within_a_renewal():
    """Test that two uses of one draw name in a reset read the same value at every renewal."""
    trajectory = _trajectory(_renewal_system('k', 20), 50, 1)
    after = np.concatenate([record.after for record in trajectory.events])
    assert after.shape[0] > 500
    assert np.all(after[:, 0] + after[:, 1] == 0)


def test_renewal_stepper_reproduces_runs_with_one_seed():
    """Test that two runs with random state 0 give equal trajectories and records."""
    first = _trajectory(_renewal_system('k', 20), 20, 1)
    second = _trajectory(_renewal_system('k', 20), 20, 1)
    assert np.array_equal(first.states, second.states)
    assert all(np.array_equal(a.times, b.times) for a, b in zip(first.events, second.events, strict=True))


@pytest.mark.slow
def test_renewal_stepper_counts_exponential_renewals():
    """Test that exponential waits of mean 1 give 1000 renewals by time 1000 within 2 standard errors over 100 runs."""
    problem = _renewal_system('c').prepare()._problem
    step = Step(0.0, problem.initial_state, problem.initial_constants, 1000.0)
    counts = [
        float(
            problem.states.read(
                RenewalSolver().prepare(dataclasses.replace(problem, random_state=seed, until=1000)).apply(step).state_,
                'c.n',
            ),
        )
        for seed in range(100)
    ]
    assert abs(np.mean(counts) - 1000) < 2 * np.std(counts) / np.sqrt(len(counts))


@pytest.mark.slow
def test_renewal_stepper_counts_power_law_renewals():
    """Test that Pareto waits of tail exponent 0.5 for 10000 members give a mean count growing as t^0.5."""
    trajectory = _trajectory(
        _renewal_system('w', 10000),
        10000,
        100,
    )
    times, counts = trajectory.times[10:], trajectory.get_values('w.n')[10:].mean(axis=1)
    assert np.polyfit(np.log(times), np.log(counts), 1)[0] == pytest.approx(0.5, abs=0.05)


def test_renewal_stepper_holds_states_between_renewals():
    """Test that every frame holds the states the last renewal at or before its time set."""
    trajectory = _trajectory(_renewal_system('c'), 20, 0.1)
    times = np.concatenate([record.times for record in trajectory.events])
    expected = np.searchsorted(times, trajectory.times, side='right')
    assert np.array_equal(trajectory.get_values('c.n'), expected)


def test_renewal_stepper_exposes_the_renewal_count_observable():
    """Test that the observable of a renewal law counts the renewals recorded up to every frame."""
    trajectory = _trajectory(_renewal_system('c', 5), 10, 0.5)
    times = np.concatenate([record.times for record in trajectory.events])
    assert np.array_equal(
        trajectory.get_values('ticks.renewals'),
        np.searchsorted(np.sort(times), trajectory.times, 'right'),
    )


def test_renewal_stepper_streams_renewals_to_rerun(monkeypatch, tmp_path):
    """Test that a recording logs the renewal count observable and a text entry for the renewals of every frame."""
    logged = []
    original = rr.RecordingStream.log

    def log(self, path, *args, **kwargs):
        logged.append((path, type(args[0]).__name__))
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    observer = RerunObserver('renewals', save_path=tmp_path / 'run.rrd')
    _renewal_system('c', 5).set_params(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(6.0))
    assert logged.count(('ticks.renewals', 'Scalars')) == 6
    assert ('renewals/ticks', 'TextLog') in logged


@pytest.mark.slow
@pytest.mark.parametrize('kind', ['flier', 'following'])
def test_rk4_renews_members_on_their_own_clocks(kind):
    """Test that members renew at their own times, with independent and interacting members."""
    trajectory = _trajectory(_renewal_system(kind, 1000, 'f', RungeKuttaSolver(dt=0.1)), 10, 1)
    clocks = [tuple(_member_times(trajectory, 'renewal', member)) for member in range(1000)]
    renewing = [clock for clock in clocks if clock]
    assert len(renewing) > 950
    assert len(set(renewing)) == len(renewing)


def test_rk4_moves_ballistically_between_renewals():
    """Test that the position at every renewal is the previous one plus the velocity times the waiting time."""
    trajectory = _trajectory(_renewal_system('flier', 50, 'f', RungeKuttaSolver(dt=0.25)), 50, 1)
    for member in range(50):
        rows = [
            (time, before, after)
            for record in trajectory.events
            for time, renewing, before, after in zip(
                record.times,
                record.members,
                record.before,
                record.after,
                strict=True,
            )
            if renewing == member
        ]
        for (start, _, earlier), (end, later, _) in itertools.pairwise(rows):
            assert abs(later[0] - (earlier[0] + earlier[1] * (end - start))) < 1e-12


def test_renewal_records_name_their_states():
    """Test that a renewal record holds the time, the member, and the member's states before and after it."""
    record = _trajectory(_renewal_system('flier', 3, 'f', RungeKuttaSolver(dt=0.5)), 5, 5).events[0]
    assert isinstance(record, _RenewalRecord)
    assert record.states == ('f.x', 'f.v')
    assert record.before.shape == record.after.shape == (record.members.size, 2)


def test_stepper_rejects_renewals_it_does_not_fire():
    """Test that a stepper without renewals names the steppers that fire them."""
    problem = _renewal_system('flier', label='f', solver=RungeKuttaSolver()).prepare()._problem
    with pytest.raises(SolverError, match=r'ScipyODESolver does not fire renewal laws. Use RungeKuttaSolver'):
        ScipyODESolver().prepare(dataclasses.replace(problem, random_state=0))


def test_renewal_stepper_solves_the_renewal_form():
    """Test that the renewal stepper is the default solver of the renewal form."""
    trajectory = _renewal_system('c').set_params(random_state=0).prepare().simulate(horizon=1)
    assert trajectory.problem.form == FormKind.RENEWAL
    assert DEFAULT_SOLVERS[FormKind.RENEWAL] is RenewalSolver
