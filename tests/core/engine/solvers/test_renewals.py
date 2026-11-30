"""Test the renewal stepper and the renewals of fixed-step steppers."""

import dataclasses
import itertools

import numpy as np
import pytest
import rerun as rr

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import JumpLaw, RateLaw
from skcomplex.core.components.laws.utils import draw, reduction
from skcomplex.core.engine.problems._renewal_kernel import _RenewalRecord
from skcomplex.core.engine.solvers import RenewalSolver, RungeKuttaSolver, ScipyODESolver, Step
from skcomplex.core.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.enums import FormKind
from skcomplex.core.errors import SolverError
from skcomplex.core.systems import System


def _counter_laws(s):
    """Return the renewals that count up."""
    n = s.target.n
    return [JumpLaw(waiting=draw('wait', 'expon'), reset={n: n + 1}, label='ticks')]


def _resetting_laws(s):
    """Return the renewals that reset the value to a normal draw."""
    return [JumpLaw(waiting=draw('wait', 'expon'), reset={s.target.x: draw('value', 'norm', loc=2, scale=3)})]


def _kicked_laws(s):
    """Return the renewals that kick two values by one draw in opposite directions."""
    a, b = s.target.a, s.target.b
    return [
        JumpLaw(
            waiting=draw('wait', 'expon'),
            reset={a: draw('kick', 'norm', loc=0, scale=1), b: -draw('kick', 'norm', loc=0, scale=1)},
        ),
    ]


def _waiting_laws(s):
    """Return the renewals that count up after Pareto waits."""
    n = s.target.n
    return [JumpLaw(waiting=draw('wait', 'pareto', b=s.target.alpha), reset={n: n + 1})]


def _flier_laws(s):
    """Return the flight at the velocity and the renewals that draw a new sign of the velocity."""
    x, v = s.target.x, s.target.v
    return [
        RateLaw(x.diff(s.t), v),
        JumpLaw(
            waiting=draw('flight', 'pareto', b=1.5, scale=0.5),
            reset={v: 2 * draw('sign', 'bernoulli', p=0.5) - 1},
        ),
    ]


def _following_laws(s):
    """Return the pull towards the mean and the renewals that jump by a normal draw."""
    x = s.target.x
    return [
        RateLaw(x.diff(s.t), reduction(x, kind='mean') - x + 1),
        JumpLaw(waiting=draw('wait', 'expon'), reset={x: x + draw('jump', 'norm')}),
    ]


LAWS = {
    'c': (_counter_laws, {'n': 0.0}),
    'r': (_resetting_laws, {'x': 0.0}),
    'k': (_kicked_laws, {'a': 0.0, 'b': 0.0}),
    'w': (_waiting_laws, {'n': 0.0, 'alpha': 0.5}),
    'flier': (_flier_laws, {'x': 0.0, 'v': 1.0}),
    'following': (_following_laws, {'x': 0.0}),
}


def _system(kind, size=None, label=None, solver='auto'):
    """Return an element, or a group of a size, with the laws of a kind, labelled `f` or the kind."""
    laws, values = LAWS[kind]
    label = label or kind
    renewal = Interaction('renewal', roles={'target': label}, laws=laws)
    return System(elements=[Element(label, values=values, size=size)], interactions=[renewal], solver=solver)


def _trajectory(system, until, dt, **settings):
    """Return the trajectory of a system run with a seed."""
    return system.set_params(random_state=0).prepare().simulate(until=until, dt=dt, **settings)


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
        _system('r', 1000),
        100,
        100,
    )
    values = np.concatenate([record.after[:, 0] for record in trajectory.events])
    assert values.size > 99000
    assert abs(values.mean() - 2) < 0.05
    assert abs(values.std() - 3) < 0.05


def test_renewal_stepper_shares_a_draw_within_a_renewal():
    """Test that two uses of one draw name in a reset read the same value at every renewal."""
    trajectory = _trajectory(_system('k', 20), 50, 1)
    after = np.concatenate([record.after for record in trajectory.events])
    assert after.shape[0] > 500
    assert np.all(after[:, 0] + after[:, 1] == 0)


def test_renewal_stepper_reproduces_runs_with_one_seed():
    """Test that two runs with random state 0 give equal trajectories and records."""
    first = _trajectory(_system('k', 20), 20, 1)
    second = _trajectory(_system('k', 20), 20, 1)
    assert np.array_equal(first.states, second.states)
    assert all(np.array_equal(a.times, b.times) for a, b in zip(first.events, second.events, strict=True))


def test_renewal_stepper_counts_exponential_renewals():
    """Test that exponential waits of mean 1 give 1000 renewals by time 1000 within 2 standard errors over 100 runs."""
    problem = _system('c').prepare()._problem
    step = Step(0.0, problem.initial_state, problem.initial_parameters, 1000.0)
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


def test_renewal_stepper_counts_power_law_renewals():
    """Test that Pareto waits of tail exponent 0.5 for 10000 members give a mean count growing as t^0.5."""
    trajectory = _trajectory(
        _system('w', 10000),
        10000,
        100,
    )
    times, counts = trajectory.times[10:], trajectory.get_values('w.n')[10:].mean(axis=1)
    assert np.polyfit(np.log(times), np.log(counts), 1)[0] == pytest.approx(0.5, abs=0.05)


def test_renewal_stepper_holds_states_between_renewals():
    """Test that every frame holds the states the last renewal at or before its time set."""
    trajectory = _trajectory(_system('c'), 20, 0.1)
    times = np.concatenate([record.times for record in trajectory.events])
    expected = np.searchsorted(times, trajectory.times, side='right')
    assert np.array_equal(trajectory.get_values('c.n'), expected)


def test_renewal_stepper_exposes_the_renewal_count_observable():
    """Test that the observable of a renewal law counts the renewals recorded up to every frame."""
    trajectory = _trajectory(_system('c', 5), 10, 0.5)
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
    _system('c', 5).set_params(random_state=0).prepare().simulate(until=5, dt=1, observers=[observer])
    assert logged.count(('ticks.renewals', 'Scalars')) == 6
    assert ('renewals/ticks', 'TextLog') in logged


@pytest.mark.parametrize('kind', ['flier', 'following'])
def test_rk4_renews_members_on_their_own_clocks(kind):
    """Test that members renew at their own times, with independent and interacting members."""
    trajectory = _trajectory(_system(kind, 1000, 'f', RungeKuttaSolver(dt=0.1)), 10, 1)
    clocks = [tuple(_member_times(trajectory, 'renewal', member)) for member in range(1000)]
    renewing = [clock for clock in clocks if clock]
    assert len(renewing) > 950
    assert len(set(renewing)) == len(renewing)


def test_rk4_moves_ballistically_between_renewals():
    """Test that the position at every renewal is the previous one plus the velocity times the waiting time."""
    trajectory = _trajectory(_system('flier', 50, 'f', RungeKuttaSolver(dt=0.25)), 50, 1)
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
    record = _trajectory(_system('flier', 3, 'f', RungeKuttaSolver(dt=0.5)), 5, 5).events[0]
    assert isinstance(record, _RenewalRecord)
    assert record.states == ('f.x', 'f.v')
    assert record.before.shape == record.after.shape == (record.members.size, 2)


def test_stepper_rejects_renewals_it_does_not_fire():
    """Test that a stepper without renewals names the steppers that fire them."""
    problem = _system('flier', label='f', solver=RungeKuttaSolver()).prepare()._problem
    with pytest.raises(SolverError, match=r'ScipyODESolver does not fire renewal laws. Use RungeKuttaSolver'):
        ScipyODESolver().prepare(dataclasses.replace(problem, random_state=0))


def test_renewal_stepper_solves_the_renewal_form():
    """Test that the renewal stepper is the default solver of the renewal form."""
    trajectory = _system('c').set_params(random_state=0).prepare().simulate(until=1)
    assert trajectory.problem.form == FormKind.RENEWAL
    assert DEFAULT_SOLVERS[FormKind.RENEWAL] is RenewalSolver
