"""Test the iteration of discrete maps."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import reduction, where
from skcomplex.engine.solvers import IterationSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Step


def _get_total(s: SimpleNamespace) -> list[object]:
    """Return the update of every counter to the total of the group, labelled `total`."""
    return [DynamicLaw(target=s.get_value('c.x'), update=reduction(s.get_value('c.x')), label='total')]


def _get_ordered_total(s: SimpleNamespace) -> list[object]:
    """Return the update to the total of the group, labelled `total`, with the members in the order of their index."""
    return [
        DynamicLaw(
            target=s.get_value('c.x'),
            update=reduction(s.get_value('c.x')),
            update_params={'order': 0},
            label='total',
        ),
    ]


def _get_count_and_copy(s: SimpleNamespace) -> list[object]:
    """Return a count and its copy, labelled `count` and `copy`."""
    count, copy = s.get_value('c.count'), s.get_value('c.copy')
    return [
        DynamicLaw(target=count, update=count + 1, label='count'),
        DynamicLaw(target=copy, update=count, label='copy'),
    ]


def _get_settings_system(
    laws: object,
    values: dict[str, object],
    solver: IterationSolver,
    size: int | None = None,
) -> System:
    """Return a system of one element or group and one interaction, run by a solver."""
    element = Element('c', states=values, constants={'n_members': size})
    return System(components=[element, Interaction('i', laws=laws)], solver=solver)


def _cobweb_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next price `(a - c - d * price) / b`, at which demand buys the supply of the last price."""
    return [
        DynamicLaw(
            target=s.get_value('m.price'),
            update=(s.get_value('a') - s.get_value('c') - s.get_value('d') * s.get_value('m.price')) / s.get_value('b'),
        ),
    ]


def test_iteration_applies_one_step_per_unit_time():
    """Test that the discrete stepper applies the map once per integer step."""
    system = System(
        components=[
            Element('m', states={'price': 1.0}),
            Interaction('c', constants={'a': 10, 'b': 2, 'c': 1, 'd': 1}, laws=_cobweb_laws),
        ],
    )
    problem = system.prepare()._problem
    stepper = IterationSolver()
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    assert stepper.apply(Step(0.0, problem.initial_state, problem.initial_constants, 2.0)).state_.tolist() == [2.5]


def _runs(activity):
    """Return the system of one counter whose update law has an activity that follows a given series."""

    def laws(s):
        """Return the count of steps, active by the series at every count."""
        n = s.get_value('counter.n')
        level = sum(where(n == step, value, 0) for step, value in enumerate(activity))
        return [DynamicLaw(target=n, update=n + 1, update_params={'activity': level}, label='burst')]

    rule = Interaction('count', laws=laws)
    return System(components=[Element('counter', states={'n': 0.0}), rule])


def test_iteration_records_the_runs_of_activity_of_one_member():
    """Test that the activity `0, 2, 3, 0, 1, 0` of a member of no space gives two events of sizes 5 and 1."""
    trajectory = _runs([0, 2, 3, 0, 1, 0]).prepare().simulate(horizon=np.arange(6.0))
    assert [(event.label, event.time) for event in trajectory.events] == [('burst', 1.0), ('burst', 4.0)]
    assert [(event.size, event.duration, event.profile) for event in trajectory.events] == [
        (5, 2, (2, 3)),
        (1, 1, (1,)),
    ]


def test_iteration_leaves_out_an_unfinished_event():
    """Test that an event still active at the end of a run is not recorded."""
    assert not _runs([0, 2, 3, 0, 1, 0]).prepare().simulate(horizon=np.arange(3.0)).events


@pytest.mark.parametrize(
    ('laws', 'settings', 'expected'),
    [
        (_get_total, {}, [3.0, 3.0, 3.0]),
        (_get_ordered_total, {'schedules': {'total': 'sequential'}}, [3.0, 5.0, 9.0]),
    ],
)
def test_iteration_schedules_laws_by_label(laws: object, settings: dict[str, object], expected: list[float]) -> None:
    """Test that a schedule the solver gives the label of a law orders its members."""
    system = _get_settings_system(laws, {'x': [1.0, 1.0, 1.0]}, IterationSolver(**settings), size=3)
    assert system.prepare().simulate(horizon=1).get_values('c.x')[-1].tolist() == expected


def test_iteration_runs_laws_in_the_phases_that_name_them() -> None:
    """Test that a phase that names the labels of laws runs them after the phases before it."""
    solver = IterationSolver(phases={'count': {'laws': ['count']}, 'copy': {'laws': ['copy']}})
    trajectory = _get_settings_system(_get_count_and_copy, {'count': 0.0, 'copy': 0.0}, solver).prepare().simulate(2)
    assert trajectory.get_values('c.copy').tolist() == [0.0, 1.0, 2.0]


def test_iteration_settings_of_an_unknown_label_are_an_issue() -> None:
    """Test that settings of a label no law has are the issue `law-unknown`, which lists the labels."""
    solver = IterationSolver(schedules={'walk': 'sequential'})
    system = _get_settings_system(_get_total, {'x': [1.0, 2.0]}, solver, size=2)
    with pytest.raises(ValidationError, match=r"law 'walk'.*\['total'\].*\[law-unknown\]"):
        system.prepare()


def test_iteration_settings_must_be_keyed_by_label() -> None:
    """Test that settings that are no dict keyed by label raise an error naming the param."""
    with pytest.raises(ValidationError, match='schedules of IterationSolver'):
        _get_settings_system(_get_total, {'x': [1.0]}, IterationSolver(schedules=['total']), size=1).prepare()
