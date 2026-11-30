"""Test the `_base` module of `skcomplex.core.engine.solvers`."""

import dataclasses
import inspect

import numpy as np
import pytest
from sage.all__sagemath_symbolics import RR

from skcomplex.core import SolverTags, Tags
from skcomplex.core.components import Entry
from skcomplex.core.engine import solvers
from skcomplex.core.engine._utils import symbol
from skcomplex.core.engine.problems import BaseProblem, Layout
from skcomplex.core.engine.solvers import (
    AgentView,
    BaseSolver,
    FractionalSolver,
    GillespieSolver,
    LatticeSolver,
    OptimalControlSolver,
    RungeKuttaSolver,
    ScipyODESolver,
    SDESolver,
    Solver,
    SplitSolver,
    Step,
    SystemView,
)
from skcomplex.core.enums import FormKind, OrderKind
from skcomplex.core.errors import SkcomplexError, ValidationError

SOLVERS = [
    item
    for item in vars(solvers).values()
    if inspect.isclass(item)
    and issubclass(item, BaseSolver)
    and not inspect.isabstract(item)
    and item not in {BaseSolver, Solver}
]
VIEWS = {AgentView, SystemView}


def test_get_tags_of_a_solver_without_tags_raises():
    """Test that a solver that states no tags raises, since the base cannot know what it runs."""

    class BlankSolver(BaseSolver[BaseProblem]):
        """Solver that states nothing."""

    with pytest.raises(NotImplementedError):
        BlankSolver().get_tags()


class _DoublingSolver(BaseSolver[BaseProblem]):
    """Solver that doubles the state once per unit of time and counts its releases."""

    def _get_tags(self):
        """Return the tags of a solver of discrete maps."""
        return Tags('solver', solver_tags=SolverTags(FormKind.DISCRETE))

    def _prepare(self, context):
        """Fit the base and start with no release."""
        super()._prepare(context)
        self.releases_ = 0

    def _advance(self, t, x, p, until):
        """Return the state doubled once per unit of time."""
        return x * 2.0 ** (until - t)

    def _release(self):
        """Count the release."""
        self.releases_ += 1


def _discrete_problem():
    """Return a discrete problem of one state with the initial value 1."""
    return BaseProblem(
        FormKind.DISCRETE,
        Layout((Entry('a.x', 0, (), RR),)),
        Layout(()),
        np.array([1.0]),
        np.zeros(0),
        symbol('t'),
    )


def test_solver_fit_sets_the_fitted_attributes():
    """Test that preparing a solver stores the problem, the generator, and the initial state, with nothing run yet."""
    problem, rng = _discrete_problem(), np.random.default_rng(0)
    seeded = dataclasses.replace(problem, random_state=rng, until=3.0)
    solver = _DoublingSolver().prepare(seeded)
    assert solver.problem_ is seeded
    assert solver.rng_ is rng
    assert solver.initial_state_.tolist() == [1.0]
    assert solver.initial_state_ is not problem.initial_state
    assert (solver.events_, solver.stopped_at_, solver.snapshot_, dict(solver.agents_)) == ([], None, None, {})


def test_solver_run_advances_and_releases_on_the_final_run():
    """Test that `run` keeps the advanced state in `state_` and releases only on the final run."""
    problem = _discrete_problem()
    solver = _DoublingSolver().prepare(dataclasses.replace(problem, random_state=0))
    state = solver.run(Step(0.0, problem.initial_state, problem.initial_parameters, 2.0)).state_
    assert state.tolist() == [4.0]
    assert solver.releases_ == 0
    state = solver.run(Step(2.0, state, problem.initial_parameters, 3.0), final=True).state_
    assert state.tolist() == [8.0]
    assert solver.releases_ == 1


def test_solver_run_of_no_length_returns_the_state():
    """Test that a run that does not go forward in time keeps the state without advancing it."""
    problem = _discrete_problem()
    solver = _DoublingSolver().prepare(dataclasses.replace(problem, random_state=0))
    state = np.array([5.0])
    assert solver.run(Step(1.0, state, problem.initial_parameters, 1.0), final=True).state_ is state
    assert solver.releases_ == 1


def test_solver_speaks_only_the_estimator_verbs():
    """Test that the solver base has none of the former main public methods."""
    for name in ('initialize', 'advance', 'plan', 'initial_state', 'drain_events', 'snapshot', 'agents_of'):
        assert not hasattr(BaseSolver, name)


def test_solvers_state_the_times_spaces_and_law_forms_they_run():
    """Test that a solver states the times, spaces, and law forms it runs, with an empty space for any."""
    ode = ScipyODESolver().get_tags().solver_tags
    assert ode.time == {'continuous'}
    assert 'jump' not in ode.law_forms
    assert ode.space == frozenset()
    assert GillespieSolver().get_tags().solver_tags.law_forms == {'jump', 'boundary'}
    assert 'none' not in LatticeSolver().get_tags().solver_tags.space
    assert LatticeSolver().get_tags().solver_tags.law_forms == {'boundary', 'lattice', 'map', 'sampling'}


@pytest.mark.parametrize('solver', SOLVERS, ids=lambda solver: solver.__name__)
def test_every_solver_declares_orders(solver):
    """Test that every solver declares the orders it integrates."""
    assert solver().get_tags().solver_tags.orders


@pytest.mark.parametrize('method', ['grunwald-letnikov', 'l1', 'abm'])
def test_fractional_solvers_support_every_order(method):
    """Test that every method of the fractional solver integrates integer and fractional orders."""
    assert FractionalSolver(method).get_tags().solver_tags.orders == set(OrderKind)


def test_public_names_are_classes_under_the_bases():
    """Every public name is a solver, a value a solver returns, an error, or a view that system rules receive."""
    for name in solvers.__all__:
        item = getattr(solvers, name)
        assert inspect.isclass(item), name
        frozen = dataclasses.is_dataclass(item) and item.__dataclass_params__.frozen
        assert issubclass(item, BaseSolver | SkcomplexError) or frozen or item in VIEWS, name


def test_public_records_are_the_solver_contract():
    """The public records are the step a solver runs and the states of a structure.

    The states are what users get back.
    """
    expected = {'Step', 'StructureState'}
    assert {name for name in solvers.__all__ if dataclasses.is_dataclass(getattr(solvers, name))} == expected


def test_concrete_solvers_answer_their_hooks():
    """Every concrete solver names its form and what it supports, and takes no random state and no end time."""
    for name in solvers.__all__:
        item = getattr(solvers, name)
        if not inspect.isclass(item) or not issubclass(item, BaseSolver) or inspect.isabstract(item):
            continue
        try:
            assert item().get_tags().solver_tags.form, name
        except (NotImplementedError, TypeError):
            continue
        assert not {'random_state', 'until'} & set(item().get_params()), name


@pytest.mark.parametrize(
    'solver',
    [SDESolver, SplitSolver, FractionalSolver, RungeKuttaSolver, OptimalControlSolver],
    ids=lambda klass: klass.__name__,
)
def test_solver_with_methods_rejects_an_unknown_method(solver):
    """Test that a solver with several methods names itself, the parameter, and its methods for an unknown method."""
    with pytest.raises(ValidationError, match=rf"The method of {solver.__name__} is 'unknown'. Use one of '"):
        solver(method='unknown').prepare(None)


def test_solver_with_methods_rejects_an_unknown_setting_of_the_method():
    """Test that a key of `method_params` the method does not take is refused with the settings it takes."""
    with pytest.raises(ValidationError, match=r"unknown key 'order' in `method_params`. The method 'rk4' takes no"):
        RungeKuttaSolver(method_params={'order': 2}).prepare(None)
    with pytest.raises(ValidationError, match=r"unknown key 'memory' in `method_params`. The method 'ssprk' takes order"):
        RungeKuttaSolver('ssprk', method_params={'memory': 2}).prepare(None)


def test_solver_with_methods_rejects_method_params_that_are_no_dict():
    """Test that `method_params` must be a dict of settings."""
    with pytest.raises(ValidationError, match='The method_params of RungeKuttaSolver are 2'):
        RungeKuttaSolver('ssprk', method_params=2).prepare(None)


def test_solver_with_methods_fills_the_defaults_of_the_method():
    """Test that the settings of a method are its defaults updated by `method_params`."""
    assert RungeKuttaSolver('ssprk', method_params={'order': 2})._get_method_params() == {'order': 2, 'cfl': 0.4}
    assert RungeKuttaSolver('ssprk')._get_method_params() == {'order': 3, 'cfl': 0.4}
    assert SDESolver('heun')._get_method_params() == {}
