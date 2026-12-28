"""Test the solver of optimal control."""

import dataclasses
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import integral
from skcomplex.engine.solvers import OptimalControlSolver
from skcomplex.errors import SolverError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Step

from ...conftest import _horizon

HORIZON = 1.0


@pytest.mark.parametrize('method', ['pontryagin', 'collocation'])
def test_optimal_control_needs_an_objective(linear_quadratic, method):
    """Test that an optimal control solver of a system without an objective law raises a named error."""
    with pytest.raises(SolverError, match='needs a run objective'):
        linear_quadratic(OptimalControlSolver(method), cost=False).simulate(horizon=1.0)


def test_optimal_control_rejects_an_unknown_sense(linear_quadratic):
    """Test that a sense other than minimum or maximum is rejected."""
    with pytest.raises(ValidationError, match='sense of OptimalControlSolver'):
        linear_quadratic(OptimalControlSolver(method='pontryagin', sense='best')).simulate(horizon=1.0)


def test_optimal_control_stops_at_the_horizon(linear_quadratic):
    """Test that a run solved until a horizon cannot be extended beyond it."""
    problem = linear_quadratic().simulate(horizon=0).problem
    solver = OptimalControlSolver(method_params={'nodes': 11}).prepare(dataclasses.replace(problem, until=1.0))
    state = solver.apply(Step(0.0, solver.initial_state_, problem.initial_constants, 1.0)).state_
    with pytest.raises(SolverError, match='horizon'):
        solver.apply(Step(1.0, state, problem.initial_constants, 2.0))


def test_optimal_control_needs_a_finite_horizon(linear_quadratic):
    """Test that a run without an end is rejected."""
    problem = dataclasses.replace(linear_quadratic().simulate(horizon=0).problem, until=np.inf)
    with pytest.raises(SolverError, match='finite horizon'):
        OptimalControlSolver(method='pontryagin').prepare(problem)


class CappedPlantElement(Element):
    """A plant whose control lies between -0.2 and 0."""

    def __init__(self, label: str, x: float = 1.0, u: Annotated[float, RealSet.closed(-0.2, 0.0)] = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.u = u


def _regulated_plant(solver='auto'):
    """Return the linear-quadratic problem written with an objective law that names its control."""
    plant = Element('plant', values={'x': 1.0, 'u': 0.0})
    regulator = Interaction(
        'regulator',
        roles={'target': 'plant'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('plant.x').diff(s.get_value('time')), rate=s.get_value('plant.u')),
            StaticLaw(
                objective=integral((s.get_value('plant.x') ** 2 + s.get_value('plant.u') ** 2) / 2),
                over=[s.get_value('plant.u')],
            ),
        ],
    )
    return System(components=[plant, regulator], solver=solver).prepare()


@pytest.mark.parametrize(
    'solver',
    [
        pytest.param(OptimalControlSolver(method='pontryagin'), marks=pytest.mark.slow),
        OptimalControlSolver(method_params={'nodes': 51}),
        pytest.param('auto', marks=pytest.mark.slow),
    ],
)
def test_optimal_control_reads_the_controls_of_an_objective_law(solver, riccati_control):
    """Test that an objective law with controls gives the Riccati control, with the default solver too."""
    trajectory = _regulated_plant(solver).simulate(horizon=_horizon(1, 0.05))
    np.testing.assert_allclose(trajectory.get_values('plant.u'), riccati_control(trajectory.times), atol=2e-3)


def test_optimal_control_bounds_a_control_by_its_allowed_values():
    """Test that the allowed values of a control bound it, as a budget caps a rate of vaccination."""
    plant = CappedPlantElement('plant')
    regulator = Interaction(
        'regulator',
        roles={'target': 'plant'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('plant.x').diff(s.get_value('time')), rate=s.get_value('plant.u')),
            StaticLaw(
                objective=integral((s.get_value('plant.x') ** 2 + s.get_value('plant.u') ** 2) / 2),
                over=[s.get_value('plant.u')],
            ),
        ],
    )
    system = System(
        components=[plant, regulator],
        solver=OptimalControlSolver(method_params={'nodes': 21}),
    ).prepare()
    controls = system.simulate(horizon=_horizon(1, 0.1)).get_values('plant.u')
    assert controls.min() >= -0.2 - 1e-8
    np.testing.assert_allclose(controls[:3], -0.2, atol=1e-6)


def test_default_solver_follows_the_laws(linear_quadratic):
    """Test that the default solver of a system without an objective law keeps its controls at their values."""
    trajectory = linear_quadratic(cost=False).simulate(horizon=_horizon(1, 0.5))
    np.testing.assert_allclose(trajectory.get_values('plant.u'), 0.0)
    np.testing.assert_allclose(trajectory.get_values('plant.x'), 1.0)


class IntegratorElement(Element):
    """Scalar value driven by its bounded control."""

    def __init__(self, label: str, *, x: float = 1.0, u: Annotated[float, RealSet.closed(-10, 10)] = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.u = u


class FisheryElement(Element):
    """Logistic resource harvested with bounded effort for a discounted profit."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        effort: Annotated[float, RealSet.closed(0, 1)] = 0.0,
        cost: float = 0.2,
        discount: float = 0.1,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.effort = effort
        self.cost = cost
        self.discount = discount


def _regulate(s):
    """Return the rate `x' = u` of the plant and its quadratic running cost `(x^2 + u^2) / 2`."""
    plant = s.get_value('plant')
    return [
        DynamicLaw(target=plant.x.diff(s.get_value('time')), rate=plant.u),
        StaticLaw(objective=integral((plant.x**2 + plant.u**2) / 2), over=[plant.u]),
    ]


def _harvest(s):
    """Return the logistic regrowth less the harvest, and minus the discounted profit of the fishery."""
    fishery = s.get_value('fishery')
    profit = exp(-fishery.discount * s.get_value('time')) * (fishery.x - fishery.cost) * fishery.effort
    return [
        DynamicLaw(
            target=fishery.x.diff(s.get_value('time')),
            rate=fishery.x * (1 - fishery.x) - fishery.effort * fishery.x,
        ),
        StaticLaw(objective=integral(-profit), over=[fishery.effort]),
    ]


def _linear_quadratic(solver):
    """Return the scalar linear-quadratic problem `x' = u`, `x(0) = 1`, with cost `∫ (x^2 + u^2) / 2 dt`."""
    regulator = Interaction('regulator', roles={'target': 'plant'}, laws=_regulate)
    return System(components=[IntegratorElement('plant'), regulator], solver=solver).prepare()


def _riccati_control(times):
    """Return the optimal control of the scalar linear-quadratic problem, `-sinh(1 - t) / cosh(1)`."""
    return -np.sinh(HORIZON - times) / np.cosh(HORIZON)


def _singular_level(cost, discount):
    """Return the resource level of the singular arc, where the marginal yield net of cost equals the discount."""

    def condition(x):
        return 1 - 2 * x + cost * (1 - x) / (x - cost) - discount

    return brentq(condition, cost + 1e-6, 1.0)


def test_collocation_matches_riccati_solution():
    """Test that the collocation control of the scalar linear-quadratic problem matches the Riccati solution."""
    trajectory = _linear_quadratic(OptimalControlSolver(method_params={'nodes': 51})).simulate(
        horizon=_horizon(1, 0.05),
    )
    np.testing.assert_allclose(trajectory.get_values('plant.u'), _riccati_control(trajectory.times), atol=1e-3)


def test_collocation_trapezoidal_matches_riccati_solution_inside_the_run():
    """Test that the trapezoidal control matches the Riccati solution inside the run.

    The match holds between the end nodes, where the control is least exact.
    """
    solver = OptimalControlSolver(method_params={'nodes': 101, 'scheme': 'trapezoidal'})
    trajectory = _linear_quadratic(solver).simulate(horizon=_horizon(1, 0.05))
    inside = slice(1, -1)
    np.testing.assert_allclose(
        trajectory.get_values('plant.u')[inside],
        _riccati_control(trajectory.times[inside]),
        atol=1e-3,
    )


@pytest.mark.slow
def test_collocation_with_trust_region_method():
    """Test that the trust-region method of SciPy solves the transcription too."""
    solver = OptimalControlSolver(method_params={'nodes': 11, 'optimizer': 'trust-constr', 'tolerance': 1e-8})
    trajectory = _linear_quadratic(solver).simulate(horizon=_horizon(1, 0.1))
    np.testing.assert_allclose(trajectory.get_values('plant.u'), _riccati_control(trajectory.times), atol=1e-2)


@pytest.mark.slow
def test_collocation_harvests_bang_bang():
    """Test that the optimal effort switches between its bounds and holds the resource at the singular level."""
    solver = OptimalControlSolver(method_params={'nodes': 101, 'scheme': 'trapezoidal'})
    harvest = Interaction('harvest', roles={'target': 'fishery'}, laws=_harvest)
    system = System(components=[FisheryElement('fishery'), harvest], solver=solver)
    trajectory = system.prepare().simulate(horizon=_horizon(20, 0.5))
    effort, resource = trajectory.get_values('fishery.effort'), trajectory.get_values('fishery.x')
    level = _singular_level(cost=0.2, discount=0.1)
    assert effort[0] == pytest.approx(1.0, abs=1e-6)
    assert effort[-1] == pytest.approx(1.0, abs=1e-6)
    middle = (trajectory.times > 5) & (trajectory.times < 15)
    np.testing.assert_allclose(resource[middle], level, atol=5e-3)
    np.testing.assert_allclose(effort[middle], 1 - level, atol=1e-2)


def test_collocation_rejects_unknown_scheme():
    """Test that an unknown scheme is rejected when the solver is prepared."""
    with pytest.raises(ValidationError, match='scheme in the method_params of OptimalControlSolver'):
        _linear_quadratic(OptimalControlSolver(method_params={'scheme': 'euler'})).simulate(horizon=1.0)


def test_collocation_declares_rate_laws():
    """Test that the collocation solver declares that it supports rate laws."""
    assert 'rate' in OptimalControlSolver().get_tags().solver_tags.law_forms


class QuarticElement(Element):
    """Value steered by a control between -1 and 1."""

    def __init__(self, label: str, *, x: float = 1.0, u: Annotated[float, RealSet.closed(-1, 1)] = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.u = u


def _quartic(s):
    """Return the rate of the plant and its quartic cost, whose stationarity condition has three roots."""
    plant = s.get_value('plant')
    cost = plant.x**2 + plant.u**4 - plant.u**2
    return [
        DynamicLaw(target=plant.x.diff(s.get_value('time')), rate=plant.u),
        StaticLaw(objective=integral(cost), over=[plant.u]),
    ]


@pytest.mark.slow
def test_pontryagin_matches_riccati_solution(linear_quadratic, riccati_control):
    """Test that the Pontryagin control of the scalar linear-quadratic problem matches the Riccati solution."""
    trajectory = linear_quadratic(OptimalControlSolver(method='pontryagin')).simulate(horizon=_horizon(1, 0.05))
    np.testing.assert_allclose(trajectory.get_values('plant.u'), riccati_control(trajectory.times), atol=1e-3)
    solution = (
        OptimalControlSolver(method='pontryagin').prepare(dataclasses.replace(trajectory.problem, until=1.0)).solution_
    )
    assert solution.cost == pytest.approx(np.tanh(1.0) / 2, abs=1e-5)
    np.testing.assert_allclose(solution.costates['plant.x'], -riccati_control(solution.times), atol=1e-6)


@pytest.mark.slow
def test_pontryagin_terminal_cost_pulls_the_state_to_zero(linear_quadratic):
    """Test that a terminal cost on the state lowers the state at the horizon and enters the cost of the solution."""
    free = linear_quadratic(OptimalControlSolver(method='pontryagin')).simulate(horizon=_horizon(1, 0.1))
    pinned = linear_quadratic(OptimalControlSolver(method='pontryagin'), terminal=10.0).simulate(
        horizon=_horizon(1, 0.1),
    )
    final = pinned.get_values('plant.x')[-1]
    assert abs(final) < abs(free.get_values('plant.x')[-1])
    running = (
        OptimalControlSolver(method='pontryagin').prepare(dataclasses.replace(pinned.problem, until=1.0)).solution_.cost
        - 10 * final**2
    )
    assert (
        running
        > OptimalControlSolver(method='pontryagin').prepare(dataclasses.replace(free.problem, until=1.0)).solution_.cost
    )


@pytest.mark.slow
def test_pontryagin_projects_the_control_onto_its_bounds(linear_quadratic):
    """Test that a control whose optimum leaves its bounds is held at the bound."""
    trajectory = (
        linear_quadratic(OptimalControlSolver(method='pontryagin'))
        .prepare({'plant.x': 30.0})
        .simulate(horizon=_horizon(1, 0.1))
    )
    assert trajectory.get_values('plant.u').min() == pytest.approx(-10.0)


@pytest.mark.slow
def test_pontryagin_rejects_stationarity_without_unique_solution():
    """Test that a Hamiltonian with several stationary controls is rejected with a pointer to collocation."""
    regulator = Interaction('regulator', roles={'target': 'plant'}, laws=_quartic)
    system = System(
        components=[QuarticElement('plant'), regulator],
        solver=OptimalControlSolver(method='pontryagin'),
    )
    with pytest.raises(SolverError, match=r"no unique explicit solution\. Use the method 'collocation'"):
        system.prepare().simulate(horizon=1.0)


@pytest.mark.slow
def test_pontryagin_reports_a_sweep_that_does_not_converge(linear_quadratic):
    """Test that a sweep that does not converge within its sweeps raises an error naming collocation."""
    with pytest.raises(SolverError, match='did not converge'):
        linear_quadratic(OptimalControlSolver(method='pontryagin', max_iter=1)).simulate(horizon=1.0)
