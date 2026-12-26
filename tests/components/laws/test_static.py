"""Test the `_static` module of `skcomplex.components.laws`."""

from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.components.elements import Element
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import ConstraintTerm, ObjectiveTerm, RateTerm
from skcomplex.components.laws.utils import final, integral
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.errors import ValidationError

from .conftest import Laws, check_same_run, get_run

X, U = var('x u')


def _get_dae(s: SimpleNamespace) -> list[object]:
    """Return a rate and an algebraic equation, with the seven classes."""
    x, y = s.target.x, s.target.y
    return [RateTerm(x.diff(s.t), -x + y), ConstraintTerm(y - 2 * x, 0, target=y)]


def _get_dae_laws(s: SimpleNamespace) -> list[object]:
    """Return a rate and an algebraic equation, with the two laws."""
    x, y = s.target.x, s.target.y
    return [DynamicLaw(target=x.diff(s.t), rate=-x + y), StaticLaw(constraint=y - 2 * x == 0, over=y)]


def _get_routes(s: SimpleNamespace) -> list[object]:
    """Return a linear program of two routes, with the seven classes."""
    direct, detour = s.target.direct, s.target.detour
    return [
        ObjectiveTerm(-(direct + detour), [direct, detour]),
        ConstraintTerm(direct <= 3, target=direct),
        ConstraintTerm(detour <= 4, target=detour),
        ConstraintTerm(direct >= 0, target=direct),
        ConstraintTerm(detour >= 0, target=detour),
    ]


def _get_routes_laws(s: SimpleNamespace) -> list[object]:
    """Return a linear program of two routes, with static laws."""
    direct, detour = s.target.direct, s.target.detour
    return [
        StaticLaw(objective=-(direct + detour), over=[direct, detour]),
        StaticLaw(constraint=direct <= 3, over=direct),
        StaticLaw(constraint=detour <= 4, over=detour),
        StaticLaw(constraint=direct >= 0, over=direct),
        StaticLaw(constraint=detour >= 0, over=detour),
    ]


FORMS: dict[str, tuple[Element, Laws, Laws, object, object]] = {
    'differential-algebraic equations': (
        Element('e', values={'x': 1.0, 'y': 0.0}),
        _get_dae,
        _get_dae_laws,
        np.arange(3) * 0.5,
        'auto',
    ),
    'linear program': (
        Element('e', values={'direct': 0.0, 'detour': 0.0}),
        _get_routes,
        _get_routes_laws,
        1.0,
        'auto',
    ),
    'static solution': (
        Element('e', values={'x': 0.0}),
        lambda s: [ObjectiveTerm((s.target.x - 2) ** 2, s.target.x)],
        lambda s: [StaticLaw(objective=(s.target.x - 2) ** 2, over=s.target.x)],
        None,
        'auto',
    ),
    'Monte Carlo sampling': (
        Element('e', values={'x': 2.0}),
        lambda s: [ObjectiveTerm((s.target.x - 2) ** 2, s.target.x)],
        lambda s: [StaticLaw(objective=(s.target.x - 2) ** 2, over=s.target.x)],
        np.arange(201.0),
        MetropolisSolver(temperature=0.5, step=0.5),
    ),
}


def _get_duals(kind: type) -> Laws:
    """Return the routes as a linear program that records its duals, with an objective law or a static law."""

    def get_laws(s: SimpleNamespace) -> list[object]:
        laws = _get_routes_laws(s) if kind is StaticLaw else _get_routes(s)
        objective = laws[0]
        if kind is StaticLaw:
            laws[0] = StaticLaw(objective=objective.objective, over=objective.over, objective_params={'duals': True})
        else:
            laws[0] = ObjectiveTerm(objective.value, objective.targets, duals=True)
        return laws

    return get_laws


@pytest.mark.parametrize('form', sorted(FORMS))
def test_same_system_with_static_laws(form: str) -> None:
    """Test that a system written with static laws has the form, solver, and run of the seven classes."""
    element, old, new, horizon, solver = FORMS[form]
    check_same_run(element, old, new, horizon, solver)


def test_objective_params_record_the_duals() -> None:
    """Test that `objective_params` with `duals` records the dual values of the constraints as `duals=True` did."""
    old = get_run(Element('e', values={'direct': 0.0, 'detour': 0.0}), _get_duals(ObjectiveTerm), 1.0)[0]
    new = get_run(Element('e', values={'direct': 0.0, 'detour': 0.0}), _get_duals(StaticLaw), 1.0)[0]
    duals = [system.simulate(horizon=1.0).get_values('e.dual_0').tolist() for system in (old, new)]
    assert duals[0] == duals[1]


def test_run_objective_lowers_to_controls_and_a_terminal_cost() -> None:
    """Test that an objective of `integral` and `final` steers the values in `over` with both costs."""
    (term,) = StaticLaw(objective=integral(X**2 + U**2) + final(2 * X**2), over=[U], label='cost')._get_terms()
    assert isinstance(term, ObjectiveTerm)
    assert term.controls == [U]
    assert bool(term.value == X**2 + U**2)
    assert bool(term.terminal == 2 * X**2)
    assert term.label == 'cost'


@pytest.mark.parametrize(
    ('params', 'message'),
    [
        ({'objective': integral(X**2 + U**2)}, 'needs `over`, the controls'),
        (
            {'objective': integral(X**2 + U**2), 'over': [U], 'objective_params': {'duals': True}},
            'takes no `objective_params`',
        ),
        ({'constraint': integral(X) - 1}, '`constraint` holds `integral` or `final`'),
    ],
)
def test_run_objectives_are_checked(params: dict, message: str) -> None:
    """Test that a run objective has controls and no settings of a linear objective, and a constraint no helper."""
    with pytest.raises(ValidationError, match=message):
        StaticLaw(**params)._check()
