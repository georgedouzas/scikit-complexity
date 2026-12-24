"""Test the `_static` module of `skcomplex.components.laws`."""

from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.elements import Element
from skcomplex.components.laws import ConstraintLaw, DynamicLaw, ObjectiveLaw, RateLaw, StaticLaw
from skcomplex.engine.solvers import MetropolisSolver

from .conftest import Laws, check_same_run, get_run


def _get_dae(s: SimpleNamespace) -> list[object]:
    """Return a rate and an algebraic equation, with the seven classes."""
    x, y = s.target.x, s.target.y
    return [RateLaw(x.diff(s.t), -x + y), ConstraintLaw(y - 2 * x, 0, target=y)]


def _get_dae_laws(s: SimpleNamespace) -> list[object]:
    """Return a rate and an algebraic equation, with the two laws."""
    x, y = s.target.x, s.target.y
    return [DynamicLaw(target=x.diff(s.t), rate=-x + y), StaticLaw(constraint=y - 2 * x == 0, over=y)]


def _get_routes(s: SimpleNamespace) -> list[object]:
    """Return a linear program of two routes, with the seven classes."""
    direct, detour = s.target.direct, s.target.detour
    return [
        ObjectiveLaw(-(direct + detour), [direct, detour]),
        ConstraintLaw(direct <= 3, target=direct),
        ConstraintLaw(detour <= 4, target=detour),
        ConstraintLaw(direct >= 0, target=direct),
        ConstraintLaw(detour >= 0, target=detour),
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
        lambda s: [ObjectiveLaw((s.target.x - 2) ** 2, s.target.x)],
        lambda s: [StaticLaw(objective=(s.target.x - 2) ** 2, over=s.target.x)],
        None,
        'auto',
    ),
    'Monte Carlo sampling': (
        Element('e', values={'x': 2.0}),
        lambda s: [ObjectiveLaw((s.target.x - 2) ** 2, s.target.x)],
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
            laws[0] = ObjectiveLaw(objective.value, objective.targets, duals=True)
        return laws

    return get_laws


@pytest.mark.parametrize('form', sorted(FORMS))
def test_same_system_with_static_laws(form: str) -> None:
    """Test that a system written with static laws has the form, solver, and run of the seven classes."""
    element, old, new, horizon, solver = FORMS[form]
    check_same_run(element, old, new, horizon, solver)


def test_objective_params_record_the_duals() -> None:
    """Test that `objective_params` with `duals` records the dual values of the constraints as `duals=True` did."""
    old = get_run(Element('e', values={'direct': 0.0, 'detour': 0.0}), _get_duals(ObjectiveLaw), 1.0)[0]
    new = get_run(Element('e', values={'direct': 0.0, 'detour': 0.0}), _get_duals(StaticLaw), 1.0)[0]
    duals = [system.simulate(horizon=1.0).get_values('e.dual_0').tolist() for system in (old, new)]
    assert duals[0] == duals[1]
