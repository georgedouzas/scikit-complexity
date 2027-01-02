"""Define the law that states which values are allowed or chosen."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from typing import Any

from ...errors import ValidationError
from ._base import BaseTerm
from ._constraint import ConstraintTerm
from ._law import BaseLaw
from ._objective import ObjectiveTerm
from .utils._objectives import _RunObjective

OBJECTIVE_KEYS = frozenset({'infeasible', 'duals'})


class StaticLaw(BaseLaw):
    """A law that states which values are allowed or chosen.

    It holds a constraint, an equation or an inequality that must hold, or an objective, which the values in `over`
    minimise or are sampled by. The currents of a circuit obey `StaticLaw(constraint=s.i1 + s.i2 - s.i3)`, a diet
    minimises its cost by `StaticLaw(objective=s.cost, over=[s.bread, s.milk])`, and a spin lattice is sampled by its
    energy. An objective written with `integral` and `final` is a run objective, whose `over` names the controls an
    optimal control solver steers over the whole run, such as `StaticLaw(objective=integral(s.x ** 2 + s.u ** 2),
    over=[s.u])`. A law holds a constraint or an objective, never both.

    Read more in the user guide, under Laws.

    Args:
        constraint:
            An expression equal to zero, or a relation `lhs == rhs`, `lhs <= rhs`, or `lhs >= rhs`.

        objective:
            A scalar expression to minimise or to sample by, or a sequence of them minimised in order.

        over:
            The values the constraint decides or the objective is minimised or sampled over, or `None` for the values
            it reads.

        active:
            A condition under which a linear objective holds, or `None` for always.

        objective_params:
            The settings of a linear objective, `infeasible`, what a run does when its constraints cannot all hold,
            `'raise'`, `'zero'`, or `'hold'`, and `duals`, whether the run records the dual value of each constraint,
            or `None` for their defaults.

        label:
            The name that solvers and trajectories give the law, or the empty string for none.

    See Also:
        DynamicLaw: States how values change over time.
        Interaction: Returns the laws that read and change values by path.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws import StaticLaw
        >>> x, y = var('x y')
        >>> StaticLaw(constraint=x + y == 1, over=[y]).get_params()['over']
        [y]
    """

    def __init__(
        self,
        *,
        constraint: object = None,
        objective: object = None,
        over: object = None,
        active: object = None,
        objective_params: Mapping[str, Any] | None = None,
        label: str = '',
    ) -> None:
        self.constraint = constraint
        self.objective = objective
        self.over = over
        self.active = active
        self.objective_params = objective_params
        self.label = label

    def _get_terms(self) -> list[BaseTerm]:
        """Return the term the law holds, a constraint or an objective."""
        if self.constraint is not None:
            return [ConstraintTerm(self.constraint, target=self.over, label=self.label)]
        parts = _RunObjective._get_costs(self.objective)
        if parts is not None:
            running, terminal = parts
            controls = list(self.over) if isinstance(self.over, list | tuple) else [self.over]
            return [ObjectiveTerm(running, controls=controls, terminal=terminal, label=self.label)]
        settings = dict(self.objective_params or {})
        return [ObjectiveTerm(self.objective, self.over, active=self.active, label=self.label, **settings)]

    def _check(self) -> None:
        """Raise an error for a field the law cannot take.

        The law holds a constraint or an objective, not both and not neither, and a condition `active` needs an
        objective.

        Raises:
            ValidationError:
                A field is invalid, named in the message.
        """
        super()._check()
        self._check_exclusive('constraint', 'objective', 'State the constraint and the objective in two laws.')
        if self.constraint is None and self.objective is None:
            error_msg = 'A static law needs a `constraint` or an `objective`.'
            raise self._get_error(error_msg)
        self._check_keys('objective_params', self.objective_params, OBJECTIVE_KEYS)
        if self.objective_params is not None and self.objective is None:
            error_msg = '`objective_params` needs an `objective`, the linear objective they set.'
            raise self._get_error(error_msg)
        if self.active is not None and self.objective is None:
            error_msg = '`active` needs an `objective`, the linear objective it switches on.'
            raise self._get_error(error_msg)
        self._check_run()

    def _check_run(self) -> None:
        """Raise an error for a run objective without controls or with settings."""
        for name in ('constraint', 'active'):
            if _RunObjective._holds_helpers(self.get_params(deep=False)[name]):
                error_msg = f'`{name}` holds `integral` or `final`, which belong to the objective of a `StaticLaw`.'
                raise self._get_error(error_msg)
        try:
            parts = _RunObjective._get_costs(self.objective)
        except ValidationError as error:
            raise self._get_error(str(error)) from error
        if parts is None:
            return
        if not self.over:
            error_msg = 'A run objective needs `over`, the controls it is minimised over, such as `over=[s.u]`.'
            raise self._get_error(error_msg)
        if self.objective_params is not None or self.active is not None:
            error_msg = 'A run objective takes no `objective_params` and no `active`, which set a linear objective.'
            raise self._get_error(error_msg)
