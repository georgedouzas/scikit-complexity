"""Define the law that states which values are allowed or chosen."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ._base import BaseTerm
from ._constraint import ConstraintLaw
from ._law import BaseLaw
from ._objective import ObjectiveLaw


class StaticLaw(BaseLaw):
    """A law that states which values are allowed or chosen.

    It holds a constraint, an equation or an inequality that must hold, or an objective, which the values in `over`
    minimise or are sampled by. The currents of a circuit obey `StaticLaw(constraint=s.i1 + s.i2 - s.i3)`, a diet
    minimises its cost by `StaticLaw(objective=s.cost, over=[s.bread, s.milk])`, and a spin lattice is sampled by its
    energy. A law holds a constraint or an objective, never both.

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

        label:
            The name that solvers and trajectories give the law, or the empty string for none.

    See Also:
        DynamicLaw: States how values change over time.
        Interaction: Returns the laws of the elements its roles bind.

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
        label: str = '',
    ) -> None:
        self.constraint = constraint
        self.objective = objective
        self.over = over
        self.active = active
        self.label = label

    def _get_terms(self) -> list[BaseTerm]:
        """Return the term the law holds, a constraint or an objective."""
        if self.constraint is not None:
            return [ConstraintLaw(self.constraint, target=self.over, label=self.label)]
        return [ObjectiveLaw(self.objective, self.over, active=self.active, label=self.label)]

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
        if self.active is not None and self.objective is None:
            error_msg = '`active` needs an `objective`, the linear objective it switches on.'
            raise self._get_error(error_msg)
