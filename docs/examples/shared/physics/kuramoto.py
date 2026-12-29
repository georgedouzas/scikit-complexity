"""Kuramoto systems.

The module covers phase oscillators coupled all to all, on networks, delayed, in populations, on rings, and as a mean
field.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression, cos, sin

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors, reduction
from skcomplex.components.spaces import BaseNeighborhood
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Role

REDUCTIONS = ('sum', 'mean')


class KuramotoCouplingInteraction(Interaction):
    """Kuramoto coupling `theta_i' += K sum_j sin(theta_j - theta_i - alpha)` of the phases of a group.

    The sum, or the mean, runs over every other member of the group, or over the members within a neighbourhood such as
    `Neighborhood('radius', {'radius': r})`. With `include_self` it also runs over `j = i`, whose term `-K sin(alpha)`
    slows every phase. Over the whole group, the coupling reads the group sums of `sin theta` and `cos theta` once, so
    it costs time linear in the size of the group, as for fireflies that all see each other or the generators of one
    grid.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of oscillators.

        K:
            The coupling strength of one pair.

        alpha:
            The phase lag.

        reduce:
            `'sum'` or `'mean'`.

        include_self:
            Whether the sum also runs over the member itself.

        neighborhood:
            The neighbourhood of every member, or `None` for the whole group.

    Raises:
        ValidationError:
            The reduction is neither `'sum'` nor `'mean'`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: float = 1.0,
        alpha: float = 0.0,
        reduce: str = 'sum',
        include_self: bool = False,
        neighborhood: BaseNeighborhood | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.alpha = alpha
        self.reduce = reduce
        self.include_self = include_self
        self.neighborhood = neighborhood

    def _get_group_sum(self, context: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the sum of the sines over the whole group and the number of terms, from the group sums."""
        theta, alpha = context.get_value(f'{self.target}.theta'), context.get_value('alpha')
        shifted = theta + alpha
        sines, cosines = reduction(sin(theta)), reduction(cos(theta))
        summed = sines * cos(shifted) - cosines * sin(shifted)
        if self.include_self:
            return summed, reduction(1, kind='count')
        return summed + sin(alpha), reduction(1, kind='count') - 1

    def _get_neighbour_sum(self, context: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the sum of the sines over the neighbourhood and the number of terms."""
        theta, other = context.get_value(f'{self.target}.theta'), context.get_value(f'{self.target}.other').theta
        alpha = context.get_value('alpha')
        summed = neighbors(sin(other - theta - alpha), neighborhood=self.neighborhood)
        terms = neighbors(SR(1), neighborhood=self.neighborhood)
        if self.include_self:
            return summed - sin(alpha), terms + 1
        return summed, terms

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The reduction is neither `'sum'` nor `'mean'`.
        """
        super()._check()
        if self.reduce not in REDUCTIONS:
            error_msg = f'Unknown reduction {self.reduce!r}. Use one of {", ".join(REDUCTIONS)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases from the lagged sines of the other phases.

        Args:
            context:
                The view of the interaction, which reads the target, the time, and the constants by path.
        """
        super()._prepare(context)
        get_sum = self._get_group_sum if self.neighborhood is None else self._get_neighbour_sum
        summed, terms = get_sum(context)
        K = context.get_value('K')
        rate = K * summed if self.reduce == 'sum' else K * summed / terms
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.theta', order=1), rate=rate)]
