"""Mechanical realizations shared by the engineering packages.

They are the spring and damper between two coordinates.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Role

__all__: list[str] = [
    'SpringDamperInteraction',
]


N_STATES = 2


class SpringDamperInteraction(Interaction):
    """Linear spring and damper between two coordinates `x1` and `x2` of one element.

    The spring pulls the coordinates together with the force `-k (x1 - x2)` and the damper with `-b (x1' - x2')`. Both
    forces accelerate the first coordinate divided by its mass `m1` and the second, with the opposite sign, divided by
    its own mass `m2`, as the suspension between the body and the wheel of a car or the pad between a rail and its
    sleeper.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element with the two coordinates.

        coordinates:
            The names of the two coordinates.

        m1:
            The mass of the first coordinate.

        m2:
            The mass of the second coordinate.

        k:
            The stiffness of the spring.

        b:
            The damping of the damper.

        constants:
            Further constants of the model by name, such as the constants of a transducer in the spring that an
            observable reads as `s.<label>.<name>`, or `None`.

    Raises:
        ValidationError:
            The states are not two names.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        coordinates: Sequence[str] = ('x1', 'x2'),
        m1: Annotated[float, RealSet.open(0, oo)] = 1.0,
        m2: Annotated[float, RealSet.open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.coordinates = coordinates
        self.m1 = m1
        self.m2 = m2
        self.k = k
        self.b = b

    def _check_names(self) -> None:
        """Raise an error for states that are not two names.

        Raises:
            ValidationError:
                The states are not two names.
        """
        names = [self.coordinates] if isinstance(self.coordinates, str) else list(self.coordinates)
        if len(names) != N_STATES or not all(isinstance(item, str) and item.isidentifier() for item in names):
            error_msg = (
                f'{self.label!r} has the coordinates {self.coordinates!r}. Give two names, such as ("y1", "y2").'
            )
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The states are not two names.
        """
        super()._check()
        self._check_names()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accelerations of both coordinates by the spring and by the damper.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        member, t = context.get_value(self.target), context.get_value('time')
        first, second = (getattr(member, name) for name in self.coordinates)
        spring = -context.get_value('k') * (first - second)
        damper = -context.get_value('b') * (first.diff(t) - second.diff(t))
        laws: list[DynamicLaw] = []
        for state, mass, sign in ((first, context.get_value('m1'), 1), (second, context.get_value('m2'), -1)):
            laws += [
                DynamicLaw(target=state.diff(t, 2), rate=sign * spring / mass),
                DynamicLaw(target=state.diff(t, 2), rate=sign * damper / mass),
            ]
        self.laws_ = laws
