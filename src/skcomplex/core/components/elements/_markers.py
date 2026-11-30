"""Define the markers that annotate a value of an element."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from dataclasses import dataclass

from ...enums import SymmetryKind
from ...errors import ValidationError


@dataclass(frozen=True)
class Member:
    """A value that names a member of another group, such as a parent.

    It is written in `Annotated` beside the allowed values, such as `employer: Annotated[int, Member('firms')] =
    -1`. The value is the index of a member of that group, and -1 names none. When a member of the group is removed,
    every value that names it becomes -1, so a worker whose firm closes has no employer. A rule reads the member a value
    names with `agent.get_referenced('employer')`. It links a worker to a firm, a customer to a bank, and a child to a
    parent.

    Read more in the user guide, under Elements.

    Args:
        group:
            The label of the group whose members the value names, such as `'firms'`.

    See Also:
        Quantity: Marks a value whose total only flows change.
        Period: Marks a value that wraps around, such as an angle.

    Examples:
        >>> from skcomplex.core.components.elements import Member
        >>> Member('firms').group
        'firms'
    """

    group: str

    def _check(self) -> None:
        """Raise an error for a group that is not a nonempty string.

        Raises:
            ValidationError:
                The group is not a nonempty string.
        """
        if not isinstance(self.group, str) or not self.group:
            error_msg = f"A member names a group by its label, such as Member('firms'), but it is {self.group!r}."
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class Period:
    """A value that wraps around a period, such as `2 * pi` for an angle.

    It is written in `Annotated` beside the allowed values, such as `theta: Annotated[float, Period(2 * pi)] = 0.0`.
    The value is brought back within one period after every step, so `0` and `2 * pi` are the same angle. The analyses
    read a periodic value as a phase, or as a heading when its element moves in a space. It holds the angle of a
    pendulum, the phase of a firefly, and the heading of a bird.

    Read more in the user guide, under Elements.

    Args:
        length:
            The length of the period, a positive number.

    See Also:
        Quantity: Marks a value whose total only flows change.
        Tensor: Marks a value that holds a square matrix.

    Examples:
        >>> import math
        >>> from skcomplex.core.components.elements import Period
        >>> round(Period(2 * math.pi).length, 4)
        6.2832
    """

    length: float

    def _check(self) -> None:
        """Raise an error for a length that is not a positive finite number.

        A number of Python, NumPy, or Sage is accepted, such as `2 * pi` with the `pi` of Sage.

        Raises:
            ValidationError:
                The length is not a positive finite number.
        """
        try:
            length = float(self.length)
        except (TypeError, ValueError):
            length = math.nan
        positive = math.isfinite(length) and length > 0
        if not positive or isinstance(self.length, bool | str):
            error_msg = f'A period has a positive length, such as Period(2 * pi), but it is {self.length!r}.'
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class Quantity:
    """A value that holds a conserved quantity, such as money.

    It is written in `Annotated` beside the allowed values, such as `stock: Annotated[float, Quantity('money')] =
    100.0`. The total of a quantity changes only by its flows to and from the outside, so the conservation observer
    checks it at every frame, and a law other than a flow cannot change a value that holds it. It holds the money of a
    bank, the people of an epidemic, and the energy of a reserve.

    Read more in the user guide, under Elements.

    Args:
        name:
            The name of the quantity, such as `'money'`.

    See Also:
        Member: Marks a value that names a member of another group.
        ConservationObserver: Checks that the totals of quantities hold.

    Examples:
        >>> from skcomplex.core.components.elements import Quantity
        >>> Quantity('money').name
        'money'
    """

    name: str

    def _check(self) -> None:
        """Raise an error for a name that is not a nonempty string.

        Raises:
            ValidationError:
                The name is not a nonempty string.
        """
        if not isinstance(self.name, str) or not self.name:
            error_msg = f"A quantity has a nonempty name, such as Quantity('energy'), but it is {self.name!r}."
            raise ValidationError(error_msg)


@dataclass(frozen=True)
class Tensor:
    """A value that holds a square matrix of a symmetry, such as a stress.

    It is written in `Annotated` beside the allowed values, such as `Q: Annotated[object, Tensor('traceless')] =
    0.0`. The value holds the independent entries of the matrix, row after row, such as `Q_xx` and `Q_xy` of a traceless
    matrix in two dimensions, and the matrix has one row per dimension of the space of the element. Laws read the value
    as a Sage matrix, so `s.target.Q.trace()` works, and a traceless matrix stays traceless. It holds the alignment of a
    liquid crystal, the stress of a gel, and the strain of a rock.

    Read more in the user guide, under Elements.

    Args:
        symmetry:
            `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`, which means symmetric and traceless.

    See Also:
        Period: Marks a value that wraps around, such as an angle.

    Examples:
        >>> from skcomplex.core.components.elements import Tensor
        >>> Tensor('traceless').symmetry
        'traceless'
    """

    symmetry: str

    def _check(self) -> None:
        """Raise an error for an unknown symmetry.

        Raises:
            ValidationError:
                The symmetry is not one of the kinds of tensor.
        """
        if self.symmetry not in SymmetryKind:
            error_msg = (
                f"A tensor has one of the symmetries {', '.join(SymmetryKind)}, such as Tensor('traceless'), "
                f'but it is {self.symmetry!r}.'
            )
            raise ValidationError(error_msg)
