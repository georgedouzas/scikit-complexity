"""Define the space of positions combined with extra axes, such as velocity."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import numpy as np
from sklearn.base import clone

from ...errors import PhaseSpaceTooLargeError, ValidationError
from ...types import Axis
from ._lattice import LatticeSpace

DEFAULT_LIMIT = 2**26
AXIS_SIZE = 5


class PhaseSpace(LatticeSpace):
    """A space of positions combined with extra axes, such as velocity.

    Each site pairs one position with one cell of every extra axis, so a density can vary over position and a trait
    together, such as the 64 positions and 128 velocities of
    `PhaseSpace(LatticeSpace(64), [('v', 128, -6.0, 6.0, False)])`. Every extra axis is the tuple
    `(name, size, low, high, periodic)`, which cuts the range from `low` to `high` into `size` cells of equal width
    and joins its two ends when it is periodic, as an angle does. The position axes come first and keep the walls
    of the lattice, and a field on the space takes the discretization of the lattice. Gas molecules are followed over
    position and velocity, bacteria over position and swimming direction, and cells over position and age.

    Read more in the user guide, under Spaces.

    Args:
        position:
            The lattice of the positions.

        axes:
            The class axes, each a tuple `(name, size, low, high, periodic)` of the name that laws read its coordinate
            by, the number of cells, the ends of the range, and whether the two ends are joined rather than edges
            without flux.

        limit:
            The largest number of sites of the space.

        label:
            The name of the space in its system, such as `'grid'`.

    Attributes:
        position_:
            The prepared copy of the lattice of the positions.

        coordinates_:
            The coordinate of every cell of every class axis, at the cell centres, by the name of the axis.

        position_axes_:
            The indices of the position axes among the axes of the product.

        class_axes_:
            The index of every class axis among the axes of the product, by its name.

        position_size_:
            The number of positions.

        axes_periodic_:
            Whether the edges of every axis of the product are joined.

    Raises:
        ValidationError:
            The position is no square lattice, or an axis is no tuple of five items, has a name that is no identifier
            or that another axis has, a size that is no positive integer, or an empty range.

        PhaseSpaceTooLargeError:
            The product has more sites than the limit.

    See Also:
        LatticeSpace: Holds the positions alone.

    Examples:
        >>> from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
        >>> space = PhaseSpace(LatticeSpace(64), [('v', 128, -6.0, 6.0, False)]).prepare()
        >>> space.size_, space.shape_
        (8192, (64, 128))
    """

    _space_tag: ClassVar[str] = 'phase space'

    def __init__(
        self,
        position: LatticeSpace,
        axes: Sequence[Axis],
        *,
        limit: int = DEFAULT_LIMIT,
        label: str = 'space',
    ) -> None:
        super().__init__(
            position.shape,
            geometry=position.geometry,
            boundary=position.boundary,
            discretization=position.discretization,
            scheme=position.scheme,
            scheme_params=position.scheme_params,
            symmetry=position.symmetry,
            fill=position.fill,
            spacing=position.spacing,
            label=label,
        )
        self.position = position
        self.axes = axes
        self.limit = limit

    def _prepare(self, context: None = None) -> None:
        """Set the shape, the size, the spacings, the coordinates, and the site positions.

        The facts of the lattice base, which the space takes from its position, are replaced by those of the phase
        space.

        Args:
            context:
                Nothing, since a space is prepared alone.
        """
        super()._prepare(context)
        self.position_ = clone(self.position).prepare()
        position = self.position_
        self.position_size_ = position.size_
        self.position_axes_ = tuple(range(position.n_dim_))
        self.class_axes_ = {name: position.n_dim_ + index for index, (name, *_) in enumerate(self.axes)}
        self.shape_ = (*position.shape_, *(int(size) for _, size, *_ in self.axes))
        self.n_dim_ = len(self.shape_)
        self.size_ = int(np.prod(self.shape_, dtype=object))
        if self.size_ > self.limit:
            error_msg = f'{self._get_owner()} would take {self.size_} sites, above its limit of {self.limit}.'
            raise PhaseSpaceTooLargeError(error_msg)
        widths = [(high - low) / size for _, size, low, high, _ in self.axes]
        self.spacings_ = (*position.spacings_, *widths)
        self.coordinates_ = {
            name: low + (np.arange(size) + 0.5) * width
            for (name, size, low, _, _), width in zip(self.axes, widths, strict=True)
        }
        self.positions_ = np.indices(self.shape_).reshape(self.n_dim_, -1).T * np.asarray(self.spacings_)
        self.axes_periodic_ = tuple(self._get_axis_boundary(axis) == 'periodic' for axis in range(self.n_dim_))
        self.periodic_ = all(self.axes_periodic_)
        self.default_visual_ = 'image'

    def _get_axis_boundary(self, axis: int) -> str:
        """Return the edges of an axis.

        They are those of the position lattice or those of the class axis.
        """
        if axis < self.position_.n_dim_:
            return self._get_edges()
        _, _, _, _, periodic = self.axes[axis - self.position_.n_dim_]
        return 'periodic' if periodic else 'reflecting'

    def _check(self) -> None:
        """Raise an error for a position that is no square lattice, or bad class axes.

        Raises:
            ValidationError:
                The position is no square lattice, or an axis is invalid, named in the message.
        """
        if type(self.position) is not LatticeSpace or self.position.geometry != 'square':
            error_msg = f'The position of {self._get_owner()} must be a square lattice, but it is {self.position!r}.'
            raise ValidationError(error_msg)
        super()._check()
        self._check_axes()

    def _check_axes(self) -> None:
        """Raise an error for no class axes or for an axis it cannot cut into cells.

        An axis is a tuple of five items with a name, a positive size, and a range that is not empty.
        """
        if not self.axes:
            error_msg = (
                f'{self._get_owner()} has one or more class axes, each a tuple (name, size, low, high, periodic), '
                'but `axes` is empty.'
            )
            raise ValidationError(error_msg)
        for axis in self.axes:
            if not isinstance(axis, tuple) or len(axis) != AXIS_SIZE:
                error_msg = (
                    f'The axis {axis!r} in `axes` of {self._get_owner()} is no tuple (name, size, low, high, '
                    'periodic).'
                )
                raise ValidationError(error_msg)
            name, size, low, high, _ = axis
            if not isinstance(name, str) or not name.isidentifier():
                error_msg = (
                    f'The name of an axis in `axes` of {self._get_owner()} must be an identifier, but it is {name!r}.'
                )
                raise ValidationError(error_msg)
            if isinstance(size, bool) or int(size) != size or size < 1:
                error_msg = (
                    f'The axis {name!r} in `axes` of {self._get_owner()} has a positive number of cells, but its size '
                    f'is {size!r}.'
                )
                raise ValidationError(error_msg)
            if not low < high:
                error_msg = (
                    f'The axis {name!r} in `axes` of {self._get_owner()} runs from {low} to {high}. Give a low below '
                    'the high.'
                )
                raise ValidationError(error_msg)
        names = [name for name, *_ in self.axes]
        if len(set(names)) != len(names):
            error_msg = f'The class axes in `axes` of {self._get_owner()} must have distinct names, not {names}.'
            raise ValidationError(error_msg)

    def _copy_with_edges(self, boundary: str, fill: float) -> PhaseSpace:
        """Return the sites of the space with other edges of its position axes.

        The class axes keep theirs.
        """
        position = LatticeSpace(self.position_.shape_, boundary=boundary, fill=fill, spacing=self.position_.spacings_)
        return PhaseSpace(position, self.axes, limit=self.limit).prepare()
