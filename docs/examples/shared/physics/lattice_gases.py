"""Lattice gases.

In the HPP and FHP gases, particles move along the directions of a lattice and collide.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.spaces import Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.types import Array, Role

DIRECTIONS = 6


CHANNELS = tuple(f'n{direction}' for direction in range(DIRECTIONS))


SITE = Neighborhood('lattice', {'offsets': ((0, 0),)})


TRIANGULAR = Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal'})


HEAD_ON = (0b001001, 0b010010, 0b100100)


TRIPLES = (0b010101, 0b101010)


TURN_PROBABILITY = 0.5


SQUARE_DIRECTIONS = 4


SQUARE_CHANNELS = tuple(f'n{direction}' for direction in range(SQUARE_DIRECTIONS))


SQUARE_STEPS = ((0, 1), (1, 0), (0, -1), (-1, 0))


ARRIVALS = Neighborhood('lattice', {'offsets': tuple((-row, -column) for row, column in SQUARE_STEPS)})


SQUARE_HEAD_ON = {0b0101: 0b1010, 0b1010: 0b0101}


GEOMETRIES = ('square', 'triangular')


def _rotated(code: int, turns: int) -> int:
    """Return the occupation code of a site with every particle turned.

    Every particle turns by a number of sixths of a turn.
    """
    turns %= DIRECTIONS
    return ((code << turns) | (code >> (DIRECTIONS - turns))) & (2**DIRECTIONS - 1)


def _collisions() -> npt.NDArray[np.intp]:
    """Return the occupation code after a collision.

    The code is given for every code and for both choices of the turn of a pair.
    """
    codes = np.arange(2**DIRECTIONS)
    following = np.stack([codes, codes], axis=1)
    for code in HEAD_ON:
        following[code] = (_rotated(code, 1), _rotated(code, -1))
    for code in TRIPLES:
        following[code] = _rotated(code, 1)
    return following.astype(np.intp)


COLLISIONS = _collisions()


class LatticeGasCollisionInteraction(Interaction):
    """Collisions of the particles at every site of a lattice gas.

    On the square lattice of the HPP gas, a site with exactly two particles of opposite directions turns them by a
    quarter turn. On the triangular lattice of the FHP-I gas, head-on pairs turn by a sixth of a turn to either side
    with equal probability, and symmetric triples turn by a sixth of a turn. Every other site keeps its particles, so
    collisions conserve the number of particles and their momentum at every site.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose channels are `n0`, `n1`, and so on.

        geometry:
            The lattice of the gas, `'square'` for HPP or `'triangular'` for FHP-I.

    Raises:
        ValidationError:
            The geometry is not `'square'` or `'triangular'`.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, geometry: str = 'square') -> None:
        super().__init__(label)
        self.target = target
        self.geometry = geometry

    @staticmethod
    def _collide_square(*channels: Array, **kwargs: object) -> tuple[Array, ...]:
        """Return the HPP channels after every head-on pair turns by a quarter turn.

        This is the only collision.
        """
        codes = np.sum(
            [np.asarray(channel, dtype=np.intp) << direction for direction, channel in enumerate(channels)],
            axis=0,
        )
        following = codes.copy()
        for before, after in SQUARE_HEAD_ON.items():
            following = np.where(codes == before, after, following)
        return tuple(((following >> direction) & 1).astype(float) for direction in range(SQUARE_DIRECTIONS))

    @staticmethod
    def _collide_triangular(*channels: Array, random: Array, **kwargs: object) -> tuple[Array, ...]:
        """Return the channels after the collisions of FHP-I at every site.

        The collisions are the head-on and symmetric three-particle ones.
        """
        codes = sum(np.asarray(channel, dtype=np.intp) << direction for direction, channel in enumerate(channels))
        following = COLLISIONS[codes, (random < TURN_PROBABILITY).astype(np.intp)]
        return tuple(((following >> direction) & 1).astype(float) for direction in range(DIRECTIONS))

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The geometry is not `'square'` or `'triangular'`.
        """
        super()._check()
        if self.geometry not in GEOMETRIES:
            error_msg = f'Unknown lattice gas geometry {self.geometry!r}. Use one of {", ".join(GEOMETRIES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the collision rule of the channels of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        if self.geometry == 'square':
            channels = tuple(getattr(context.target, name) for name in SQUARE_CHANNELS)
            self.laws_ = [
                DynamicLaw(
                    target=channels,
                    update=self._collide_square,
                    update_params={'neighborhood': SITE},
                    label=self.label,
                ),
            ]
        else:
            channels = tuple(getattr(context.target, name) for name in CHANNELS)
            law = DynamicLaw(
                target=channels,
                update=self._collide_triangular,
                update_params={'neighborhood': SITE, 'stochastic': True},
                label=self.label,
            )
            self.laws_ = [law]


class LatticeGasPropagationInteraction(Interaction):
    """Propagation of every particle of a lattice gas to the neighbouring site along its direction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose channels are `n0`, `n1`, and so on.

        geometry:
            The lattice of the gas, `'square'` for HPP or `'triangular'` for FHP-I.

    Raises:
        ValidationError:
            The geometry is not `'square'` or `'triangular'`.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, geometry: str = 'square') -> None:
        super().__init__(label)
        self.target = target
        self.geometry = geometry

    @staticmethod
    def _propagate_square(*columns: Array, **kwargs: object) -> tuple[Array, ...]:
        """Return the channels of the HPP gas after every particle moves one site.

        Every particle moves along its direction.
        """
        return tuple(columns[SQUARE_DIRECTIONS * direction + direction] for direction in range(SQUARE_DIRECTIONS))

    @staticmethod
    def _propagate_triangular(*columns: Array, **kwargs: object) -> tuple[Array, ...]:
        """Return the channels after every particle moves one site along its direction."""
        return tuple(columns[DIRECTIONS * direction + (direction + 3) % DIRECTIONS] for direction in range(DIRECTIONS))

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The geometry is not `'square'` or `'triangular'`.
        """
        super()._check()
        if self.geometry not in GEOMETRIES:
            error_msg = f'Unknown lattice gas geometry {self.geometry!r}. Use one of {", ".join(GEOMETRIES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propagation rule of the channels of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        if self.geometry == 'square':
            channels = tuple(getattr(context.target, name) for name in SQUARE_CHANNELS)
            self.laws_ = [
                DynamicLaw(
                    target=channels,
                    update=self._propagate_square,
                    update_params={'neighborhood': ARRIVALS},
                    label=self.label,
                ),
            ]
        else:
            channels = tuple(getattr(context.target, name) for name in CHANNELS)
            self.laws_ = [
                DynamicLaw(
                    target=channels,
                    update=self._propagate_triangular,
                    update_params={'neighborhood': TRIANGULAR},
                    label=self.label,
                ),
            ]


class ParticleCountInteraction(Interaction):
    """Count of the particles at every site, the sum of its channels.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose value `density` holds the count.

        channels:
            The names of the channels of a site.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, channels: Sequence[str] = SQUARE_CHANNELS) -> None:
        super().__init__(label)
        self.target = target
        self.channels = channels

    @staticmethod
    def _count(*channels: Array, **kwargs: object) -> Array:
        """Return the number of particles at every site."""
        return np.sum(channels, axis=0)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the count of the particles of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        reads = tuple(getattr(context.target, name) for name in self.channels)
        law = DynamicLaw(
            target=context.target.density,
            update=self._count,
            update_params={'neighborhood': SITE, 'reads': reads},
            label=self.label,
        )
        self.laws_ = [law]
