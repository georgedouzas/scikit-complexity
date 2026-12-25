"""Avalanches shared by the physics scripts.

They are the toppling that relaxes the sites of a sandpile.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from sage.all__sagemath_symbolics import Expression

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import relax
from skcomplex.components.spaces import BaseNeighborhood, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.types import Array, Role

RELAXATIONS = ('redistribute', 'reset', 'random')
NEIGHBORS = ('fixed', 'random')


class TopplingInteraction(Interaction):
    """Cascade of the members whose state reaches a threshold.

    These members relax and pass shares to their neighbours. At every step the drive changes the state, and then every
    member whose state reaches `threshold` relaxes, all at once, until no member does. In the relaxation
    `'redistribute'` a relaxing member loses `threshold` and each of its neighbours gains `share`. In the relaxation
    `'reset'` a relaxing member falls to 0 and each of its neighbours gains `share` times the state it relaxed from. In
    the relaxation `'random'` a relaxing member loses `threshold` in parcels of `share`, and every parcel goes to one of
    its neighbours drawn at random. Neighbours outside a fixed boundary take no share, so it leaves the system, and the
    relaxation `'random'` treats every lattice as bounded. With `neighbors='random'`, the neighbours of a relaxing
    member are drawn afresh at every relaxation: every parcel of `share` goes to a member drawn uniformly among all
    members with the probability `conservation` and leaves the system otherwise, the random neighbour rule of the
    mean-field sandpile. Every cascade is recorded as an event with its size, the number of relaxations, its duration,
    and its area.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group on the nodes or sites.

        state:
            The name of the state of the members.

        threshold:
            The value of the state at which a member relaxes, fixed during a run.

        share:
            What a neighbour of a relaxing member gains, an amount, a fraction of the state in the relaxation `'reset'`,
            or the amount of one parcel in the relaxation `'random'`, fixed during a run.

        relaxation:
            `'redistribute'`, `'reset'`, or `'random'`.

        drive:
            A function `f(values, *, random, **kwargs)` of the array of the states, the random generator of the
            simulation, and the other keywords of a rule of an `UpdateLaw`, that returns the states after the drive of
            a step, or `None` for no drive. A cascade with a drive draws numbers.

        neighborhood:
            The neighbourhood of the member itself first and its neighbours, or `None` for the von Neumann neighbourhood
            of a square lattice with its centre. A network takes `Neighborhood('adjacency', {'center': True})`, and the
            relaxation `'random'` takes a lattice neighbourhood.

        neighbors:
            `'fixed'` for the neighbourhood of the space, or `'random'` for members drawn afresh at every relaxation.

        conservation:
            The probability that a parcel sent to random neighbours stays in the system, unused with fixed neighbours.

    Raises:
        ValidationError:
            The relaxation or the neighbours are unknown, the drive is not callable, the neighbourhood leaves out the
            member itself, the relaxation `'random'` has no lattice neighbourhood, a threshold is not a whole number of
            parcels in the relaxation `'random'` or with random neighbours, random neighbours have the relaxation
            `'reset'`, or the conservation lies outside the unit interval.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (UpdateLaw,)

    def _get_draws(self) -> bool:
        """Return whether the cascade draws.

        It draws by parcels sent at random, or by a drive, which receives the generator.
        """
        return (
            super()._get_draws() or self.relaxation == 'random' or self.neighbors == 'random' or self.drive is not None
        )

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        threshold: float = 1.0,
        share: float = 0.0,
        relaxation: str = 'redistribute',
        drive: Callable[..., Array] | None = None,
        neighborhood: BaseNeighborhood | None = None,
        neighbors: str = 'fixed',
        conservation: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.threshold = threshold
        self.share = share
        self.relaxation = relaxation
        self.drive = drive
        self.neighborhood = neighborhood
        self.neighbors = neighbors
        self.conservation = conservation

    def _check_parcels(self) -> None:
        """Raise an error for a threshold that is not a whole number of parcels."""
        parcels = self.threshold / self.share if self.share > 0 else 0.0
        if parcels < 1 or not float(parcels).is_integer():
            error_msg = (
                f'The random cascade passes the threshold {self.threshold} in parcels of {self.share}. Give a positive '
                'share that divides the threshold.'
            )
            raise ValidationError(error_msg)

    def _check_random_neighbors(self) -> None:
        """Raise an error for random neighbours of the relaxation `'reset'`, a bad conservation, or broken parcels."""
        self._check_variant('neighbors', self.neighbors, NEIGHBORS, custom=True)
        if self.neighbors != 'random':
            return
        if self.relaxation == 'reset':
            error_msg = (
                "The cascade sends parcels to random neighbours, which the relaxation 'reset' does not pass. Use the "
                "relaxation 'redistribute' or 'random'."
            )
            raise ValidationError(error_msg)
        if not 0 <= self.conservation <= 1:
            error_msg = f'The cascade keeps parcels with the probability {self.conservation}. Give one in [0, 1].'
            raise ValidationError(error_msg)
        self._check_parcels()

    def _check_random(self) -> None:
        """Raise an error for a random cascade without lattice neighbours or whole parcels.

        The cascade needs a lattice neighbourhood and a whole number of parcels.
        """
        if self.relaxation != 'random':
            return
        lattice = isinstance(self.neighborhood, Neighborhood) and self.neighborhood.kind in ('lattice', 'radius')
        if self.neighborhood is not None and not lattice:
            error_msg = (
                f'The random cascade reads the neighbourhood {self.neighborhood!r}. Give it a lattice neighbourhood.'
            )
            raise ValidationError(error_msg)
        self._check_parcels()

    def _check(self) -> None:
        """Raise an error for a relaxation, drive, neighbourhood, or parcels it cannot take.

        Raises:
            ValidationError:
                The relaxation or the neighbours are unknown, the drive is not callable, the neighbourhood leaves out
                the member itself, the relaxation `'random'` has no lattice neighbourhood, the parcels are broken, or
                random neighbours have the relaxation `'reset'` or a conservation outside the unit interval.
        """
        super()._check()
        self._check_variant('relaxation', self.relaxation, RELAXATIONS, custom=True)
        if self.drive is not None and not callable(self.drive):
            error_msg = f'The drive of the cascade must be callable, but it is {self.drive!r}.'
            raise ValidationError(error_msg)
        if self.neighborhood is not None and not (
            isinstance(self.neighborhood, Neighborhood) and self.neighborhood._get_center()
        ):
            error_msg = (
                f'The cascade reads the neighbourhood {self.neighborhood!r}, which leaves out the member itself. Give '
                "it the setting `'center': True`."
            )
            raise ValidationError(error_msg)
        self._check_random()
        self._check_random_neighbors()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the cascade.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        target = self._get_symbolic(self._get_member(context, 'target'), context.t)
        self.laws_ = self._get_cascade(getattr(target, self.state))

    def _relax(self, threshold: float, share: float) -> Callable[..., Array]:
        """Return the rule of one relaxation of every member.

        The rule reads the state of the member first and the states of its neighbours.
        """
        if self.relaxation not in RELAXATIONS:
            raise self._get_variant_error(self.relaxation, 'relaxation', '_relax')
        reset = self.relaxation == 'reset'

        def relax(value: Array, *around: Array, **kwargs: object) -> Array:
            gains = sum((np.where(item >= threshold, share * (item if reset else 1.0), 0.0) for item in around), 0.0)
            relaxing = value >= threshold
            remaining = np.where(relaxing, 0.0, value) if reset else value - threshold * relaxing
            return np.asarray(remaining + gains, dtype=float)

        return relax

    def _scatter(self, neighborhood: BaseNeighborhood, threshold: float, share: float) -> Callable[..., Array]:
        """Return the drive that passes parcels of relaxing members to random neighbours.

        Every relaxing member passes its parcels to neighbours drawn at random, among the offsets of the neighbourhood
        in the dimensions of the lattice.
        """
        parcels = round(threshold / share)

        def scatter(values: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
            offsets = neighborhood._get_offsets(values.ndim) or ()
            steps = np.array([offset for offset in offsets if any(offset)])
            relaxing = np.argwhere(values >= threshold)
            following = values.copy()
            following[tuple(relaxing.T)] -= threshold
            moves = steps[random.integers(len(steps), size=parcels * len(relaxing))]
            targets = np.repeat(relaxing, parcels, axis=0) + moves
            inside = np.all((targets >= 0) & (targets < values.shape), axis=1)
            np.add.at(following, tuple(targets[inside].T), share)
            return following

        return scatter

    def _scatter_anywhere(self, threshold: float, share: float) -> Callable[..., Array]:
        """Return the rule that passes the parcels of relaxing members to members drawn among all.

        Every parcel stays with the probability `conservation` and goes to a member drawn uniformly, and leaves the
        system otherwise.
        """
        parcels, conservation = round(threshold / share), self.conservation

        def scatter(values: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
            following = np.array(values, dtype=float)
            flat = following.reshape(-1)
            relaxing = np.flatnonzero(flat >= threshold)
            flat[relaxing] -= threshold
            kept = random.binomial(parcels * relaxing.size, conservation)
            np.add.at(flat, random.integers(flat.size, size=kept), share)
            return following

        return scatter

    def _get_cascade(self, value: Expression) -> list[BaseTerm]:
        """Return the update of the state of the target, driven and relaxed until stable."""
        threshold, share = self.threshold, self.share
        drive = (
            []
            if self.drive is None
            else [DynamicLaw(target=value, update=self.drive, update_params={'arrays': True, 'stochastic': True})]
        )
        neighborhood = self.neighborhood
        if neighborhood is None:
            neighborhood = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
        if self.neighbors == 'random':
            rules: list[BaseTerm] = [
                DynamicLaw(
                    target=value,
                    update=self._scatter_anywhere(threshold, share),
                    update_params={'arrays': True, 'stochastic': True},
                ),
            ]
        elif self.relaxation == 'random':
            rules = [
                DynamicLaw(
                    target=value,
                    update=self._scatter(neighborhood, threshold, share),
                    update_params={'arrays': True, 'stochastic': True},
                ),
            ]
        else:
            rules = [
                DynamicLaw(
                    target=value,
                    update=self._relax(threshold, share),
                    update_params={'neighborhood': neighborhood},
                ),
            ]
        relaxation = relax(
            value,
            rules,
            lambda values: bool((values < threshold).all()),
            drive=drive,
            activity=lambda values: values >= threshold,
        )
        return [DynamicLaw(target=value, update=relaxation, label=self.label)]


__all__: list[str] = [
    'TopplingInteraction',
]
