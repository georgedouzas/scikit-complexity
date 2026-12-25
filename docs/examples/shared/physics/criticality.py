"""Self-organized criticality systems.

The module covers sandpiles and forest fires.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace

import numpy as np

from shared.physics.avalanches import TopplingInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseNeighborhood, BaseSpace, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.types import Array, Role

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


BURNING = 2


class ForestElement(Element):
    """Sites of the Drossel-Schwabl forest fire.

    Every site is empty at 0, a tree at 1, or burning at 2.

    A `FireInteraction` grows trees on empty sites, sets them on fire from a burning neighbour or from lightning, and
    empties burning sites.

    Args:
        label:
            The label of the site or the lattice of sites.

        cover:
            The initial cover, 0, 1, or 2, or one cover per site.

        space:
            The lattice or network of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, cover: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.cover = cover


class AvalancheInteraction(TopplingInteraction):
    """Slowly driven sandpile.

    Every step drops one grain on a random site, and the full sites topple in avalanches.

    A site that holds `threshold` grains topples. In the relaxation `'redistribute'` it sends one grain to each of its
    neighbours, as in the Bak-Tang-Wiesenfeld sandpile, and in the relaxation `'random'` every grain goes to a neighbour
    drawn at random, as in the Manna sandpile. Grains that topple over a fixed edge leave the pile, and every avalanche
    is recorded as an event under the label of the interaction.

    Args:
        label:
            The label of the interaction and of its avalanche events.

        target:
            The path of the lattice group of sites.

        state:
            The name of the state that holds the grains.

        threshold:
            The number of grains at which a site topples.

        relaxation:
            `'redistribute'` or `'random'`.

        neighbors:
            `'fixed'` for the neighbours of the lattice, or `'random'` for sites drawn afresh at every toppling.

        conservation:
            The probability that a grain sent to a random site stays in the pile, unused with fixed neighbours.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'height',
        threshold: int = 4,
        relaxation: str = 'redistribute',
        neighbors: str = 'fixed',
        conservation: float = 1.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            state=state,
            threshold=threshold,
            share=1,
            relaxation=relaxation,
            drive=self._drop_grain,
            neighbors=neighbors,
            conservation=conservation,
        )

    @staticmethod
    def _drop_grain(heights: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
        """Return the heights with one grain added on a random site."""
        following = heights.copy()
        following[tuple(random.integers(size) for size in heights.shape)] += 1
        return following


class FireInteraction(Interaction):
    """Stochastic rule of the Drossel-Schwabl forest fire.

    The cover is 0 for empty, 1 for a tree, and 2 for burning.

    Every step a tree catches fire from a burning neighbour or from lightning with the probability `lightning`, a
    burning site becomes empty, and a tree grows on an empty site with the probability `growth`.
    The rule, labelled `fire`, records every fire as a `fire` event, the burning sites connected in space and time.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the lattice or network of sites.

        growth:
            The probability that a tree grows on an empty site per step, fixed during a run.

        lightning:
            The probability that lightning strikes a tree per step, fixed during a run.

        neighborhood:
            The neighbours a fire spreads to, the von Neumann neighbourhood of a square lattice, the six neighbours of
            a triangular lattice, or the neighbours of a node, each with the site itself.

    Raises:
        ValidationError:
            A probability is outside `[0, 1]`.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        growth: float = 0.05,
        lightning: float = 0.0001,
        neighborhood: BaseNeighborhood = NEAREST,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.growth = growth
        self.lightning = lightning
        self.neighborhood = neighborhood

    def _check(self) -> None:
        """Raise an error for a probability outside the unit interval.

        Raises:
            ValidationError:
                The growth or the lightning is outside `[0, 1]`, named in the message.
        """
        super()._check()
        for name, value in (('growth', self.growth), ('lightning', self.lightning)):
            if not 0 <= value <= 1:
                error_msg = f'The {name} of {self._get_owner()} is {value!r}. Give a probability in [0, 1].'
                raise ValidationError(error_msg)

    def _burn(self, cover: Array, *around: Array, random: Array, **kwargs: object) -> Array:
        """Return the covers after trees catch fire, fires burn out, and trees grow."""
        burning = np.any(np.stack(around) == BURNING, axis=0) if around else np.zeros(np.shape(cover), dtype=bool)
        ignites = burning | (random < self.lightning)
        tree = np.where(ignites, float(BURNING), 1.0)
        empty = np.where(random < self.growth, 1.0, 0.0)
        return np.where(cover == BURNING, 0.0, np.where(cover == 1, tree, empty))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the covers of the target.

        Args:
            context:
                The namespace of the target and the time `t`.
        """
        super()._prepare(context)
        cover = context.target.cover
        self.laws_ = [
            DynamicLaw(
                target=cover,
                update=self._burn,
                update_params={
                    'neighborhood': self.neighborhood,
                    'stochastic': True,
                    'activity': where(cover == BURNING, 1, 0),
                },
                label='fire',
            ),
        ]
