"""Define the result of what a law or an interaction requires of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass, field

from .._role_binding import RoleBinding


@dataclass(frozen=True)
class RequirementsResult:
    """A result of `get_requirements`, what an interaction requires of the elements its roles bind.

    It names the role of every name of an interaction, with the states each reads, and the law classes the interaction
    may return, so a system can bind it before any law exists. The times and spaces its laws run in are in the tags of
    the laws, read with `get_tags`. A chemical reaction binds its reactants, a voter model its voters, and a flock its
    birds.

    Read more in the user guide, under Laws.

    Args:
        roles:
            The role of every name of an interaction, whose `states` hold the names of the states it reads.

        laws:
            The law classes an interaction may return, or empty when only running the interaction shows them.

    See Also:
        BaseInteraction: Returns the result of its roles and laws from `get_requirements`.

    Examples:
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> growth = Interaction('growth', roles={'target': 'rabbits'}, laws=lambda s: [RateLaw(s.target.n, 1.0)])
        >>> list(growth.get_requirements().roles), growth.get_requirements().laws
        (['target'], ())
    """

    roles: Mapping[str, RoleBinding] = field(default_factory=dict)
    laws: tuple[type, ...] = ()
