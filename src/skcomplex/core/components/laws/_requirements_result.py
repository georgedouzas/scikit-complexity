"""Define the result of what a law or an interaction requires of a system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from dataclasses import dataclass, field

from .._role_binding import RoleBinding


@dataclass(frozen=True)
class RequirementsResult:
    """A result of `get_requirements`, what laws require of a system.

    It names the classes of time and of space the laws run in, such as the continuous time of
    `RateLaw.get_requirements()` or the discrete time of an `UpdateLaw`, and an empty field accepts any class. A law
    class returns it before any law exists, so a system can say which laws fit its time and its space. With `sites`, a
    law that reads sites also runs on any other space with sites, such as the graph of a group that a system package
    defines. An interaction adds what each of its roles needs and the law classes it returns, which are empty for a
    law. A chemical reaction needs continuous time, a cellular automaton a lattice, and a voter model any space of
    sites.

    Read more in the user guide, under Laws.

    Args:
        time:
            The classes of time the laws run in, such as continuous time alone, or empty when they run in any.

        space:
            The classes of space the laws run in, such as `(LatticeSpace,)`, or empty when they run in any.

        sites:
            Whether a law also runs on any other space with sites.

        roles:
            The role of every name of an interaction, whose `states` hold the names of the states it reads, or empty
            for a law.

        laws:
            The law classes an interaction may return, or empty for a law and when only running the interaction shows
            them.

    See Also:
        BaseLaw: Returns the result of its class from `get_requirements`.
        BaseInteraction: Returns the result of its roles and laws from `get_requirements`.

    Examples:
        >>> from skcomplex.core.components.laws import RequirementsResult
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> needs = RequirementsResult(space=(LatticeSpace,), sites=True)
        >>> needs.sites, needs.time, needs.roles
        (True, (), {})
    """

    time: tuple[type, ...] = ()
    space: tuple[type, ...] = ()
    sites: bool = False
    roles: Mapping[str, RoleBinding] = field(default_factory=dict)
    laws: tuple[type, ...] = ()
