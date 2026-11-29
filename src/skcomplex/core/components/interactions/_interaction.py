"""Define the interaction whose laws run once for the elements its roles bind."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

from ...errors import ValidationError
from .._declared_variable import _DeclaredVariable
from .._role_spec import RoleSpec
from ..laws import BaseLaw
from ..spaces import RadiusNeighborhood
from ._base import BaseInteraction

ALONG_PARAMS = {'edges': ('layer',), 'hyperedges': ('size',), 'partition': ('size',), 'neighborhoods': ()}
MIN_SIZE = 2
PAIR_ROLES = ('first', 'second')


class Interaction(BaseInteraction):
    """An interaction whose laws run once for the elements its roles bind.

    It states the laws that change the values of the elements its roles bind, such as gravity on a ball in
    `Interaction('gravity', roles={'target': 'ball'}, laws=lambda s: [RateLaw(s.target.x.diff(s.t, 2), -9.81)])`. When a
    role binds a group, the laws run once for every member, as arrays. With `among` and `along`, they run once for every
    edge of a network and read `s.source` and `s.target`, the members at its two ends, or once for every hyperedge,
    random small group, or neighbourhood and read `s.member`, `s.others`, and `s.members`. With `within`, they run once
    for every pair of members closer than a radius and read `s.first` and `s.second`. A subclass takes its roles, typed
    `Role`, and its parameters as arguments of its `__init__` and sets `laws_` in its `_prepare`. It states predation
    between two populations, a reaction between two chemicals, and an infection along the contacts of a network.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'predation'`.

        roles:
            The element each role binds, by the name of the role, such as `{'target': 'ball'}`, for a rule written
            without a class, or `None`.

        laws:
            The function of the namespace that returns the laws of a rule written without a class, such as
            `lambda s: [RateLaw(s.target.n.diff(s.t), s.target.n)]`, the laws themselves when they read no element, or
            `None`.

        among:
            The group whose members sit at the ends of the edges, such as `'people'`, or `None` to bind elements by
            their roles only. A subclass annotates it as a role, and a rule written without a class binds it as one.

        along:
            What the laws run along. `'edges'` runs them once for every edge of the network the group lives on,
            `'hyperedges'` once for every hyperedge, `'partition'` once for every member of every random group of the
            members, drawn anew at every step, and `'neighborhoods'` once for every member with the members around it.
            `None` runs them for the elements of the roles. On the edges, the laws read the member of an element that
            sits on them as `s.edge`, and on the hyperedges as `s.hyperedge`. Voters discuss in small groups that a
            partition draws, while the groups of hyperedges stay fixed by the network.

        along_params:
            The settings of `along`, or `None` for the defaults. `'edges'` takes `layer`, the layer of a network with
            several, such as `'contacts'`, or `None` for its graph. `'hyperedges'` takes `size`, the number of members
            of the hyperedges to run along, or `None` for every size. `'partition'` takes `size`, the number of members
            of every group, a whole number of at least 2, and the members left over form one smaller group.

        within:
            A `RadiusNeighborhood(r)` for laws that run once for every pair of members of the roles `first` and `second`
            closer than `r`, which read `s.first` and `s.second` and give the laws of both, such as the repulsion of
            walkers of two crowds, or `None` for no pairs. With `among`, both members come from that group. The laws may
            give the energy of the pair as `ObjectiveLaw(V)` in place of its forces, and each member then feels the
            force `-dV/dx` on its position `x`.

    See Also:
        BaseInteraction: The base of every interaction.
        TrainingInteraction: Trains the parameters of a nested system.

    Examples:
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> birth = Interaction('birth', roles={'target': 'fish'}, laws=lambda s: [RateLaw(s.target.n.diff(s.t), 1)])
        >>> birth.roles
        {'target': 'fish'}
    """

    def __init__(
        self,
        label: str,
        *,
        roles: Mapping[str, object] | None = None,
        laws: Callable[[SimpleNamespace], Sequence[BaseLaw]] | Sequence[BaseLaw] | None = None,
        among: str | None = None,
        along: str | None = None,
        along_params: Mapping[str, object] | None = None,
        within: RadiusNeighborhood | None = None,
    ) -> None:
        super().__init__(label)
        self.roles = roles
        self.laws = laws
        self.among = among
        self.along = along
        self.along_params = along_params
        self.within = within

    def _get_declared(self) -> Mapping[str, _DeclaredVariable]:
        """Return the numeric arguments as parameters, and `roles` and `among` as roles.

        With `within`, `among` binds both members of a pair, `first` and `second`.
        """
        declared = dict(super()._get_declared())
        for name, binding in (self.roles or {}).items():
            declared[name] = _DeclaredVariable(binding, RoleSpec())
        if self.among is not None and self.within is not None:
            for name in PAIR_ROLES:
                declared.setdefault(name, _DeclaredVariable(self.among, RoleSpec()))
        elif self.among is not None and 'among' not in declared and 'among' not in self._get_specs():
            declared['among'] = _DeclaredVariable(self.among, RoleSpec())
        return declared

    @classmethod
    def _get_state_arguments(cls, role: RoleSpec) -> tuple[str, ...]:
        """Return the arguments that name the states a role reads.

        The mapping `roles` of bindings names none.
        """
        return tuple(name for name in super()._get_state_arguments(role) if name != 'roles')

    def _get_binding(self, role: str) -> object:
        """Return what a role binds, from `roles` or from the argument of its name.

        Args:
            role:
                The name of the role.

        Returns:
            binding:
                The label, labels, or entries the role binds, or `None` when it binds nothing.
        """
        if self.roles is not None and role in self.roles:
            return self.roles[role]
        if self.among is not None and self.within is not None and role in PAIR_ROLES:
            return self.among
        return super()._get_binding(role)

    def _check_arguments(self) -> None:
        """Raise an error for roles, laws, or groups the interaction cannot take.

        Raises:
            ValidationError:
                A role of `roles` takes the name of an argument, `laws` is neither a function nor a list of laws,
                `along` or a key of `along_params` is unknown, a size is no whole number of at least two, or groups
                come without `among`.
        """
        clashes = sorted(set(self.roles or {}) & {'label', 'roles', 'laws', 'among', 'along', 'along_params'})
        if clashes:
            error_msg = f'The role {clashes[0]!r} of {self.label!r} takes the name of an argument. Rename the role.'
            raise ValidationError(error_msg)
        if self.laws is not None and not callable(self.laws) and not isinstance(self.laws, list | tuple):
            error_msg = (
                f'The laws of {self.label!r} are {self.laws!r}. Give a function that takes the bound elements as '
                '`s` and returns the laws, such as `laws=lambda s: [RateLaw(s.target.n.diff(s.t), s.target.n)]`.'
            )
            raise ValidationError(error_msg)
        self._check_along()
        super()._check_arguments()

    def _check_along(self) -> None:
        """Raise an error for an unknown `along`, a bad setting of `along_params`, or groups without `among`."""
        if self.along is None:
            if self.along_params is not None:
                error_msg = f'{self.label!r} has `along_params` but no `along`. Give what the laws run along.'
                raise ValidationError(error_msg)
            return
        if self.along not in ALONG_PARAMS:
            error_msg = f'{self.label!r} runs along {self.along!r}. Use one of {", ".join(ALONG_PARAMS)}.'
            raise ValidationError(error_msg)
        params = dict(self.along_params or {})
        unknown = sorted(set(params) - set(ALONG_PARAMS[self.along]))
        if unknown:
            accepted = ', '.join(ALONG_PARAMS[self.along]) or 'no settings'
            error_msg = (
                f'{self.label!r} has the unknown key {unknown[0]!r} in along_params. Along {self.along!r} takes '
                f'{accepted}.'
            )
            raise ValidationError(error_msg)
        size = params.get('size')
        sized = isinstance(size, int) and not isinstance(size, bool) and size >= MIN_SIZE
        if (self.along == 'partition' or size is not None) and not sized:
            error_msg = (
                f'{self.label!r} runs along {self.along!r} with the size {size!r}. Give a whole number of 2 or more, '
                f"such as along_params={{'size': 3}}."
            )
            raise ValidationError(error_msg)
        if self.along in {'partition', 'neighborhoods'} and self.among is None:
            error_msg = f'{self.label!r} runs along groups of members. Name their group with `among`.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of `laws` for a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        if self.laws is not None:
            self.laws_ = list(self.laws(context) if callable(self.laws) else self.laws)

    def _get_along_setting(self, name: str) -> object:
        """Return a setting of `along_params`, or `None` when it is not given."""
        return (self.along_params or {}).get(name)

    def _get_draws(self) -> bool:
        """Return whether the interaction draws, as it does along random groups."""
        return super()._get_draws() or self.along == 'partition'

    def _runs_on_edges(self) -> bool:
        """Return whether the interaction runs along edges."""
        return self.along == 'edges'

    def _runs_on_hyperedges(self) -> bool:
        """Return whether the interaction runs along the hyperedges of a network."""
        return self.along == 'hyperedges'

    def _get_hyperedge_size(self) -> int | None:
        """Return the size of the hyperedges the laws run along, or `None` for every size."""
        size = self._get_along_setting('size')
        return int(str(size)) if self._runs_on_hyperedges() and size is not None else None

    def _get_within(self) -> RadiusNeighborhood | None:
        """Return the neighbourhood of the pairs the laws run for, or `None` for no pairs."""
        return self.within

    def _get_layer(self) -> str | None:
        """Return the layer of the edges the laws run along, or `None` for the graph or no edges."""
        layer = self._get_along_setting('layer')
        return str(layer) if self._runs_on_edges() and layer is not None else None

    def _get_grouping(self) -> tuple[str, int, str] | None:
        """Return the kind, size, and reduction of the groups `along` names, or `None`."""
        if self.along == 'partition':
            return ('partition', int(str(self._get_along_setting('size'))), 'sum')
        if self.along == 'neighborhoods':
            return ('neighborhood', 0, 'sum')
        return None
