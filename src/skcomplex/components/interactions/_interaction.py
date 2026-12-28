"""Define the interaction whose laws run once for the elements its roles bind."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
from sklearn.base import clone

from ...errors import ValidationError
from ...types import Declaration
from ..base import BaseComponent, _RoleBinding
from ..laws import DynamicLaw
from ..laws.terms import BaseTerm
from ..laws.utils._counts import _Count, _Links
from ..spaces import BaseNeighborhood, BaseSpace, CellSpace, Neighborhood
from ._base import BaseInteraction

ALONG_PARAMS = {
    'edges': ('layer',),
    'hyperedges': ('size',),
    'partition': ('size',),
    'neighborhoods': (),
    'pairs': ('layer',),
}
CREATED = 'created'
PAIR_START = 'i'
MATRIX_AXES = 2
MIN_SIZE = 2
PAIR_ROLES = ('first', 'second')
TIME = 't'


class Interaction(BaseInteraction):
    """An interaction whose laws run once for the elements its roles bind.

    It states the laws that change the values of the elements its roles bind, such as gravity on a ball in
    `Interaction('gravity', roles={'target': 'ball'}, laws=lambda s: [DynamicLaw(target=s.target.x.diff(s.t, 2),
    rate=-9.81)])`. When a role binds a group, the laws run once for every member, as arrays. With `among` and `along`,
    they run once for every edge of a network and read `s.source` and `s.target`, the members at its two ends, or once
    for every hyperedge, random small group, or neighbourhood and read `s.member`, `s.others`, and `s.members`. With
    `within`, they run once for every pair of members closer than a radius and read `s.first` and `s.second`. A subclass
    takes its roles, typed `Role`, and its constants as arguments of its `__init__` and sets `laws_` in its `_prepare`.
    A rule written without a class takes its model constants in `constants`, as scikit-learn's `FunctionTransformer`
    takes `kw_args`, and its laws read them as `s.<name>`, such as the growth rate `r` of fish in
    `Interaction('growth', roles={'target': 'fish'}, constants={'r': 0.5}, laws=...)`. It states predation between two
    populations, a reaction between two chemicals, and an infection along the contacts of a network.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'predation'`.

        roles:
            The element each role binds, by the name of the role, such as `{'target': 'ball'}`, for a rule written
            without a class, or `None`.

        laws:
            The function of the namespace that returns the laws of a rule written without a class, such as `lambda s:
            [DynamicLaw(target=s.target.n.diff(s.t), rate=s.target.n)]`, the laws themselves when they read no element,
            or `None`.

        constants:
            The model constants of a rule written without a class, by name, such as `{'r': 0.5}`, or `None`. A
            constant is a number, or a list or an array of numbers. The laws read it as `s.<name>`, the functions of
            whole arrays of an `UpdateTerm` receive it by keyword, and a system lists it as `<label>__<name>`, so
            `set_params(growth__r=1.0)`, grid searches, and sweeps reach it.

        per_member:
            The role whose members an entry of `constants` holds one value for, by the name of the entry, such as
            `{'e': 'target'}` for the ethical concern of every consumer, or `None` for entries of one value. Such an
            entry is a constant per member, as an argument annotated with `PerMember('target')` is: a law reads the
            value of its own member as `s.e`, an array of one row per member gives every member a vector, and a rule
            reads the value of one agent with `system.get_constant('e', agent)`.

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

        space:
            The cells the laws run over, or `None` for the members of the groups their paths name. A space of cells,
            such as `network.get_cells('edges', layer='contacts')`, runs them once per cell, and the laws read the
            members of a cell with `get_value(path, at=position)`: `'source'` and `'target'` on edges, and `'member'`,
            `'others'`, and `'members'` on hyperedges, neighbourhoods, and partitions. A
            `Neighborhood('radius', {'radius': r})` runs them once per pair of members closer than `r`, read at
            `'first'` and `'second'`. The group at a position is the one the path names.

        within:
            A `Neighborhood('radius', {'radius': r})` for laws that run once for every pair of members of the roles
            `first` and `second` closer than `r`, which read `s.first` and `s.second` and give the laws of both, such as
            the repulsion of walkers of two crowds, or `None` for no pairs. With `among`, both members come from that
            group. The laws may give the energy of the pair as `StaticLaw(objective=V)` in place of its forces, and each
            member then feels the force `-dV/dx` on its position `x`.

    See Also:
        BaseInteraction: The base of every interaction.

    Examples:
        >>> from skcomplex.components.interactions import Interaction
        >>> growth = Interaction('growth', roles={'target': 'fish'}, constants={'r': 0.5})
        >>> growth.roles, growth.get_params()['r']
        ({'target': 'fish'}, 0.5)
    """

    def __init__(
        self,
        label: str,
        *,
        roles: Mapping[str, object] | None = None,
        laws: Callable[[SimpleNamespace], Sequence[BaseTerm]] | Sequence[BaseTerm] | None = None,
        constants: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
        among: str | None = None,
        along: str | None = None,
        along_params: Mapping[str, object] | None = None,
        within: Neighborhood | None = None,
        space: BaseSpace | BaseNeighborhood | None = None,
    ) -> None:
        super().__init__(label)
        self.roles = roles
        self.laws = laws
        self.constants = constants
        self.per_member = per_member
        self.among = among
        self.along = along
        self.along_params = along_params
        self.within = within
        self.space = space

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the params of the interaction, with each entry of `constants` when deep.

        An entry of `constants` is listed under its own name, so a system lists it as `<label>__<name>` and
        `set_params(growth__r=1.0)`, grid searches, and sweeps reach it.

        Args:
            deep:
                Whether to add the params of nested estimators and the entries of `constants`.

        Returns:
            params:
                The params by name.

        Examples:
            >>> from skcomplex.components.interactions import Interaction
            >>> Interaction('growth', roles={'target': 'fish'}, constants={'r': 0.5}).get_params()['r']
            0.5
        """
        params = super().get_params(deep=deep)
        if deep:
            params.update({name: value for name, value in self._get_constant_entries().items() if name not in params})
        return params

    def set_params(self, **params: object) -> Self:
        """Set params of the interaction and entries of `constants` by name.

        An entry of `constants` takes its new value in a new mapping, so the mapping the user gave never changes. A new
        `constants` is set first, so the output of `get_params` is accepted as it is.

        Args:
            **params:
                The new values, by the name of an argument or of an entry of `constants`, such as `r=1.0`.

        Returns:
            self:
                The interaction.

        Examples:
            >>> from skcomplex.components.interactions import Interaction
            >>> rates = {'r': 0.5}
            >>> Interaction('growth', constants=rates).set_params(r=1.0).constants, rates
            ({'r': 1.0}, {'r': 0.5})
        """
        arguments = super().get_params(deep=True)
        if 'constants' in params:
            super().set_params(constants=params['constants'])
        entries = self._get_constant_entries()
        changed = {name: value for name, value in params.items() if name in entries and name not in arguments}
        rest = {name: value for name, value in params.items() if name not in changed and name != 'constants'}
        super().set_params(**rest)
        if changed:
            self.constants = {**entries, **changed}
        return self

    def _get_constant_entries(self) -> dict[str, object]:
        """Return the entries of `constants`, or none when it is no mapping."""
        return dict(self.constants) if isinstance(self.constants, Mapping) else {}

    def _get_law_params(self) -> dict[str, object]:
        """Return the arguments of the constructor, then the entries of `constants`."""
        return {**super()._get_law_params(), **self._get_constant_entries()}

    def _get_law_param(self, name: str) -> object:
        """Return an entry of `constants`, or else the constructor argument of a name."""
        constants = self.constants
        return constants[name] if isinstance(constants, Mapping) and name in constants else super()._get_law_param(name)

    def _find_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the numeric arguments and `constants` as constants, and the roles.

        The roles are those of `roles` and `among`. With `within`, `among` binds both members of a pair, `first` and
        `second`. An entry of `constants` that `per_member` names is a constant per member of its role, as a constructor
        argument annotated with `PerMember` is.
        """
        declared = dict(super()._find_declared())
        entries = self._get_constant_entries()
        per_member = self.per_member if isinstance(self.per_member, Mapping) else {}
        for name, role in per_member.items():
            if name in entries:
                declared[name] = (entries[name], self._get_per_member_fields(entries[name], role))
        for name, binding in (self.roles or {}).items():
            if name != CREATED:
                declared[name] = (binding, {'kind': 'role'})
        if self.along == 'pairs' and self.among is not None:
            declared[PAIR_START] = (self.among, {'kind': 'role'})
        elif self.among is not None and self.within is not None:
            for name in PAIR_ROLES:
                declared.setdefault(name, (self.among, {'kind': 'role'}))
        elif self.among is not None and 'among' not in declared and 'among' not in self._get_annotated_declarations():
            declared['among'] = (self.among, {'kind': 'role'})
        return declared

    def _get_per_member_fields(self, value: object, role: str) -> Declaration:
        """Return the declaration of an entry of `constants` held per member of a role.

        Its values are integers or reals, as the first number of the value is.
        """
        first = np.asarray(value).ravel()[0].item() if isinstance(value, list | np.ndarray) else value
        return {'kind': 'constant', 'domain': self._get_domain_of(first), 'shape': (role,)}

    @classmethod
    def _get_state_arguments(cls, role: _RoleBinding) -> tuple[str, ...]:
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
        if self.along == 'pairs' and role == PAIR_START:
            return self.among
        if self.among is not None and self.within is not None and role in PAIR_ROLES:
            return self.among
        return super()._get_binding(role)

    def _get_compiled(self) -> BaseComponent:
        """Return the interaction the engine compiles, its cells as bindings.

        A space of cells or a neighbourhood binds the group that the laws read at the positions of a cell, so the
        engine runs the laws along the cells as it runs those of `along` and `within`.
        """
        space = self.space
        if not isinstance(space, CellSpace | BaseNeighborhood):
            return self
        compiled = copy.copy(self)
        compiled.space = None
        groups = self._get_cell_groups()
        if compiled.among is None and groups:
            compiled.among = groups[0]
        if isinstance(space, BaseNeighborhood):
            compiled.within = space
            return compiled
        clone(space).prepare()
        along, settings = space._get_along()
        compiled.along, compiled.along_params = along, settings or None
        return compiled

    def _check(self) -> None:
        """Raise an error for roles, laws, or groups the interaction cannot take.

        Raises:
            ValidationError:
                A role of `roles` takes the name of an argument, `laws` is neither a function nor a list of laws,
                `along` or a key of `along_params` is unknown, a size is no whole number of at least two, or groups
                come without `among`.
        """
        arguments = {'label', 'roles', 'laws', 'constants', 'per_member', 'among', 'along', 'along_params', 'space'}
        clashes = sorted(set(self.roles or {}) & arguments)
        if clashes:
            error_msg = f'The role {clashes[0]!r} of {self.label!r} takes the name of an argument. Rename the role.'
            raise ValidationError(error_msg)
        if self.laws is not None and not callable(self.laws) and not isinstance(self.laws, list | tuple):
            error_msg = (
                f'The laws of {self.label!r} are {self.laws!r}. Give a function that takes the bound elements as '
                '`s` and returns the laws, such as '
                '`laws=lambda s: [DynamicLaw(target=s.target.n.diff(s.t), rate=s.target.n)]`.'
            )
            raise ValidationError(error_msg)
        self._check_cells()
        self._check_constants()
        self._check_per_member()
        self._check_along()
        super()._check()

    def _check_cells(self) -> None:
        """Raise an error for a space that gives no cells, or cells of several groups."""
        space = self.space
        if space is None or isinstance(space, BaseSpace | BaseNeighborhood):
            if isinstance(space, CellSpace | BaseNeighborhood) and len(set(self._get_cell_groups())) > 1:
                error_msg = (
                    f'The laws of {self.label!r} read the cells of {", ".join(map(repr, self._get_cell_groups()))}. '
                    'A space of cells holds the members of one group, so read every position of the same group.'
                )
                raise ValidationError(error_msg)
            return
        error_msg = (
            f'Interaction {self.label!r} has space = {space!r}. Give the cells its laws run over, such as '
            "network.get_cells('edges'), or a Neighborhood."
        )
        raise ValidationError(error_msg)

    def _check_constants(self) -> None:
        """Raise an error for `constants` that is no mapping, or a bad name or value."""
        if self.constants is None:
            return
        if not isinstance(self.constants, Mapping):
            error_msg = (
                f'Interaction {self.label!r} has constants = {self.constants!r}. Give a dict of its model constants by '
                "name, such as constants={'r': 0.5}."
            )
            raise ValidationError(error_msg)
        taken = {*inspect.signature(type(self)).parameters, *(self.roles or {}), TIME}
        for name, value in self.constants.items():
            if not isinstance(name, str) or not name.isidentifier():
                error_msg = (
                    f'Interaction {self.label!r} has the constant {name!r} in constants. Name it by a Python '
                    "identifier, such as 'r'."
                )
                raise ValidationError(error_msg)
            if name in taken:
                error_msg = (
                    f'Interaction {self.label!r} has the constant {name!r} in constants, which is the name of an '
                    'argument, a role, or the time. Rename the constant.'
                )
                raise ValidationError(error_msg)
            if not self._is_constant_value(value):
                error_msg = (
                    f'Interaction {self.label!r} has the constant {name!r} = {value!r} in constants. Give a number, '
                    'or a list or an array of numbers.'
                )
                raise ValidationError(error_msg)

    def _check_per_member(self) -> None:
        """Raise an error for `per_member` that is no mapping or names an unknown name."""
        if self.per_member is None:
            return
        if not isinstance(self.per_member, Mapping):
            error_msg = (
                f'Interaction {self.label!r} has per_member = {self.per_member!r}. Give a dict from the name of an '
                "entry of constants to the role whose members it has a value for, such as per_member={'e': 'target'}."
            )
            raise ValidationError(error_msg)
        entries = self._get_constant_entries()
        roles = [name for name, fields in self.get_declarations().items() if fields['kind'] == 'role']
        for name, role in self.per_member.items():
            if name not in entries:
                error_msg = (
                    f'Interaction {self.label!r} has the entry {name!r} in per_member, which is not in constants. Its '
                    f'constants are: {", ".join(entries) or "none"}.'
                )
                raise ValidationError(error_msg)
            if role not in roles:
                error_msg = (
                    f'Interaction {self.label!r} gives {name!r} one value per member of the role {role!r}, which it '
                    f'does not have. Its roles are: {", ".join(roles) or "none"}.'
                )
                raise ValidationError(error_msg)

    @staticmethod
    def _is_constant_value(value: object) -> bool:
        """Return whether a value is a number or an array of numbers."""
        if BaseInteraction._is_numeric(value):
            return True
        if not isinstance(value, list | np.ndarray):
            return False
        try:
            array = np.asarray(value)
        except ValueError:
            return False
        return array.ndim >= MATRIX_AXES and array.size > 0 and np.issubdtype(array.dtype, np.number)

    def _check_along(self) -> None:
        """Raise an error for an unknown `along` or a bad setting of it."""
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
        if self.along == 'pairs' and self.among is None and CREATED not in (self.roles or {}):
            error_msg = (
                f'{self.label!r} runs along pairs of nodes. Name their group with `among`, or the group of a created '
                "node with `roles={'created': ...}`."
            )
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
            self._check_pair_laws()

    def _get_placeholder_roles(self) -> dict[str, str]:
        """Return the roles whose groups `s.j` and `s.created` hold members of."""
        created = CREATED in (self.roles or {})
        placeholders = {CREATED: CREATED} if created else {}
        if self.along == 'pairs':
            placeholders['j'] = PAIR_START if self.among is not None else CREATED
        if self.along == 'pairs' and self.among is not None:
            placeholders['k'] = PAIR_START
        if self.along == 'edges' and self.among is not None:
            placeholders['j'] = 'among'
        return placeholders

    def _check_pair_laws(self) -> None:
        """Raise an error for a law along pairs that changes values, not the network."""
        if self.along != 'pairs':
            return
        for law in self.laws_:
            jumps = dict(law.get_params(deep=False)['jumps'] or {}) if isinstance(law, DynamicLaw) else {}
            params = law.get_params(deep=False) if isinstance(law, DynamicLaw) else {}
            others = [key for key in ('rate', 'noise', 'update', 'increment', 'events') if params.get(key) is not None]
            structural = all(
                isinstance(jump.get('change'), Mapping)
                and any(isinstance(key, _Count | _Links) for key in jump['change'])
                for jump in jumps.values()
            )
            if not isinstance(law, DynamicLaw) or others or not jumps or not structural:
                error_msg = (
                    f'{self.label!r} runs along pairs, whose laws are jumps of a `DynamicLaw` that add edges or change '
                    'the network. Write a law that changes values in an interaction of the roles it changes.'
                )
                raise ValidationError(error_msg)

    def _get_request_settings(self) -> dict[str, object]:
        """Return the settings of the network changes the laws fire, the layer of pairs."""
        layer = self._get_along_setting('layer')
        return {'layer': layer} if self.along == 'pairs' and layer is not None else {}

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

    def _get_within(self) -> Neighborhood | None:
        """Return the neighbourhood of the pairs the laws run for, or `None` for no pairs."""
        return self.within

    def _get_layer(self) -> str | None:
        """Return the layer of the edges the laws run along, or `None`."""
        layer = self._get_along_setting('layer')
        return str(layer) if self._runs_on_edges() and layer is not None else None

    def _get_grouping(self) -> tuple[str, int, str] | None:
        """Return the kind, size, and reduction of the groups `along` names, or `None`."""
        if self.along == 'partition':
            return ('partition', int(str(self._get_along_setting('size'))), 'sum')
        if self.along == 'neighborhoods':
            return ('neighborhood', 0, 'sum')
        return None
