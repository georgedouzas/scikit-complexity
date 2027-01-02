"""Define the interaction whose laws read and change values by path."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import copy
import inspect
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, clone

from ...errors import ValidationError
from ...types import VALUE_READER, Declaration, PerMember
from ..base import BaseComponent, _RoleBinding
from ..laws import DynamicLaw
from ..laws.terms import BaseTerm
from ..laws.utils._counts import _Count, _Links
from ..spaces import BaseNeighborhood, BaseSpace, CellSpace, Neighborhood
from ._base import CELL_POSITIONS, PACKAGE, BaseInteraction

ALONG_PARAMS = {
    'edges': ('layer',),
    'hyperedges': ('size',),
    'partition': ('size',),
    'neighborhoods': (),
    'pairs': ('layer',),
}
CREATED = 'created'
CREATED_PATH = re.compile(r"""get_value\(\s*(['"])(?P<head>\w+)[.'"][^)]*\bat\s*=\s*['"]created['"]""")
PAIR_START = 'i'
MATRIX_AXES = 2
MIN_SIZE = 2
PAIR_ROLES = ('first', 'second')
TIME = 't'


class GenericInteraction(BaseInteraction):
    """A generic interaction, the laws of a function that the engine compiles.

    It is the base of `Interaction`, which a user builds. Its `laws` is a function of the system view that returns the
    laws, which read every value by path with `get_value`, and its `constants` are the values its laws read as its own,
    such as the growth rate `r` of fish in `constants={'r': 0.5}`. With a space of cells it runs its laws once per cell.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'predation'`.

    See Also:
        BaseInteraction: The base of every interaction.
        Interaction: The interaction a user builds, which is a system.

    Examples:
        >>> from skcomplex.components.interactions import BaseInteraction
        >>> from skcomplex.systems import Interaction
        >>> isinstance(Interaction('growth', constants={'r': 0.5}), BaseInteraction)
        True
    """

    states: Mapping[str, object] | None = None
    """The states of the interaction by name with their start values, or `None` for none."""

    constants: Mapping[str, object] | None = None
    """The constants of the interaction by name, or `None` for none."""

    laws: Callable[[SimpleNamespace], Sequence[BaseTerm]] | None = None
    """The function of the system view that returns the laws, or `None` for none."""

    space: BaseSpace | BaseNeighborhood | None = None
    """The cells the laws run over, or `None` for the members of the groups their paths name."""

    roles: Mapping[str, object] | None = None
    """The private bindings of the roles the compiler finds, by the name of the role, or `None`."""

    among: str | None = None
    """The group whose members sit at the ends of the cells, or `None`."""

    along: str | None = None
    """What the laws run along, or `None` for the elements of the roles."""

    along_params: Mapping[str, object] | None = None
    """The settings of `along`, or `None` for the defaults."""

    _on_sites: bool = False

    _on_edge_reads: bool = False

    within: Neighborhood | None = None
    """The neighbourhood of the pairs the laws run for, or `None` for no pairs."""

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
            >>> from skcomplex.systems import Interaction
            >>> Interaction('growth', constants={'r': 0.5}).get_params()['r']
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
            >>> from skcomplex.systems import Interaction
            >>> rates = {'r': 0.5}
            >>> Interaction('growth', constants=rates).set_params(r=1.0).constants, rates
            ({'r': 1.0}, {'r': 0.5})
        """
        arguments = super().get_params(deep=True)
        if 'constants' in params:
            super().set_params(constants=params['constants'])
        given = dict(self.constants) if isinstance(self.constants, Mapping) else {}
        changed = {name: value for name, value in params.items() if name in given and name not in arguments}
        rest = {name: value for name, value in params.items() if name not in changed and name != 'constants'}
        super().set_params(**rest)
        if changed:
            kept = {name: self._get_kept_entry(given[name], value) for name, value in changed.items()}
            self.constants = {**given, **kept}
        return self

    @staticmethod
    def _get_kept_entry(given: object, value: object) -> object:
        """Return a new value of an entry of `constants`, per member if the entry was."""
        return PerMember(given.role, value) if isinstance(given, PerMember) else value

    def _get_roles(self, *, single: bool = False) -> tuple[str, ...]:
        """Return the names of the arguments that bind elements, without `among`.

        `among` binds the members of a cell.
        """
        return tuple(name for name in super()._get_roles(single=single) if name != 'among')

    def _get_per_member_roles(self, roles: Collection[str]) -> dict[str, str]:
        """Return the role of every constant per member, by the name of the constant."""
        per_member: dict[str, str] = {}
        given = self.constants if isinstance(self.constants, Mapping) else {}
        for name, marker in given.items():
            if isinstance(marker, PerMember):
                per_member[name] = marker.role if marker.role in roles else self._get_participant_role(marker.role)
        return per_member

    def _get_marked_labels(self) -> tuple[str, ...]:
        """Return the labels of the groups that `PerMember` entries name, and no role."""
        given = self.constants if isinstance(self.constants, Mapping) else {}
        roles = {*(self.roles or {}), *self._get_roles()}
        return tuple(
            dict.fromkeys(
                marker.role for marker in given.values() if isinstance(marker, PerMember) and marker.role not in roles
            ),
        )

    def _get_shaping_arguments(self, declarations: Mapping[str, object]) -> set[str]:
        """Return the arguments whose groups size a constant per member.

        They include the arguments that the `PerMember` entries of `constants` name, such as `target` for
        `constants={'home': PerMember('target', homes)}`.
        """
        given = self.constants if isinstance(self.constants, Mapping) else {}
        params = self._get_compiled_params()
        marked = {marker.role for marker in given.values() if isinstance(marker, PerMember) and marker.role in params}
        return super()._get_shaping_arguments(declarations) | marked

    def _get_constant_entries(self) -> dict[str, object]:
        """Return the entries of `constants`, a constant per member by its values."""
        given = self.constants if isinstance(self.constants, Mapping) else {}
        return {name: value.value if isinstance(value, PerMember) else value for name, value in given.items()}

    def _get_law_params(self) -> dict[str, object]:
        """Return the arguments of the constructor, then the entries of `constants`."""
        return {**super()._get_law_params(), **self._get_constant_entries()}

    def _get_law_param(self, name: str) -> object:
        """Return an entry of `constants`, or else the constructor argument of a name."""
        entries = self._get_constant_entries()
        return entries[name] if name in entries else super()._get_law_param(name)

    def _find_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the numeric arguments and `constants` as constants, and the roles.

        The roles are those of `roles` and `among`. With `within`, `among` binds both members of a pair, `first` and
        `second`. An entry of `constants` given as `PerMember` is a constant per member of its role, as a constructor
        argument annotated with `PerMember` is.
        """
        declared = dict(super()._find_declared())
        arguments = [name for name, (_, fields) in declared.items() if fields['kind'] == 'role' and name != 'among']
        entries = self._get_constant_entries()
        for name, role in self._get_per_member_roles({*(self.roles or {}), *arguments}).items():
            if name in entries:
                declared[name] = (entries[name], self._get_per_member_fields(entries[name], role))
        for name, binding in (self.roles or {}).items():
            if name != CREATED:
                declared[name] = (binding, {'kind': 'role'})
        if self.along == 'pairs' and self.among is not None:
            declared[PAIR_START] = (self.among, {'kind': 'role'})
        elif self.among is not None and self.within is not None:
            for name in set(PAIR_ROLES) - set(arguments):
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
        pair = self.within is not None and role in PAIR_ROLES and role not in self._get_roles()
        if self.among is not None and (role == 'among' or pair):
            return self.among
        return super()._get_binding(role)

    @classmethod
    def _get_law_sources(cls, law: Callable[..., object]) -> list[str]:
        """Return the source of a law function and of every function it reaches.

        It reaches them by name or closure, at any depth, and through the methods it calls on an object it reaches,
        such as `self._get_duplicate(s)` in a lambda that a system builds.

        The functions of the library itself are left out, since none of them reads a position.
        """
        pending, seen, sources = [law], set(), []
        while pending:
            function = pending.pop()
            if id(function) in seen:
                continue
            seen.add(id(function))
            source = cls._get_source(function)
            if source is None:
                continue
            try:
                names = inspect.getclosurevars(function)
            except (OSError, TypeError, ValueError):
                continue
            sources.append(source)
            reached = list({**names.nonlocals, **names.globals}.values())
            for holder in list(reached):
                owner = holder if inspect.isclass(holder) or inspect.ismodule(holder) else type(holder)
                for attribute in names.unbound:
                    method = inspect.getattr_static(owner, attribute, None)
                    reached.append(getattr(method, '__func__', method))
            pending.extend(
                value for value in reached if inspect.isfunction(value) and not value.__module__.startswith(PACKAGE)
            )
        return sources

    def _get_cell_heads(self) -> tuple[str, ...]:
        """Return the groups the laws name when they read only the member of a cell.

        Such laws read no end of the cell, so the group they name, the group on the nodes, gives the cells.
        """
        reads = self._get_read_paths()
        return tuple(dict.fromkeys(head for head, _, at in reads if at in CELL_POSITIONS))

    def _get_cells(self) -> BaseSpace | BaseNeighborhood | None:
        """Return the cells the laws run over, the space of the interaction.

        A subclass whose laws always run over one kind of cell returns its view, such as
        `CellSpace(kind='partition', params={'size': self.size})`, built from its params when it is compiled.
        """
        return self.space

    def _get_created_group(self) -> str | None:
        """Return the group the laws read at `created`, or `None`.

        It is the group a jump creates a member of.

        Only laws whose source, or that of a function they call, names `created` are probed, so the probe runs for the
        interactions that create members. A probe that stops before the read, at a value it cannot give, leaves the
        group the source names, such as `nodes` in `get_value('nodes', at='created')`.
        """
        law = self.laws if callable(self.laws) else type(self)._prepare
        sources = self._get_law_sources(law)
        if not any(f"'{CREATED}'" in text or f'"{CREATED}"' in text for text in sources):
            return None
        probed = next((head for head, _, at in self._get_read_paths() if at == CREATED), None)
        named = (match.group('head') for text in sources for match in CREATED_PATH.finditer(text))
        return probed if probed is not None else next(named, None)

    def _get_compiled(self) -> BaseComponent:
        """Return the interaction the engine compiles, its cells as bindings.

        A space of cells or a neighbourhood binds the group that the laws read at the positions of a cell, so the
        engine runs the laws along the cells as it runs those of `along` and `within`. The group read at `created`
        is the group a jump creates a member of. Pairs that create a member bind the group read at their start `i`,
        and with none, the laws run once per step for one pair.
        """
        space = self._get_cells()
        compiled = copy.copy(self)
        created = None if self._get_binding(CREATED) is not None else self._get_created_group()
        if created is not None:
            compiled.roles = {**(self.roles or {}), CREATED: created}
        if not isinstance(space, CellSpace | BaseNeighborhood):
            return self if created is None else compiled
        compiled.space = None
        cell_groups = self._get_cell_groups()
        groups = cell_groups or self._get_cell_heads()
        compiled._on_edge_reads = not cell_groups and bool(groups)
        if isinstance(space, CellSpace) and space._get_kind() == 'pairs' and compiled._get_binding(CREATED) is not None:
            starts = [head for head, _, at in self._get_read_paths() if at == PAIR_START]
            groups = tuple(dict.fromkeys(starts))
        pairs = self._get_pair_groups() if isinstance(space, BaseNeighborhood) else {}
        if len(set(pairs.values())) > 1:
            compiled.roles = {**(compiled.roles or {}), **pairs}
        elif compiled.among is None and groups:
            compiled.among = groups[0]
        if isinstance(space, BaseNeighborhood):
            compiled.within = space
            return compiled
        if space.space is not None:
            clone(space).prepare()
            space._check_hyperedges()
        else:
            space._check()
        along, settings = space._get_along()
        compiled.along, compiled.along_params = along, settings or None
        compiled._on_sites = along is None and not groups
        return compiled

    def _get_grouped(self, groups: Sequence[str]) -> GenericInteraction:
        """Return the interaction with the group of its cells, given the groups of sites.

        Laws on a view of cells that name no group, such as laws given as a list, run among the one group on the sites
        of the system. With several such groups, or pairs whose jump creates a member, the interaction stays as it is.

        Args:
            groups:
                The labels of the elements with one member per site of the space of the system.

        Returns:
            The interaction among the group of its cells, or the interaction itself.
        """
        runs_on_cells = self.along is not None or self.within is not None
        creates = self.along == 'pairs' and self._get_binding(CREATED) is not None
        if self._on_sites and len(groups) == 1 and not self.roles and not self._get_participants():
            grouped = copy.copy(self)
            grouped.roles = {'target': groups[0]}
            return grouped
        moves = self._on_edge_reads and self.among not in groups
        if (self.among is not None and not moves) or not runs_on_cells or len(groups) != 1 or creates:
            return self
        grouped = copy.copy(self)
        grouped.among = groups[0]
        return grouped

    def _get_pair_groups(self) -> dict[str, str]:
        """Return the groups of the two members of a pair, by the position the laws read."""
        if self.roles or set(PAIR_ROLES) & set(self._get_roles()):
            return {}
        pairs = {at: head for head, _, at in self._get_read_paths() if at in PAIR_ROLES}
        return pairs if set(pairs) == set(PAIR_ROLES) else {}

    def _check(self) -> None:
        """Raise an error for laws or groups the interaction cannot take.

        Raises:
            ValidationError:
                `laws` is no function, `along` or a key of `along_params` is unknown, a size is no whole number of at
                least two, or groups come without `among`.
        """
        if self.laws is not None and not callable(self.laws):
            error_msg = (
                f'The laws of {self.label!r} are {self.laws!r}. Give a function of the system view that returns the '
                "laws, such as `laws=lambda system: [DynamicLaw(target=system.get_value('fish.n', order=1), "
                "rate=system.get_value('fish.n'))]`."
            )
            raise ValidationError(error_msg)
        self._check_cells()
        self._check_constants()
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
                f'Interaction {self.label!r} has constants = {self.constants!r}. Give a dict of its constants by '
                "name, such as constants={'r': 0.5}."
            )
            raise ValidationError(error_msg)
        taken = {*inspect.signature(type(self)).parameters, *(self.roles or {}), TIME}
        for name, value in self._get_constant_entries().items():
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
            error_msg = (
                f'{self.label!r} runs on groups of members, but its laws name no group and the system has none or '
                "several on its sites. Read the group by path, such as s.get_value('nodes.x', at='member')."
            )
            raise ValidationError(error_msg)
        if self.along == 'pairs' and self.among is None and CREATED not in (self.roles or {}):
            error_msg = (
                f'{self.label!r} runs on pairs of nodes, but its laws name no group and the system has none or several '
                "on its sites. Read the group by path, such as s.get_value('nodes', at='i'), or the group of a created "
                "node at 'created'."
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
            view = SimpleNamespace(**{VALUE_READER: getattr(context, VALUE_READER)})
            self.laws_ = [self._get_on_context(law, view, context) for law in self.laws(view)]
            self._check_pair_laws()

    @staticmethod
    def _get_on_context(law: BaseTerm, view: SimpleNamespace, context: SimpleNamespace) -> BaseTerm:
        """Return a law that targets the view as one that targets the namespace it reads."""
        if getattr(law, 'target', None) is not view:
            return law
        if isinstance(law, BaseEstimator):
            return copy.copy(law).set_params(target=context)
        return BaseInteraction._get_replaced(law, target=context)

    def _get_placeholder_roles(self) -> dict[str, str]:
        """Return the roles whose groups hold the members drawn or created by jumps."""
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
