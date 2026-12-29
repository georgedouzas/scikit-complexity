"""Define the element whose states and constants its subclass declares."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import copy
import inspect
import numbers
from collections.abc import Mapping
from dataclasses import replace
from typing import Annotated, Any, ClassVar, Self, cast, get_args, get_origin

import numpy as np
from sage.all__sagemath_symbolics import CC, RR, ZZ
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sklearn.base import clone

from ..._tags import Tags
from ...errors import ValidationError
from ...types import MatrixGroup, PowerSeries, Subshift
from ..base import BaseComponent, _Constant, _State
from ..spaces import BaseSpace, CellSpace, NetworkSpace
from ._base import BaseElement

RESERVED = ('label', 'n_members', 'space', 'values', 'on', 'states', 'constants', 'laws', 'components')
MEMBERS = 'n_members'
VALUE_MAPPINGS = ('states', 'constants', 'values')
BOOLEAN = FiniteEnumeratedSet([0, 1])
LINKS = ('edges', 'hyperedges')
RESERVED_MEANINGS = {
    'n_members': 'number of members',
    'space': 'space of the members',
    'values': 'mapping of values by name',
    'states': 'mapping of states by name',
    'constants': 'mapping of constants by name',
    'on': 'part of a network space that holds one member each',
}


class GenericElement(BaseElement):
    """A generic element, the values of a thing or a group that the engine compiles.

    It is the base of `Element`, which a user builds, and of the elements the engine declares from data. It reads its
    values from `states`, `constants`, and `values`, and with `n_members` among them or as an argument it holds a group
    of members with values of their own. Members whose values change by agent rules, Python functions run for each
    member at each step, act as agents, and their values may be any Python object. Its values are given by name, such
    as the height of a ball in `states={'x': 10.0}`, so the engine reads every kind of element the same way.

    Read more in the user guide, under Elements.

    Args:
        label:
            The name of the element, unique among the components of its system, such as `'rabbits'`.

    Attributes:
        default_visual_:
            How the element is drawn by default, the `_visual` of its class.

    See Also:
        BaseElement: The base of every element.
        Element: The element a user builds, which is a system.

    Examples:
        >>> from skcomplex.components.elements import BaseElement
        >>> from skcomplex.systems import Element
        >>> isinstance(Element('ball', states={'x': 10.0}), BaseElement)
        True
    """

    _law_classes: ClassVar[tuple[type, ...]] = ()

    states: Mapping[str, object] | None = None
    """The states by name with their start values, or `None` for none."""

    constants: Mapping[str, object] | None = None
    """The constants by name with their values, or `None` for none."""

    values: Mapping[str, object] | None = None
    """Values by name whose kind the laws decide, or `None` for none."""

    _declared_states: frozenset[str] = frozenset()

    _declared_constants: frozenset[str] = frozenset()

    n_members: int | None = None
    """The number of members, each with its own values, or `None` for one."""

    space: BaseSpace | None = None
    """The space of the members, or `None` for the space of the system."""

    on: object = None
    """The part of a network space that holds one member each, or `None` for every site."""

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the params of the element, with each entry of its values when deep.

        An entry of `states`, `constants`, or `values` whose name is a Python identifier is listed under its own name,
        so a system lists it as `<element>__<name>` and `set_params(ball__x=2.0)`, grid searches, and sweeps reach it. A
        primed or past value, such as `"x'"` or `'x[-1]'`, is no identifier and stays inside its mapping. An entry that
        has the name of an argument is not listed twice.

        Args:
            deep:
                Whether to add the params of nested estimators and the entries of the values.

        Returns:
            params:
                The params by name.

        Examples:
            >>> from skcomplex.systems import Element
            >>> params = Element('ball', states={'x': 10.0, "x'": 3.0}).get_params()
            >>> params['x'], "x'" in params
            (10.0, False)
        """
        params = super().get_params(deep=deep)
        if deep:
            entries = self._get_value_entries()
            params.update({name: value for name, value in entries.items() if name not in params})
        return params

    def set_params(self, **params: object) -> Self:
        """Set params of the element and entries of its values by name.

        An entry takes its new value in a new mapping, so the mapping the user gave never changes, as `clone` of
        scikit-learn leaves the arguments of an estimator unchanged. A new mapping is set first, so the output of
        `get_params` is accepted as it is.

        Args:
            **params:
                The new values, by the name of a param or of an entry of the values, such as `x=2.0`.

        Returns:
            self:
                The element.

        Examples:
            >>> from skcomplex.systems import Element
            >>> states = {'x': 10.0}
            >>> Element('ball', states=states).set_params(x=2.0).states, states
            ({'x': 2.0}, {'x': 10.0})
        """
        arguments = super().get_params(deep=True)
        mappings = [name for name in VALUE_MAPPINGS if name in params]
        if mappings:
            super().set_params(**{name: params[name] for name in mappings})
        holders = self._get_entry_holders()
        changed = {name: value for name, value in params.items() if name in holders and name not in arguments}
        rest = {name: value for name, value in params.items() if name not in changed and name not in mappings}
        super().set_params(**rest)
        for name, value in changed.items():
            holder = holders[name]
            super().set_params(**{holder: {**(self._get_mappings()[holder] or {}), name: value}})
        return self

    def _get_mappings(self) -> dict[str, Mapping[str, object] | None]:
        """Return the states, the constants, and the values, by the name of their argument."""
        return {'states': self.states, 'constants': self.constants, 'values': self.values}

    def _get_entry_holders(self) -> dict[str, str]:
        """Return the mapping of every entry whose name is an identifier, by entry."""
        holders: dict[str, str] = {}
        for holder, mapping in self._get_mappings().items():
            if isinstance(mapping, Mapping):
                holders.update({name: holder for name in mapping if isinstance(name, str) and name.isidentifier()})
        return holders

    def _get_value_entries(self) -> dict[str, object]:
        """Return the entries of the values whose names are Python identifiers."""
        mappings = self._get_mappings()
        return {
            name: cast('Mapping[str, object]', mappings[holder])[name]
            for name, holder in self._get_entry_holders().items()
        }

    def _get_given_values(self) -> dict[str, object]:
        """Return the states, constants, and values given by name, without `n_members`."""
        given: dict[str, object] = {}
        for mapping in self._get_mappings().values():
            if isinstance(mapping, Mapping):
                given.update(mapping)
        given.pop(MEMBERS, None)
        return given

    def _get_compiled(self) -> BaseComponent:
        """Return the element the engine compiles, with its values and on its cells."""
        if not isinstance(self.space, CellSpace) and self.states is None and self.constants is None:
            return self
        compiled = copy.copy(self)
        given = {**(self.states or {}), **(self.constants or {})}
        if self.states is not None or self.constants is not None:
            compiled.values = self._get_given_values() or None
            compiled._declared_states = frozenset(name for name in self.states or {} if name != MEMBERS)
            compiled._declared_constants = frozenset(name for name in self.constants or {} if name != MEMBERS)
            compiled.states = compiled.constants = None
            compiled.n_members = cast('int | None', given.get(MEMBERS, self.n_members))
        if isinstance(self.space, CellSpace):
            cells = self.space if self.space.space is None else clone(self.space).prepare()
            if self.space.space is not None and cells.size_ is None:
                raise cells._get_unlinked_error()
            compiled.space, compiled.on = self.space.space, self.space._get_on()
        return compiled

    def _check(self) -> None:
        """Raise an error for a reserved name that holds a value of another kind.

        Raises:
            ValidationError:
                `n_members` is not a number of members, `space` is not a space, or `values` is not a mapping, as when a
                subclass stores a quantity of its own under a reserved name.
        """
        super()._check()
        n_members = self.n_members
        checks = {
            'n_members': (
                n_members,
                n_members is None
                or (isinstance(n_members, numbers.Integral) and not isinstance(n_members, bool) and n_members >= 1),
            ),
            'space': (self.space, self.space is None or isinstance(self.space, BaseSpace)),
            'values': (self.values, self.values is None or isinstance(self.values, Mapping)),
            'states': (self.states, self.states is None or isinstance(self.states, Mapping)),
            'constants': (self.constants, self.constants is None or isinstance(self.constants, Mapping)),
        }
        for name, (value, valid) in checks.items():
            if not valid:
                error_msg = (
                    f'Element {self.label!r} has {name} = {value!r}, but {name} is the '
                    f'{RESERVED_MEANINGS[name]}. The names {", ".join(RESERVED)} are reserved, so rename the value, '
                    f'such as half_side for the half side of a table.'
                )
                raise ValidationError(error_msg)

    def _prepare(self, context: BaseSpace | None = None) -> None:
        """Set `default_visual_`, checking that the cells of the element are on a network.

        Args:
            context:
                The space the element inherits from its system, which an element on cells and no space of its own
                sits on.

        Raises:
            ValidationError:
                The cells of the element are no part of a network space.
        """
        super()._prepare(context)
        self._check_on(self.space if self.space is not None else context)

    def _get_tags(self) -> Tags:
        """Return the tags of the element, with the tags of its space when it has one.

        A field on a phase space thus asks for a solver that supports phase spaces, as a group on it does, and an
        element on a mesh needs the extra of the mesh.
        """
        tags = super()._get_tags()
        if not isinstance(self.space, BaseSpace):
            return tags
        space = self.space.get_tags()
        tags = replace(tags, extras=tags.extras | space.extras)
        held = tags.system_tags
        if held is None or space.system_tags is None:
            return tags
        return replace(tags, system_tags=replace(held, space=space.system_tags.space))

    def _check_on(self, space: BaseSpace | None) -> None:
        """Raise an error for cells that are no part of a network space.

        A value named `on` that the element declares as its own state or constant names no place. The space is the
        element's own, or else that of its system.
        """
        if isinstance(type(self)._get_annotated_declarations().get('on'), _State | _Constant):
            return
        on = self.on
        if on is None or (isinstance(space, NetworkSpace) and (on in LINKS or on in clone(space).prepare().graphs_)):
            return
        if not isinstance(on, str):
            error_msg = (
                f'Element {self.label!r} has on = {on!r}, but on is the part of a network space that holds one member '
                f'each. The names {", ".join(RESERVED)} are reserved, so rename the value, such as closed for a switch.'
            )
            raise ValidationError(error_msg)
        error_msg = (
            f'Element {self.label!r} sits on the cells {on!r}, which need a network space, but its system gives '
            f'{space!r}. Give the element or its system a network, such as '
            "Element('links', states={'sign': 1}, space=network.get_cells('edges'))."
        )
        raise ValidationError(error_msg)

    @staticmethod
    def _get_domain_of(annotation: object, value: object) -> object:
        """Return the domain of a value from its annotation or its Python type.

        A value without an annotation, such as one given through `values`, takes the domain of its type, so `3` is an
        integer and `0.5 + 1j` is complex. The annotation `object` says nothing of the kind, so a value annotated so,
        such as a point that may be one number or an array of complex numbers, also takes the domain of its type, and so
        does a value of one of several types, such as `float | Sequence[float]`. A subshift, such as `Annotated[int,
        Subshift(Neighborhood('lattice', {'offsets': ((0,), (1,))}), ((1, 1),))]`, is the domain of the cells of a
        lattice whose configurations hold no forbidden word.
        """
        if get_origin(annotation) is Annotated:
            for item in get_args(annotation)[1:]:
                if isinstance(item, set | frozenset):
                    return FiniteEnumeratedSet(sorted(item, key=str))
                allowed = hasattr(item, '__contains__') and not isinstance(item, str | MatrixGroup)
                if allowed or isinstance(item, Subshift | PowerSeries):
                    return item
            annotation = get_args(annotation)[0]
        annotated = isinstance(annotation, type) and annotation not in {inspect.Parameter.empty, object}
        kind = annotation if annotated else type(value)
        if kind is bool:
            return BOOLEAN
        if kind is int:
            return ZZ
        if kind is complex or (isinstance(kind, type) and issubclass(kind, np.complexfloating)):
            return CC
        return RR

    def _get_domain_tags(self) -> frozenset[str]:
        """Return the domain tags of the states of the element.

        An element that declares no states has the domains of all its numeric values, since the laws of the system
        decide which of them are states, such as `boolean` for `opinion: Annotated[int, {0, 1}] = 0`.
        """
        if self._get_own_declarations():
            return super()._get_domain_tags()
        params = self.get_params(deep=False)
        values = {name: params.get(name) for name in self._get_hints()}
        values |= {name: value for name, value in self._get_given_values().items() if name.isidentifier()}
        hints = self._get_hints()
        domains = {
            _State(domain=self._get_domain_of(hints.get(name, inspect.Parameter.empty), value))._get_domain_tag()
            for name, value in values.items()
            if isinstance(value, numbers.Number | list | np.ndarray)
        }
        return frozenset(domain for domain in domains if domain is not None)

    def _get_hints(self) -> dict[str, object]:
        """Return the type hint of every value argument by name, in their order.

        The hints are the annotations of the arguments of the class, such as `Annotated[float, Quantity('energy')]`,
        from which the kind, the allowed values, the quantity, and the period of each value are read. A generic subclass
        that takes its values through `values` gives their hints here instead, and the arguments it leaves out, such as
        the allowed values themselves, are no values.
        """
        parameters = inspect.signature(type(self)).parameters
        shared = type(self)._shared_arguments
        return {
            name: parameter.annotation
            for name, parameter in parameters.items()
            if name not in RESERVED and name not in shared
        }

    @classmethod
    def _get_view(cls) -> type | None:
        """Return the class of the views of the element's agents.

        The result is `None` for the engine's plain view. An agent element names a subclass of the engine's `AgentView`
        that annotates its states and constants, such as `class WordView(AgentView): count: float`, so its rules read
        them with checked types.
        """
        return None
