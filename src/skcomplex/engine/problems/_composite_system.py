"""Define the system that composes elements, interactions, and nested systems."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import copy
import functools
from collections.abc import Mapping, Sequence
from dataclasses import replace

from ..._tags import SystemTags, Tags, check_compatible
from ...base import BaseConfig
from ...components.base import BaseComponent
from ...components.elements import BaseElement
from ...components.interactions import BaseInteraction
from ...components.spaces import BaseSpace
from ...enums import TimeTag
from ...errors import RoleElementError, TagError, ValidationError
from ...types import Declaration, Observable


class CompositeSystem(BaseComponent[BaseSpace]):
    """A composite system, the elements, interactions, and nested systems as data.

    The engine compiles it, and a `System` builds it from its components. It lives on a space, in a time, and says
    nothing about how it runs. An interaction refers to an element by its path relative to the system that holds the
    interaction, so `forest/foxes` names the element `foxes` of the nested system `forest`. Its tags come from its
    components, and `prepare` rejects an element bound to a role that does not accept the domains of the states the role
    reads. It holds an epidemic, a food web, and a market alike.

    Read more in the user guide, under Extend the library.

    Attributes:
        system_:
            The system itself, prepared.

    See Also:
        System: Builds it from its components.

    Examples:
        >>> from skcomplex.core.engine.problems import CompositeSystem
        >>> CompositeSystem(time='discrete').prepare().time
        'discrete'
    """

    observables: Sequence[Observable] = ()

    system_: CompositeSystem

    def __init__(
        self,
        label: str = 'system',
        *,
        elements: Sequence[BaseElement] = (),
        interactions: Sequence[BaseInteraction] = (),
        systems: Sequence[CompositeSystem] = (),
        space: BaseSpace | None = None,
        time: str | None = None,
        solver: BaseConfig | None = None,
    ) -> None:
        """Store the label and the components of the system.

        Args:
            label:
                The label of the system, which names it when it is nested in another one.

            elements:
                The elements and groups.

            interactions:
                The interactions between the elements.

            systems:
                The nested systems, composites or system classes such as the ready-made systems of the catalog, each
                with a label of its own.

            space:
                The space the elements live on, which gives vector states their dimension, or `None` for none.

            time:
                The time the system evolves in, `'continuous'`, `'discrete'`, or `'static'`, or `None` to infer it
                from the laws.

            solver:
                The solver of the laws of the system, which a nested system keeps as it keeps its time, or `None` for
                the solver of the system that holds it.
        """
        super().__init__(label)
        self.elements = elements
        self.interactions = interactions
        self.systems = systems
        self.space = space
        self.time = time
        self.solver = solver

    def _get_components(self) -> list[BaseComponent]:
        """Return the components of the system."""
        around = [self.space] if self.space is not None else []
        return [*around, *self.elements, *self.interactions, *self.systems]

    def _check(self) -> None:
        """Raise an error for an unknown time."""
        super()._check()
        if self.time is not None and self.time not in tuple(TimeTag):
            error_msg = f'The time of {self._get_owner()} is {self.time!r}. Use one of {", ".join(TimeTag)}, or None.'
            raise ValidationError(error_msg)

    def _prepare(self, context: BaseSpace | None = None) -> None:
        """Prepare the space, the elements, the nested systems, and interactions."""
        self._check_declarations()
        space = self.space if self.space is not None else context
        if self.space is not None:
            self.space.prepare()
        for component in (*self.elements, *self.systems):
            component.prepare(space)
        for component in self.interactions:
            component._prepare_on(space)
        self._check_roles()
        self.system_ = self._get_composite()

    def _nests_classes(self) -> bool:
        """Return whether a nested system, at any depth, is a system class."""
        return any(not isinstance(system, CompositeSystem) or system._nests_classes() for system in self.systems)

    def _get_composite(self) -> CompositeSystem:
        """Return the system with the prepared composite of every nested system in place."""
        systems = [system.system_ for system in self.systems]
        if all(composite is system for composite, system in zip(systems, self.systems, strict=True)):
            return self
        composite = copy.copy(self)
        composite.systems = systems
        composite.system_ = composite
        composite._prepared = True
        return composite

    @staticmethod
    def _get_bound_labels(value: object) -> list[str]:
        """Return the paths of the elements a role binds."""
        entries = [value] if isinstance(value, str) else list(value) if isinstance(value, Sequence | Mapping) else []
        labels = [entry[0] if isinstance(entry, tuple) and entry else entry for entry in entries]
        return [label.partition('[')[0] for label in labels if isinstance(label, str)]

    def _find_element(self, path: str) -> BaseElement | None:
        """Return the element at a path relative to the system."""
        *scopes, label = path.split('/')
        system: CompositeSystem | None = self
        for scope in scopes:
            nested = next((item for item in system.systems if item.label == scope), None) if system else None
            system = nested.system_ if nested is not None and hasattr(nested, 'system_') else nested
        if system is None:
            return None
        return next((element for element in system.elements if element.label == label), None)

    def _check_roles(self) -> None:
        """Raise an error for a role bound to a state of a domain the role does not accept."""
        for interaction in self.interactions:
            for role, needs in interaction.get_requirements().roles.items():
                if not needs['domains']:
                    continue
                for path in self._get_bound_labels(interaction._get_binding(role)):
                    element = self._find_element(path)
                    if element is None:
                        continue
                    states = element.get_states() or self._get_parameter_states(element)
                    read = {name: states[name] for name in needs['states'] if name in states} or states
                    for name, declaration in read.items():
                        domain = declaration['domain_tag']
                        if domain is None or domain in needs['domains']:
                            continue
                        error_msg = (
                            f'The role {role!r} of {interaction.label!r} accepts the domains '
                            f'{", ".join(needs["domains"])}, but the element {path!r} bound to it has the state '
                            f'{name!r} of the domain {domain!r}.'
                        )
                        raise RoleElementError(error_msg)

    @staticmethod
    def _get_parameter_states(element: BaseElement) -> dict[str, Declaration]:
        """Return the declarations of the parameters of an element, by name."""
        declarations = element.get_declarations()
        return {name: fields for name, fields in declarations.items() if fields['kind'] == 'parameter'}

    @staticmethod
    def _join_tag(name: str, components: Mapping[str, BaseComponent], joining: frozenset[str]) -> frozenset[str]:
        """Return the values of the time or the space that components agree on."""
        held = {label: component.get_tags().system_tags for label, component in components.items()}
        valued = {
            label: getattr(item, name) for label, item in held.items() if item is not None and getattr(item, name)
        }
        if not valued:
            return frozenset()
        joined: frozenset[str] = functools.reduce(frozenset.intersection, valued.values())
        if joined:
            return joined
        if all(values & joining for values in valued.values()):
            return joining
        labels = list(valued)
        for index, one in enumerate(labels):
            for other in labels[index + 1 :]:
                check_compatible(components[one], components[other])
        error_msg = (
            f'The components {", ".join(map(repr, labels))} share no {name}. Give the system a {name} that joins them, '
            f'or bind components of one {name}.'
        )
        raise TagError(error_msg)

    @staticmethod
    def _get_own_space(own: BaseSpace | None) -> frozenset[str]:
        """Return the space a system has of its own, empty without one."""
        held = own.get_tags().system_tags if own is not None else None
        return frozenset() if held is None else frozenset(held.space)

    def _get_tags(self) -> Tags:
        """Return the tags derived from the components.

        The space is `'none'` for a system without any space, and the extras are those every component needs.

        Returns:
            tags:
                The tags of the system.

        Raises:
            TagError:
                Two components disagree on the time or the space, and the system has none of its own that joins them.
        """
        held = self._get_joined_tags()
        held = held if held.space else replace(held, space=frozenset({'none'}))
        return Tags('system', system_tags=held, extras=self._get_extras())

    def _get_extras(self) -> frozenset[str]:
        """Return the extras its components and its nested systems need."""
        own = [component for component in (self.space, *self.elements, *self.interactions) if component is not None]
        extras = frozenset[str]().union(*(component.get_tags().extras for component in own))
        return extras.union(*(system._get_extras() for system in self.systems))

    def _get_joined_tags(self) -> SystemTags:
        """Return the joined system tags of the components, with no space of its own."""
        parts: dict[str, BaseComponent] = {element.label: element for element in self.elements}
        parts |= {interaction.label: interaction for interaction in self.interactions}
        components = {label: tags for label, part in parts.items() if (tags := part.get_tags().system_tags) is not None}
        nested = []
        for system in self.systems:
            tags = system._get_joined_tags()
            nested.append(replace(tags, randomness='stochastic') if system._get_draws() else tags)
        nested_time = frozenset[str]().union(*(item.time for item in nested))
        nested_space = frozenset[str]().union(*(item.space for item in nested))
        own_time = frozenset({self.time}) if self.time is not None else frozenset[str]()
        time = own_time or self._join_tag('time', parts, nested_time)
        space = self._get_own_space(self.space) or self._join_tag('space', parts, nested_space)
        every = [*components.values(), *nested]
        laws = [item.laws for item in every]
        forms = [item.law_forms for item in every]
        randomness = {item.randomness for item in every}
        stochastic = [item for item in every if item.randomness == 'stochastic']
        return SystemTags(
            time=time | nested_time,
            domains=frozenset().union(*(item.domains for item in every)),
            space=space.union(nested_space, *(item.space for item in components.values())),
            laws=None if None in laws else frozenset().union(*(item for item in laws if item is not None)),
            law_forms=None if None in forms else frozenset().union(*(item for item in forms if item is not None)),
            randomness=(
                'stochastic' if 'stochastic' in randomness else None if None in randomness else 'deterministic'
            ),
            structure=frozenset().union(*(item.structure for item in every)),
            reparameterized=bool(stochastic) and all(item.reparameterized for item in stochastic),
        )
