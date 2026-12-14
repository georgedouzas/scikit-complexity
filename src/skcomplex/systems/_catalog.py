"""Find the system classes of the library by field, topics, and capability tags."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import ast
import dataclasses
import importlib
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path

from ..core import SystemTags
from ..core.errors import RegistryError, ValidationError
from ..core.extras import EXTRAS, has_extra
from ..core.systems import BaseSystem

TOPICS = '_topics'
EXTRAS_VARIABLE = '_extras'
INSTALLED = 'installed'


class _SystemClasses:
    """Reader of the system classes of a package.

    It finds them in the sources without importing them. A system class is a class whose body gives the private class
    variable `_topics`. Its field is the package of its module, as `BaseSystem.get_field` derives it, and its topics and
    the extras of its class variable `_extras` are read from the sources, so selecting classes by them imports only the
    modules of the selected classes.

    Args:
        root:
            The directory of the system package.

        package:
            The dotted name of the system package.
    """

    def __init__(self, root: Path, package: str = 'skcomplex.systems') -> None:
        self.root = root
        self.package = package
        self._found: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]] | None = None

    def get_classes(
        self,
        field: str | None = None,
        topics: str | Sequence[str] = (),
        tags: Mapping[str, str | Sequence[str]] | None = None,
        extras: str | Sequence[str] | None = None,
    ) -> list[tuple[str, type[BaseSystem]]]:
        """Return the name and the class of every system class.

        The classes can be selected by field, by topics, by tags, or by extras.

        Args:
            field:
                The field, such as `chemistry`, or the field path, such as `chemistry/kinetics`, to keep, or `None` for
                every field.

            topics:
                The topic, or the topics, that every kept class lists.

            tags:
                The capability tags to keep, by field of `SystemTags`, each a value or a sequence of values that the
                tags of a kept class hold, or `None` for any tags.

            extras:
                `None` for every class, `'installed'` for the classes whose extras are installed, or the extras that may
                hold the extras of a kept class, so `()` keeps the classes of the core install.

        Returns:
            classes:
                The name and the class of every kept system class, sorted by name.

        Raises:
            RegistryError:
                A system class is not named with the suffix `System`, or gives its topics with a value computed at
                run time.

            ValidationError:
                A tag names no field of `SystemTags`, or an extra names no extra of the package.
        """
        wanted = {topics} if isinstance(topics, str) else set(topics)
        allowed = self._get_allowed(extras)
        found = []
        for name, (module, path, listed, needed) in self._get_listed().items():
            if field is not None and path != field and not path.startswith(f'{field}/'):
                continue
            if not wanted <= set(listed) or (allowed is not None and not set(needed) <= allowed):
                continue
            system_class: type[BaseSystem] = getattr(importlib.import_module(module), name)
            if tags is None or self._has_tags(self._get_system_tags(system_class, tags), tags):
                found.append((name, system_class))
        return sorted(found, key=lambda pair: pair[0])

    @staticmethod
    def _get_system_tags(system_class: type[BaseSystem], wanted: Mapping[str, object]) -> SystemTags:
        """Return the system tags of a system class built with its default model parameters.

        A system whose declarations leave a wanted field unknown, such as the kinds of laws an interaction learns only
        when it is prepared, is prepared to learn it.
        """
        system = system_class()
        held = system.get_tags().system_tags or SystemTags()
        if any(getattr(held, name, '') is None for name in wanted):
            held = system.prepare().get_tags().system_tags or held
        return held

    @staticmethod
    def _has_tags(tags: SystemTags, wanted: Mapping[str, str | Sequence[str]]) -> bool:
        """Return whether capability tags hold every wanted value of every field.

        Args:
            tags:
                The tags of a system.

            wanted:
                The wanted values, by field of `SystemTags`, each a value or a sequence of values.

        Returns:
            held:
                Whether the tags hold every wanted value.

        Raises:
            ValidationError:
                A wanted field is no field of `SystemTags`.
        """
        names = [item.name for item in dataclasses.fields(SystemTags)]
        for name, value in wanted.items():
            if name not in names:
                error_msg = f'The tag {name!r} is unknown. Use one of {", ".join(map(repr, names))}.'
                raise ValidationError(error_msg)
            actual = getattr(tags, name)
            held = {actual} if isinstance(actual, str) or actual is None else set(actual)
            if not ({value} if isinstance(value, str) else set(value)) <= held:
                return False
        return True

    @staticmethod
    def _get_allowed(extras: str | Sequence[str] | None) -> set[str] | None:
        """Return the extras a kept class may need, or `None` for any extras."""
        if extras is None:
            return None
        if extras == INSTALLED:
            return {extra for extra in EXTRAS if has_extra(extra)}
        names = {extras} if isinstance(extras, str) else set(extras)
        unknown = names - EXTRAS.keys()
        if unknown:
            error_msg = (
                f"There is no extra {', '.join(map(repr, sorted(unknown)))}. Use 'installed' or some of "
                f"{', '.join(EXTRAS)}."
            )
            raise ValidationError(error_msg)
        return names

    def _get_listed(self) -> dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]]:
        """Return the module, the field path, the topics, and the extras of every system class.

        They are given by class name and read once.
        """
        if self._found is None:
            found: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]] = {}
            for path in sorted(self.root.rglob('_*.py')):
                if path.name == '__init__.py' or path.parent == self.root:
                    continue
                module = '.'.join((self.package, *path.relative_to(self.root).with_suffix('').parts))
                definitions = [
                    node
                    for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.ClassDef) and self._get_class_value(node, TOPICS) is not None
                ]
                constants = self._get_constants(path) if definitions else {}
                field = '/'.join(path.parent.relative_to(self.root).parts)
                for node in definitions:
                    found[node.name] = self._get_class_listing(node, module, field, constants)
            self._found = found
        return self._found

    def _get_class_listing(
        self,
        node: ast.ClassDef,
        module: str,
        field: str,
        constants: dict[str, object],
    ) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
        """Return the module, the field path, the topics, and the extras of a system class.

        They are read from its class variables.

        Args:
            node:
                The definition of the class.

            module:
                The dotted name of the module.

            field:
                The field path of the package of the module.

            constants:
                The module-level literal constants of the module.

        Returns:
            listing:
                The module, the field path, the topics, and the extras.

        Raises:
            RegistryError:
                The class is not named with the suffix `System`, gives a listed class variable with a value computed
                at run time, or names an extra that the package does not have.
        """
        topics = self._get_literal(self._get_class_value(node, TOPICS), TOPICS, module, constants)
        extras = self._get_literal(self._get_class_value(node, EXTRAS_VARIABLE), EXTRAS_VARIABLE, module, constants)
        if not node.name.endswith('System'):
            error_msg = (
                f'The class {node.name} of {module} gives the class variable `_topics`, so it is a system class. Name '
                'it with the suffix `System`.'
            )
            raise RegistryError(error_msg)
        if topics is not None and not isinstance(topics, tuple | list):
            error_msg = f'The class {node.name} of {module} gives {TOPICS!r} as {topics!r}. Give a tuple.'
            raise RegistryError(error_msg)
        if extras is not None and not (isinstance(extras, tuple) and set(extras) <= EXTRAS.keys()):
            error_msg = (
                f'The class {node.name} of {module} gives {EXTRAS_VARIABLE!r} as {extras!r}. Give a tuple of the '
                f"extras {', '.join(EXTRAS)}."
            )
            raise RegistryError(error_msg)
        listed = tuple(str(topic) for topic in topics) if isinstance(topics, tuple | list) else ()
        return module, field, listed, tuple(extras or ())

    @staticmethod
    def _get_class_value(node: ast.ClassDef, name: str) -> ast.expr | None:
        """Return the value a class body assigns to a class variable.

        It is `None` when the body assigns none.
        """
        for item in node.body:
            if isinstance(item, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in item.targets
            ):
                return item.value
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == name:
                return item.value
        return None

    def _get_literal(self, node: ast.expr | None, name: str, module: str, constants: dict[str, object]) -> object:
        """Return the static value of a class variable.

        It is `None` when the class does not give it.

        Args:
            node:
                The expression of the value, or `None` when it is not given.

            name:
                The name of the class variable, for the message of the error.

            module:
                The dotted name of the module.

            constants:
                The module-level literal constants of the module.

        Returns:
            value:
                The value, or `None`.

        Raises:
            RegistryError:
                The value is computed at run time.
        """
        if node is None:
            return None
        try:
            return self._evaluate(node, constants)
        except (TypeError, ValueError) as error:
            error_msg = (
                f'A system of {module} defines the class variable {name!r} with a value computed at run time. Write it '
                'as a literal or a module-level literal constant, so `all_systems` reads it without importing the '
                'module.'
            )
            raise RegistryError(error_msg) from error

    def _get_constants(self, path: Path, seen: frozenset[Path] = frozenset()) -> dict[str, object]:
        """Return the module-level literal constants of a system module.

        They include those it imports from its own package.
        """
        if path in seen or not path.exists():
            return {}
        constants: dict[str, object] = {}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                source = self._get_constants(path.with_name(f'{node.module}.py'), seen | {path})
                constants.update(
                    {alias.asname or alias.name: source[alias.name] for alias in node.names if alias.name in source},
                )
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    constants[node.targets[0].id] = self._evaluate(node.value, constants)
                except (TypeError, ValueError):
                    continue
        return constants

    def _evaluate(self, node: ast.expr, constants: dict[str, object]) -> object:
        """Return the value of a literal expression.

        Its names are module-level literal constants.
        """
        if isinstance(node, ast.Name):
            if node.id in constants:
                return constants[node.id]
            error_msg = f'The name {node.id} is not a literal constant of the module.'
            raise ValueError(error_msg)
        if isinstance(node, ast.Tuple | ast.List):
            items: list[object] = []
            for element in node.elts:
                if isinstance(element, ast.Starred):
                    unpacked = self._evaluate(element.value, constants)
                    if not isinstance(unpacked, tuple | list):
                        error_msg = f'The unpacked value {unpacked!r} is not a tuple or a list.'
                        raise TypeError(error_msg)
                    items.extend(unpacked)
                else:
                    items.append(self._evaluate(element, constants))
            return tuple(items) if isinstance(node, ast.Tuple) else items
        return ast.literal_eval(node)


SYSTEM_CLASSES = _SystemClasses(Path(str(files('skcomplex.systems'))))


def all_systems(
    field: str | None = None,
    topics: str | Sequence[str] = (),
    tags: Mapping[str, str | Sequence[str]] | None = None,
    extras: str | Sequence[str] | None = None,
) -> list[tuple[str, type[BaseSystem]]]:
    """Return the name and the class of every ready-made system.

    The systems can be selected by field, by topics, by capability tags, or by the optional extras they need. It takes
    the role of `sklearn.utils.all_estimators`. The field, the topics, and the extras of every class are read from the
    sources, so selecting by them imports the modules of the selected classes alone. Filtering by capability tags
    builds every selected class with its default model parameters and reads its tags, and prepares it when its
    declarations leave a wanted tag unknown.

    Args:
        field:
            The field, such as `chemistry`, or the field path, such as `chemistry/kinetics`, to keep, or `None` for
            every field.

        topics:
            The topic, or the topics, that every kept system lists, such as `'oscillation'`.

        tags:
            The capability tags to keep, by field of `SystemTags`, each a value or a sequence of values that the tags of
            a kept system hold, such as `{'randomness': 'stochastic'}`, or `None` for any tags.

        extras:
            `None` for every system, `'installed'` for the systems whose extras are installed, or the extras that may
            hold the extras of a kept system, so `()` keeps the systems that run in the core install.

    Returns:
        systems:
            The name and the class of every kept system, sorted by name.

    Raises:
        RegistryError:
            A system class is not named with the suffix `System`, gives its topics or extras with a value computed at
            run time, or names an extra that the package does not have.

        ValidationError:
            A tag names no field of `SystemTags`, or an extra names no extra of the package.

    Examples:
        >>> from skcomplex.systems import all_systems
        >>> [name for name, _ in all_systems(field='chemistry/pattern_formation')]
        ['BrusselatorSystem', 'GrayScottSystem', 'SchnakenbergSystem']
        >>> [name for name, _ in all_systems(field='chemistry', tags={'randomness': 'stochastic'})]
        ['ChemicalLangevinEquationSystem', 'ChemicalLangevinNetworkSystem']
        >>> 'LotkaVolterraSystem' in [name for name, _ in all_systems(field='biology/ecology', extras=())]
        True
    """
    return SYSTEM_CLASSES.get_classes(field, topics, tags, extras)
