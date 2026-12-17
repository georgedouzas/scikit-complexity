"""Configure pytest for every test path: the tests, the doctests of the package, and the docs."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import importlib
import inspect
import re
from pathlib import Path
from types import ModuleType

import pytest

from skcomplex.core import get_tags
from skcomplex.core.base import BaseConfig
from skcomplex.core.errors import ValidationError
from skcomplex.core.extras import EXTRAS, has_extra
from skcomplex.core.systems import BaseSystem

SOURCE = Path(__file__).parent / 'src'
# The modules of the extras that the table leaves out: GAP, the Sage groups, and the cones share the namespace `sage`
# with the core, and `kedm` is in no install of Linux on aarch64.
UNLISTED_EXTRA_MODULES = frozenset(
    {'sage.all__sagemath_gap', 'sage.all__sagemath_groups', 'sage.all__sagemath_polyhedra', 'kedm'},
)
EXTRA_MODULES = frozenset(name for names in EXTRAS.values() for name in names) | UNLISTED_EXTRA_MODULES
IMPORT = re.compile(r'^from (?P<module>skcomplex[\w.]*) import \(?(?P<names>[\w, ]+)\)?$')


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that keeps only the tests of an optional extra."""
    parser.addoption('--extra', action='append', default=[], help='Keep only the tests of an optional extra.')


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of the extras, and import the package's warnings in the main thread.

    The controller of a parallel run rebuilds the warnings its workers send, and Sage imports only in a main thread.
    """
    config.addinivalue_line('markers', 'extra(*names): a test that needs optional extras, skipped without them')
    importlib.import_module('skcomplex.core.components.base')


def pytest_ignore_collect(collection_path: Path) -> bool | None:
    """Leave out the doctests of a module that imports a library of an extra that is not installed.

    Such a module is the adapter of an extra, which only a feature of that extra loads, so its import fails in an
    install without the extra. Any other error of the import is raised.
    """
    if collection_path.suffix != '.py' or not collection_path.is_relative_to(SOURCE):
        return None
    module = '.'.join(collection_path.relative_to(SOURCE).with_suffix('').parts).removesuffix('.__init__')
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name in EXTRA_MODULES or (error.name or '').partition('.')[0] in EXTRA_MODULES:
            return True
        raise
    return None


def _get_object_extras(tagged: object) -> frozenset[str]:
    """Return the extras that the tags of an object, or of the default instance of a class, name."""
    if isinstance(tagged, type) and issubclass(tagged, BaseSystem):
        return frozenset(getattr(tagged, '_extras', ()))
    if isinstance(tagged, type) and issubclass(tagged, BaseConfig):
        if inspect.isabstract(tagged):
            return frozenset()
        config = tagged
        try:
            tagged = config()
        except (TypeError, ValidationError):
            # A class without a default instance gives the tags that do not depend on its parameters.
            tagged = object.__new__(config)
    try:
        return get_tags(tagged).extras
    except (AttributeError, TypeError, NotImplementedError, ValidationError):
        return frozenset()


def _get_module_extras(module: ModuleType) -> frozenset[str]:
    """Return the extras that a module of ready-made systems declares in `_extras`, and those of its systems."""
    systems = [
        value
        for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, BaseSystem) and value.__module__ == module.__name__
    ]
    declared = getattr(module, '_extras', ())
    return frozenset(declared).union(*(getattr(system, '_extras', ()) for system in systems))


def _get_documented(name: str) -> tuple[ModuleType, list[object]]:
    """Return the module of a doctest name and the objects along the rest of the name."""
    parts = name.split('.')
    for end in range(len(parts), 0, -1):
        try:
            module = importlib.import_module('.'.join(parts[:end]))
        except ImportError:
            continue
        objects: list[object] = []
        current: object = module
        for part in parts[end:]:
            current = getattr(current, part, None)
            objects.append(current)
        return module, objects
    error_msg = f'The doctest {name} names no module.'
    raise ValueError(error_msg)


def _get_exercised(sources: list[str]) -> list[object]:
    """Return the objects of the package that the lines of a docstring example import."""
    exercised = []
    for source in sources:
        match = IMPORT.match(source.strip())
        if match is None:
            continue
        module = importlib.import_module(match['module'])
        for name in match['names'].split(','):
            exercised.append(getattr(module, name.strip().split(' as ')[0], None))
    return exercised


def _get_doctest_extras(item: pytest.Item) -> frozenset[str]:
    """Return the extras of a docstring example from the tags of the objects it documents and exercises.

    An object without tags in a module of ready-made systems takes the extras of those systems.
    """
    test = vars(item)['dtest']
    module, documented = _get_documented(test.name)
    objects = [tagged for tagged in documented if tagged is not None]
    extras = frozenset().union(*(_get_object_extras(tagged) for tagged in objects))
    if not extras and module.__name__.startswith('skcomplex.systems'):
        extras = _get_module_extras(module)
    exercised = _get_exercised([example.source for example in test.examples])
    return extras.union(*(_get_object_extras(tagged) for tagged in exercised if tagged is not None))


def _get_extras(item: pytest.Item) -> set[str]:
    """Return the extras that the markers of a test name."""
    return {name for marker in item.iter_markers('extra') for name in marker.args}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark the doctests and documentation blocks with their extras, keep those of the requested extras, skip the rest.

    A test whose extras are not installed is skipped with a reason that names the extra.
    """
    for item in items:
        if 'dtest' in vars(item):
            extras = _get_doctest_extras(item)
        else:
            # A block of the documentation requests the fixture `extra_<name>` of the extra it needs, whose name writes
            # the hyphens of the extra as underscores.
            names = [name for name in getattr(item, 'fixturenames', ()) if name.startswith('extra_')]
            extras = frozenset(name.removeprefix('extra_').replace('_', '-') for name in names)
        if extras:
            item.add_marker(pytest.mark.extra(*sorted(extras)))
    requested = set(config.getoption('--extra'))
    if requested:
        kept = [item for item in items if _get_extras(item) & requested]
        config.hook.pytest_deselected(items=[item for item in items if item not in kept])
        items[:] = kept
    for item in items:
        missing = sorted(extra for extra in _get_extras(item) if not has_extra(extra))
        if missing:
            item.add_marker(pytest.mark.skip(reason=f"needs the extra '{missing[0]}'"))
