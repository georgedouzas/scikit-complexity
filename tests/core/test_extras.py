"""Test the `extras` module of `skcomplex`."""

import math
import multiprocessing
import re
import tomllib
from importlib.metadata import metadata, packages_distributions
from importlib.util import find_spec
from pathlib import Path

import pytest

from skcomplex.core import extras
from skcomplex.core.errors import MissingExtraError, ValidationError
from skcomplex.core.extras import EXTRAS, has_extra, load_extra

BROKEN_MODULE = 'skcomplex_broken_library'
PACKAGE = 'scikit-complexity'
REQUIREMENT = re.compile(r'^(?P<name>[A-Za-z0-9._-]+)(\[(?P<extras>[^]]+)\])?.*extra == "(?P<extra>[^"]+)"')
ROOT = Path(__file__).parents[2]
MANIFEST = tomllib.loads((ROOT / 'pyproject.toml').read_text())
DEVELOPMENT_GROUPS = frozenset(MANIFEST['tool']['pdm']['dev-dependencies']) | frozenset(MANIFEST['dependency-groups'])
FORMER_EXTRAS = frozenset(
    {'particles', 'jax', 'fields', 'quantum', 'metabolism', 'structures', 'rna', 'trajectories', 'relativity'}
    | {'physics-relativity', 'biology-metabolism', 'biology-structures', 'biology-rna', 'optimization'},
)
EXTRA_DECLARATION = re.compile(r'(?:\b_extras\s*=\s*\(|\bmark\.extra\()(?P<names>[^)]*)\)')
UNLISTED_EXTRA_MODULES = ('sage.all__sagemath_gap', 'sage.all__sagemath_groups', 'sage.all__sagemath_polyhedra', 'kedm')
IMPORT_CORE = """
import importlib
import pkgutil
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name in HIDDEN or name.partition('.')[0] in HIDDEN:
            raise ImportError(f'{name} is hidden')
        return None

sys.meta_path.insert(0, Blocker())
import skcomplex.core
for module in pkgutil.walk_packages(skcomplex.core.__path__, 'skcomplex.core.'):
    if module.ispkg:
        importlib.import_module(module.name)
loaded = sorted(name for name in sys.modules if name in HIDDEN or name.partition('.')[0] in HIDDEN)
assert not loaded, loaded
"""


def _normalize(name):
    """Return the normalized name of a distribution."""
    return re.sub(r'[-_.]+', '-', name).lower()


def _get_metadata_extras():
    """Return the libraries of every extra in the installed metadata of the package, with the included extras.

    PDM installs through uv with the development groups declared as extras, which the built package does not have, so
    they are left out.
    """
    libraries, included = {}, {}
    for requirement in metadata(PACKAGE).get_all('Requires-Dist') or []:
        match = REQUIREMENT.match(requirement)
        if match is None or match['extra'] in DEVELOPMENT_GROUPS:
            continue
        libraries.setdefault(match['extra'], set())
        if _normalize(match['name']) == PACKAGE:
            included.setdefault(match['extra'], set()).update(match['extras'].split(','))
        else:
            libraries[match['extra']].add(_normalize(match['name']))
    for extra, names in included.items():
        for name in names:
            libraries[extra] |= libraries[name]
    return libraries


def _get_declared_extras(*folders):
    """Return the extras that the `_extras` and the `pytest.mark.extra` of the Python files of some folders name."""
    declared = set()
    for folder in folders:
        for path in folder.rglob('*.py'):
            for match in EXTRA_DECLARATION.finditer(path.read_text()):
                declared |= set(re.findall(r"['\"]([\w-]+)['\"]", match['names']))
    return declared


def _get_provided_modules():
    """Return the top-level modules of every installed distribution."""
    modules = {}
    for module, names in packages_distributions().items():
        for name in names:
            modules.setdefault(_normalize(name), set()).add(module)
    return modules


def _hide_every_library(monkeypatch):
    """Make every library of every extra look missing."""
    hidden = {name for names in EXTRAS.values() for name in names}
    monkeypatch.setattr(extras, 'find_spec', lambda name: None if name in hidden else find_spec(name))


def _show_every_library(monkeypatch):
    """Make every library of every extra look installed."""
    monkeypatch.setattr(extras, 'find_spec', lambda name: object())


def test_load_extra_names_the_missing_extra(monkeypatch):
    """Test that a missing extra raises an error naming the owner, the extra, and the install command."""
    _hide_every_library(monkeypatch)
    with pytest.raises(MissingExtraError, match=r"LammpsSolver needs the extra 'physics-particles'") as error:
        load_extra('lammps', 'physics-particles', 'LammpsSolver')
    assert "pip install 'scikit-complexity[physics-particles]'" in str(error.value)


def test_load_extra_returns_the_module(monkeypatch):
    """Test that an installed extra returns the imported module."""
    _show_every_library(monkeypatch)
    assert load_extra('math', 'physics-particles', 'LammpsSolver') is math


def test_load_extra_raises_the_error_of_a_broken_library(monkeypatch, tmp_path):
    """Test that a library that fails while it imports raises its own error, not a missing extra."""
    (tmp_path / f'{BROKEN_MODULE}.py').write_text("raise ImportError('broken binary')\n")
    monkeypatch.syspath_prepend(tmp_path)
    _show_every_library(monkeypatch)
    with pytest.raises(ImportError, match='broken binary') as error:
        load_extra(BROKEN_MODULE, 'physics-particles', 'LammpsSolver')
    assert not isinstance(error.value, MissingExtraError)


def test_has_extra_counts_a_refused_module_as_missing(monkeypatch):
    """Test that a module that an import hook refuses counts as missing, not as an error."""

    def refuse(name):
        """Refuse every module, as a hook that hides libraries does."""
        error_msg = f'{name} is hidden'
        raise ImportError(error_msg)

    monkeypatch.setattr(extras, 'find_spec', refuse)
    assert not has_extra('physics-quantum')


def test_has_extra_reports_the_install(monkeypatch):
    """Test that an extra is installed only when every one of its libraries is."""
    _show_every_library(monkeypatch)
    assert has_extra('learning')
    _hide_every_library(monkeypatch)
    assert not has_extra('learning')


@pytest.mark.parametrize('function', [has_extra, lambda extra: load_extra('math', extra, 'LammpsSolver')])
def test_extras_reject_an_unknown_extra(function):
    """Test that an extra that does not exist raises a validation error listing the extras."""
    with pytest.raises(ValidationError, match=r"There is no extra 'viz'\. The extras are physics-particles, "):
        function('viz')


@pytest.mark.slow
def test_core_packages_import_without_any_extra():
    """Test that every package of the core imports, and loads no library of an extra, when every extra is missing."""
    hidden = {name for names in EXTRAS.values() for name in names} | set(UNLISTED_EXTRA_MODULES)
    code = f'HIDDEN = {hidden!r}\n{IMPORT_CORE}'
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code, {}))
    process.start()
    process.join()
    assert process.exitcode == 0


@pytest.mark.slow
def test_no_former_extra_is_named():
    """Test that the extras, the declared extras of the systems, and the markers of the tests use no former name."""
    named = set(EXTRAS) | _get_declared_extras(ROOT / 'src' / 'skcomplex', ROOT / 'tests')
    assert not named & FORMER_EXTRAS


@pytest.mark.slow
def test_extras_agree_with_the_package_metadata():
    """Test that the table of extras names the extras and the libraries of the installed metadata of the package."""
    libraries = _get_metadata_extras()
    assert set(libraries) - {'all'} == set(EXTRAS)
    assert set().union(*(libraries[extra] for extra in EXTRAS)) == libraries['all']
    provided = _get_provided_modules()
    for extra, names in libraries.items():
        if extra == 'all':
            continue
        for name in names:
            modules = provided.get(name, set()) - {'sage', *UNLISTED_EXTRA_MODULES}
            error_msg = f"The library {name} of the extra '{extra}' is not in the table."
            assert not modules or modules & set(EXTRAS[extra]), error_msg
        for module in EXTRAS[extra]:
            sources = {name for name, modules in provided.items() if module in modules}
            assert not sources or sources & names, f"The module {module} of the extra '{extra}' comes from {sources}."
