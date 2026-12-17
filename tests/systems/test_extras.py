"""Test the `_extras` module of `skcomplex.systems`, with the extras the ready-made systems declare."""

import multiprocessing
from importlib.util import find_spec

import pytest

from skcomplex.core import extras, get_tags
from skcomplex.core.errors import MissingExtraError
from skcomplex.core.extras import EXTRAS
from skcomplex.systems import all_systems
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.mathematics.dynamical_systems import LorenzSystem
from skcomplex.systems.physics.statistical_mechanics import QuantumHeisenbergSystem

UNLISTED_EXTRA_MODULES = (
    'kedm',
    'optlang',
    'sage.all__sagemath_gap',
    'sage.all__sagemath_groups',
    'sage.all__sagemath_polyhedra',
    'sage.geometry.polyhedron',
    'sage.groups.perm_gps.permgroup',
    'sage.libs.gap',
)
HIDE_EVERY_EXTRA = """
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        parts = name.split('.')
        if any('.'.join(parts[:index]) in HIDDEN for index in range(1, len(parts) + 1)):
            raise ImportError(f'{name} is hidden')
        return None

sys.meta_path.insert(0, Blocker())
"""
IMPORT_SUBFIELDS = """
import importlib
import pkgutil

import skcomplex.systems

for module in pkgutil.walk_packages(skcomplex.systems.__path__, 'skcomplex.systems.'):
    if module.ispkg:
        importlib.import_module(module.name)
loaded = sorted(name for name in sys.modules if name.partition('.')[0] in HIDDEN or name in HIDDEN)
assert not loaded, loaded
"""
RUN_CORE_SYSTEMS = """
import numpy as np

from skcomplex.core import get_tags
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.mathematics.dynamical_systems import LorenzSystem

for system in (LotkaVolterraSystem, LorenzSystem):
    assert not getattr(system, '_extras', ())
    assert get_tags(system()).extras == frozenset()
    trajectory = system().prepare().simulate(horizon=np.arange(3) * 0.1)
    assert len(trajectory.times) == 3
"""


def _run_without_any_extra(code):
    """Return the exit code of a process that runs code with every library of every extra hidden."""
    hidden = {name for names in EXTRAS.values() for name in names} | set(UNLISTED_EXTRA_MODULES)
    source = f'HIDDEN = {hidden!r}\n{HIDE_EVERY_EXTRA}{code}'
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(source, {}))
    process.start()
    process.join()
    return process.exitcode


@pytest.mark.slow
def test_subfield_packages_import_without_any_extra():
    """Test that every package of the systems imports, and loads no library of an extra, when every extra is missing."""
    assert _run_without_any_extra(IMPORT_SUBFIELDS) == 0


def test_core_systems_run_without_any_extra():
    """Test that systems of the core declare no extra and prepare and simulate when every extra is missing."""
    assert _run_without_any_extra(RUN_CORE_SYSTEMS) == 0


def test_system_of_a_missing_extra_names_it_and_stays_listed(monkeypatch):
    """Test that a system of an extra that is not installed is listed and built, and that `prepare` names the extra."""
    monkeypatch.setattr(extras, 'find_spec', lambda name: None if name == 'qutip' else find_spec(name))
    assert dict(all_systems())['QuantumHeisenbergSystem'] is QuantumHeisenbergSystem
    system = QuantumHeisenbergSystem(n_sites=4)
    with pytest.raises(MissingExtraError, match="QuantumHeisenbergSystem needs the extra 'physics-quantum'") as error:
        system.prepare()
    assert "pip install 'scikit-complexity[physics-quantum]'" in str(error.value)


def test_systems_name_their_extras_in_their_tags():
    """Test that a system of an extra names it in its tags, and a system of the core names none."""
    assert QuantumHeisenbergSystem._extras == ('physics-quantum',)
    assert get_tags(QuantumHeisenbergSystem(n_sites=4)).extras == {'physics-quantum'}
    assert get_tags(LotkaVolterraSystem()).extras == get_tags(LorenzSystem()).extras == frozenset()
