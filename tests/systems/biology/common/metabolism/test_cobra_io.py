"""Test the `_cobra_io` module of `skcomplex.systems.biology.common.metabolism`."""

import multiprocessing

import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.metabolism import (
    from_cobra,
    load_network,
    save_network,
)

AEROBIC = 0.8739215
ANAEROBIC = 0.2116629
HIDE_EXTRA = """
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in {'cobra', 'straindesign', 'micom', 'optlang'}:
            raise ImportError(f'{name} is hidden')
        return None

sys.meta_path.insert(0, Blocker())
"""


def _get_system(network, **values):
    """Return the system of a network whose cell starts with some values replaced."""
    return System(elements=[Element(network.cell, values=network.get_values() | values)], interactions=[network])


def _core_system(**values):
    """Return the system of the E.

    coli core system.
    """
    return _get_system(load_network('textbook', 'cell'), **values)


def _objective(system):
    """Return the greatest growth of the only program of a static system."""
    trajectory = system.prepare().simulate(horizon=0.0)
    return -float(trajectory.get_values('cell.objective_0')[0])


@pytest.mark.extra('biology-metabolism')
def test_bundled_core_system_grows_with_and_without_oxygen():
    """Test the aerobic and anaerobic growth of the bundled E.

    coli core system in the core solve.
    """
    assert _objective(_core_system()) == pytest.approx(AEROBIC, abs=1e-4)
    assert _objective(_core_system(lower_EX_o2_e=0.0)) == pytest.approx(ANAEROBIC, abs=1e-4)


@pytest.mark.parametrize('suffix', ['xml', 'json'])
@pytest.mark.extra('biology-metabolism')
def test_round_trip_keeps_the_network(tmp_path, suffix):
    """Test that a network written to a file and read back has the same matrix, bounds, rules, and optimum."""
    original = load_network('textbook', 'cell')
    path = tmp_path / f'network.{suffix}'
    save_network(original, path)
    copy = load_network(path, 'cell')
    assert set(copy.reactions) == set(original.reactions)
    for name, (coefficients, lower, upper, rule) in original.reactions.items():
        other_coefficients, other_lower, other_upper, other_rule = copy.reactions[name]
        assert (other_lower, other_upper) == (lower, upper)
        assert set(other_rule.replace('(', '').replace(')', '').split()) == set(
            rule.replace('(', '').replace(')', '').split(),
        )
        for metabolite, value in coefficients.items():
            assert other_coefficients[metabolite] == pytest.approx(value)
    optimum = _objective(_get_system(copy))
    assert optimum == pytest.approx(AEROBIC, abs=1e-6)


@pytest.mark.extra('biology-metabolism')
def test_save_network_rejects_an_unknown_suffix(tmp_path):
    """Test that a path whose suffix names no format raises an error."""
    with pytest.raises(ValidationError, match=r'\.csv'):
        save_network(load_network('textbook', 'cell'), tmp_path / 'network.csv')


@pytest.mark.extra('biology-metabolism')
def test_from_cobra_rejects_another_object():
    """Test that an object that is not a COBRApy model raises an error."""
    with pytest.raises(ValidationError, match=r'cobra\.Model'):
        from_cobra(object())


@pytest.mark.network
def test_load_network_downloads_a_bigg_system():
    """Test that a BiGG identifier downloads a system of Mycobacterium tuberculosis."""
    assert len(load_network('iNJ661', 'cell').reactions) == 1025


@pytest.mark.slow
def test_default_install_stays_importable():
    """Test that the systems import and list without the extra, and that the toy network runs."""
    code = HIDE_EXTRA + (
        'from skcomplex.systems import all_systems\n'
        'from skcomplex.systems.biology.systems_biology import DynamicFBASystem, FluxBalanceSystem\n'
        "names = {name for field in ('biology/systems_biology', 'biology/ecology') for name, _ in all_systems(field)}\n"
        "assert {'DynamicFBASystem', 'CometsSystem', 'CommunityFBASystem'} <= names\n"
        "trajectory = FluxBalanceSystem().prepare().simulate(horizon=0.0)\n"
        "assert abs(float(trajectory.get_values('cell.v_vbio')[0]) - 50) < 1e-9\n"
        "assert not {'cobra', 'straindesign', 'micom'} & set(sys.modules)\n"
        'from skcomplex.core.errors import MissingExtraError\n'
        'try:\n'
        "    DynamicFBASystem().prepare()\n"
        'except MissingExtraError as error:\n'
        "    assert 'DynamicFBASystem' in str(error) and 'biology-metabolism' in str(error)\n"
        'else:\n'
        '    raise AssertionError\n'
    )
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code,))
    process.start()
    process.join()
    assert process.exitcode == 0


@pytest.mark.extra('algebra', 'biology-metabolism')
@pytest.mark.slow
def test_network_loads_after_gap_has_run():
    """Test that reading a network in a process that has already run GAP does not crash it."""
    code = (
        'from skcomplex.systems.computer_science.common.automata import CayleySpace\n'
        'from skcomplex.systems.biology.common.metabolism import load_network\n'
        'from skcomplex.systems.computer_science.automata import free_group\n'
        'CayleySpace(free_group(2), ball=2).prepare()\n'
        "assert load_network('textbook') is not None\n"
    )
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(code,))
    process.start()
    process.join()
    assert process.exitcode == 0
