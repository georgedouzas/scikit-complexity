"""Test the `_module_writer` module of `skcomplex.engine.translators`."""

import importlib

import numpy as np
import pytest

from skcomplex.components.elements import BaseElement
from skcomplex.engine.translators import SystemDynamicsTranslator
from skcomplex.systems import BaseSystem

STOCK = 'Level = INTEG(-Level / Delay, 8) ~ ~ |\nDelay = 2 ~ ~ |\n'
CONTROL = """
INITIAL TIME = {start} ~ ~ |
FINAL TIME = {stop} ~ ~ |
TIME STEP = 0.1 ~ ~ |
SAVEPER = {save} ~ ~ |
"""

pytestmark = pytest.mark.extra('exchange')


def _get_system_class(module):
    """Return the one system class a translated module defines."""
    (system_class,) = [
        item
        for item in vars(module).values()
        if isinstance(item, type)
        and issubclass(item, BaseSystem)
        and not issubclass(item, BaseElement)
        and item.__module__ == module.__name__
    ]
    return system_class


def _translate_control(tmp_path, monkeypatch, start, stop, save):
    """Return the module translated from a file of one stock with the given start, stop, and save step."""
    path = tmp_path / 'level.mdl'
    path.write_text(STOCK + CONTROL.format(start=start, stop=stop, save=save))
    source = SystemDynamicsTranslator(path).prepare().apply().source_
    module_name = f'translated_level_{tmp_path.name}'
    (tmp_path / f'{module_name}.py').write_text(source)
    monkeypatch.syspath_prepend(tmp_path)
    importlib.invalidate_caches()
    return importlib.import_module(module_name)


@pytest.mark.parametrize('file_name', ['teacup.mdl', 'teacup.xmile', 'sir.mdl'])
def test_write_simulates_to_the_end_time_of_the_file(translate, file_name):
    """A translated module simulates over its `HORIZON` to the end time of its file, a frame every saving interval."""
    module = translate(file_name)
    trajectory = _get_system_class(module)().prepare().simulate(horizon=module.HORIZON)
    steps = round(module.UNTIL / module.SAVE_EVERY)
    np.testing.assert_allclose(trajectory.times, np.arange(steps + 1) * module.SAVE_EVERY)
    assert trajectory.times[-1] == pytest.approx(module.UNTIL)


def test_write_holds_the_horizon_and_no_run_setting(translate):
    """A translated module keeps the frames of its file in `HORIZON`, and its system keeps no end time or spacing."""
    module = translate('signals.mdl')
    system_class = _get_system_class(module)
    np.testing.assert_allclose(module.HORIZON, np.arange(81) * 0.25)
    assert '_horizon' not in vars(system_class)
    assert not {'until', 'dt'} & set(system_class().get_params())


def test_write_ends_the_horizon_at_a_stop_off_the_save_step(tmp_path, monkeypatch):
    """A stop time that is no multiple of the save step ends the frames of `HORIZON` and of the run."""
    module = _translate_control(tmp_path, monkeypatch, start=0, stop=1, save=0.3)
    np.testing.assert_allclose(module.HORIZON, [0.0, 0.3, 0.6, 0.9, 1.0])
    trajectory = _get_system_class(module)().prepare().simulate(horizon=module.HORIZON)
    np.testing.assert_allclose(trajectory.times, [0.0, 0.3, 0.6, 0.9, 1.0])
    assert trajectory.get_values('level.level')[-1] == pytest.approx(8.0 * np.exp(-0.5), rel=1e-3)


def test_write_measures_the_horizon_from_the_initial_time(tmp_path, monkeypatch):
    """The frames of a file whose initial time is not 0 run over its length, from 0 to the stop minus the start."""
    module = _translate_control(tmp_path, monkeypatch, start=5, stop=7, save=0.5)
    np.testing.assert_allclose(module.HORIZON, [0.0, 0.5, 1.0, 1.5, 2.0])
