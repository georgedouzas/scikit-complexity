"""Test the `_fisheries` module of `skcomplex.systems.economics.resources`."""

import numpy as np
import pytest

from skcomplex.systems.economics.resources import (
    HilsaFisherySystem,
)

from ...conftest import _run_monitored


def test_hilsa_fishery_settles_and_collapses_with_the_catch():
    """Test that the stock settles at the spawning-ground limit, gains from a lower juvenile catch, and collapses."""
    base = _run_monitored(HilsaFisherySystem().prepare().system_, 0.5, 240).get_values('hilsa.spawners')
    assert np.ptp(base[-24:]) < 1e-3 * base[-1]
    protected = _run_monitored(HilsaFisherySystem(juvenile_harvest=0.2).prepare().system_, 0.5, 240).get_values(
        'hilsa.spawners',
    )
    assert protected[-1] > 2 * base[-1]
    overfished = _run_monitored(HilsaFisherySystem(adult_harvest=0.9).prepare().system_, 0.5, 240).get_values(
        'hilsa.spawners',
    )
    assert overfished[-1] < 0.1 * overfished[0]


def test_hilsa_fishery_holds_the_shares_on_the_stages():
    """Test that the loss and catch shares are parameters of the stages and the eggs per nest of the deposition."""
    params = HilsaFisherySystem(juvenile_harvest=0.3, eggs_per_nest=1e5).prepare().system_.get_params()
    assert (params['young_entering_ocean__juvenile_harvest'], params['egg_deposition__eggs_per_nest']) == (0.3, 1e5)
    assert (params['hatching__egg_loss'], params['adults_leaving__migration_loss']) == (0.99, 0.25)
    assert 'hilsa__juvenile_harvest' not in params


def test_hilsa_fishery_holds_the_durations_and_the_weights_on_interactions():
    """Test that the stages hold their durations and the weighing the weights that the observables read."""
    built = HilsaFisherySystem().prepare().system_
    params = built.get_params()
    assert (params['hatching__hatching_time'], params['weighing__weight_per_adult']) == (1.0, 0.82)
    weight = _run_monitored(built, 0.5, 1, HilsaFisherySystem()).get_values('hilsa.adult_weight')[0]
    built.set_params(weighing__weight_per_adult=1.64).prepare()
    heavier = _run_monitored(built, 0.5, 1, HilsaFisherySystem()).get_values('hilsa.adult_weight')[0]
    assert heavier == pytest.approx(2 * weight)


def test_hilsa_fishery_holds_the_adult_harvest_on_the_spawning_alone():
    """Test that the deposition reads the adult harvest of the spawning, so one `set_params` changes both flows."""
    built = HilsaFisherySystem().prepare().system_
    params = built.get_params()
    assert params['spawning__adult_harvest'] == 0.8
    assert 'egg_deposition__adult_harvest' not in params
    eggs = _run_monitored(built, 0.5, 1, HilsaFisherySystem()).get_values('hilsa.eggs')
    spared = _run_monitored(built.set_params(spawning__adult_harvest=0.99), 0.5, 1, HilsaFisherySystem())
    assert spared.get_values('hilsa.eggs')[-1] - eggs[0] < eggs[-1] - eggs[0]
