"""Test the `_plantations` module of `skcomplex.systems.economics.resources`."""

import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems.economics.resources import (
    CocoaSystem,
)

from ...conftest import _peak, _run_monitored


@pytest.mark.slow
def test_cocoa_booms_and_busts_without_a_subsidy():
    """Test that the cocoa area booms, then collapses under the insects, unless a full subsidy keeps the shade."""
    bust = _run_monitored(CocoaSystem().prepare().system_, 0.25, 50)
    area = bust.get_values('cocoa.area')
    assert area.max() > 10 * area[0]
    assert 5 < _peak(bust, 'cocoa.area') < 25
    assert area[-1] < 0.05 * area.max()
    assert bust.get_values('cocoa.insects')[-1] > 90
    sustained = _run_monitored(CocoaSystem(subsidy=1.0).prepare().system_, 0.25, 50).get_values('cocoa.area')
    assert sustained[-1] > 0.9 * sustained.max()


def test_cocoa_holds_the_insect_growth_and_the_subsidy_on_the_farming():
    """Test that the growth of the insects and the subsidy are parameters of the farming, not of the plantation."""
    params = CocoaSystem(insect_growth=0.5, subsidy=0.5).prepare().system_.get_params()
    assert (params['farming__insect_growth'], params['farming__subsidy']) == (0.5, 0.5)
    assert 'cocoa__subsidy' not in params


@pytest.mark.slow
def test_cocoa_yield_reads_the_land_use():
    """Test that the land use holds the normal yield that the observed yield reads, after `set_params` too."""
    built = CocoaSystem().prepare().system_
    assert built.get_params()['land_use__yield_normal'] == 5.0
    crop = _run_monitored(built, 0.25, 0.25, CocoaSystem()).get_values('cocoa.cocoa_yield')[0]
    built.set_params(land_use__yield_normal=10.0).prepare()
    assert _run_monitored(built, 0.25, 0.25, CocoaSystem()).get_values('cocoa.cocoa_yield')[0] == pytest.approx(
        2 * crop,
    )


def test_cocoa_rejects_a_negative_price():
    """Test that a negative price raises a validation error."""
    with pytest.raises(ValidationError, match='price'):
        CocoaSystem(price=-1.0).prepare()
