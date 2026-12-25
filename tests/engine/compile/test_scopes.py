"""Test the `_scopes` module."""

import numpy as np
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.compile._scopes import ScopesPass
from skcomplex.errors import LabelError
from skcomplex.systems import System


def test_scopes_pass_get_end_symbols():
    """Test `ScopesPass._get_end_symbols` on a small case."""
    assert str(ScopesPass._get_end_symbols(var('x_cells__source'))) == '(x_cells, x_cells__other)'


def _tank(washout):
    """Return a tank fed at the rate `F` of the interaction `feed` and washed out by a rate that reads it."""
    feed = Interaction(
        'feed',
        roles={'target': 'tank'},
        params={'F': 0.5},
        laws=lambda s: [DynamicLaw(target=s.target.u, rate=s.F)],
    )
    drain = Interaction('washout', roles={'target': 'tank'}, laws=washout)
    return System(elements=[Element('tank', values={'u': 0.0})], interactions=[feed, drain])


def _washout(s):
    """Return the washout at the rate `F` of the interaction `feed`."""
    return [DynamicLaw(target=s.target.u, rate=-s.feed.F * s.target.u)]


def test_laws_read_a_parameter_of_another_interaction_of_their_system():
    """Test that a law reads `s.feed.F` of another interaction, whose `set_params` changes both laws."""
    system = _tank(_washout)
    assert system.prepare().parameters_ == ('feed.F',)
    assert np.ravel(system.simulate(np.arange(41.0)).get_values('tank.u'))[-1] == pytest.approx(1.0, rel=1e-3)
    changed = system.set_params(feed__F=0.25).prepare().simulate(np.arange(81.0))
    assert np.ravel(changed.get_values('tank.u'))[-1] == pytest.approx(1.0, rel=1e-3)
    assert (
        np.ravel(changed.get_values('tank.u'))[4]
        < np.ravel(system.set_params(feed__F=0.5).prepare().simulate(np.arange(41.0)).get_values('tank.u'))[4]
    )


def _unknown_label(s):
    """Return a washout that reads an interaction the system does not have."""
    return [DynamicLaw(target=s.target.u, rate=-s.inflow.F * s.target.u)]


def _unknown_parameter(s):
    """Return a washout that reads a parameter the feed does not have."""
    return [DynamicLaw(target=s.target.u, rate=-s.feed.D * s.target.u)]


def test_laws_that_read_an_unknown_interaction_or_parameter_raise_a_label_error():
    """Test that reading `s.<label>` of no interaction, or a parameter the interaction lacks, names the problem."""
    with pytest.raises(LabelError, match=r'read s\.inflow, which is neither'):
        _tank(_unknown_label).prepare()
    with pytest.raises(LabelError, match=r"the interaction 'feed' has no parameter 'D'. Its parameters are: F"):
        _tank(_unknown_parameter).prepare()
