"""Test the `_expressions` module of `skcomplex.core.analysis`."""

from types import SimpleNamespace

import pytest
from sage.all__sagemath_symbolics import SR

from skcomplex.core.analysis import express, invariants
from skcomplex.core.components import ObservableSpec
from skcomplex.core.errors import AnalysisError
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.biology.epidemiology import SIRSystem


@pytest.fixture(scope='module')
def namespace():
    """Return the namespace of the symbols of a food web of prey and predators."""
    return invariants(LotkaVolterraSystem()).namespace


def test_express_gives_the_symbol_of_the_state_at_a_path(namespace):
    """Test that a dotted or slashed path gives the symbol of its state, and an element path its namespace."""
    assert express(namespace, 'prey.x') == SR('x_prey')
    assert express(namespace, 'predators/x') == SR('x_predators')
    assert isinstance(express(namespace, 'prey'), SimpleNamespace)


def test_express_gives_the_formula_of_an_observable(namespace):
    """Test that an observable gives its formula, read in the scope of its element when it names one."""
    biomass = ObservableSpec('biomass', lambda s: s.prey.x + 2 * s.predators.x)
    prey = ObservableSpec('prey', lambda s: s.x**2, element='prey')
    constant = ObservableSpec('constant', 3)
    assert (express(namespace, biomass) - SR('x_prey + 2 * x_predators')).is_zero()
    assert express(namespace, prey) == SR('x_prey') ** 2
    assert express(namespace, constant) == 3


def test_express_of_the_total_of_an_epidemic():
    """Test that the total population of an epidemic is the sum of the symbols of its compartments."""
    namespace = invariants(SIRSystem()).namespace
    total = express(namespace, ObservableSpec('total', lambda s: s.S.x + s.I.x + s.R.x))
    assert (total - SR('x_S + x_I + x_R')).is_zero()


def test_express_of_a_missing_path_names_it(namespace):
    """Test that a path without an element or a state raises an error naming the path."""
    with pytest.raises(AnalysisError, match=r"no element or state at 'prey\.y'"):
        express(namespace, 'prey.y')
    with pytest.raises(AnalysisError, match="no element or state at 'wolves'"):
        express(namespace, ObservableSpec('wolves', lambda s: s.x, element='wolves'))
