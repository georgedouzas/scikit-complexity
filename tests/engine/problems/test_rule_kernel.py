"""Test the `_rule_kernel` module of `skcomplex.engine.problems`."""

import itertools
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import ZZ

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.systems import System
from skcomplex.types import PowerSeries

from .conftest import TranslatedNeighborhood, _free_group, _permutation_group

SYMMETRIC = [[(1, 2)], [(1, 2, 3)], [(3, 4)]]
FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})
RATIONAL_SERIES = PowerSeries()


class GroupValuedElement(Element):
    """Cell that holds a group element by the number of its site."""

    def __init__(self, label, *, value: Annotated[int, ZZ] = 0, space: BaseSpace | None = None):
        super().__init__(label, space=space)
        self.value = value


class PowerSeriesCellElement(Element):
    """Cell whose value is a power series of a ring, one row of coefficients per site."""

    def __init__(
        self,
        label: str,
        *,
        ring: PowerSeries = RATIONAL_SERIES,
        value: npt.ArrayLike = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.ring = ring
        self.value = value

    def _get_hints(self) -> dict[str, object]:
        """Return the hint of the value, in the ring of the cell."""
        return {'value': Annotated[object, self.ring]}


def _local_rule(label, rule, neighborhood, schedule=None):
    """Return the interaction of a local rule of the value of the cells over a neighbourhood."""
    return Interaction(
        label,
        roles={'target': 'cells'},
        laws=lambda s: [UpdateTerm(s.target.value, rule, neighborhood=neighborhood, schedule=schedule)],
    )


def _translated(space, values, schedule='synchronous', rule=lambda value, **kwargs: value):
    """Return the system of a rule over the memory translated by the values of the cells."""
    return System(
        elements=[GroupValuedElement('cells', value=values, space=space)],
        interactions=[_local_rule('shift', rule, TranslatedNeighborhood(), schedule)],
    )


def _values(system, until, schedule_random_state=0):
    """Return the values of the cells at every step of a run."""
    trajectory = (
        system.set_params(random_state=schedule_random_state)
        .prepare()
        .simulate(horizon=np.arange(0.0, until + 1 / 2, 1))
    )
    return trajectory.get_values('cells.value')


def test_translated_memory_reads_the_product_of_every_site_and_its_value():
    """Test that the compiled rule computes `x(g · x(g))` at every step on a finite group."""
    space = _permutation_group(SYMMETRIC, 4).prepare()
    products = space._get_translation_table(TranslatedNeighborhood())[:, :, 0]
    values = np.random.default_rng(1).integers(0, space.size_, space.size_).astype(float)
    trajectory = _values(_translated(space, values), 3)
    sites = np.arange(space.size_)
    for before, after in itertools.pairwise(trajectory):
        np.testing.assert_array_equal(after, before[products[sites, before.astype(int)]])


def test_translated_memory_commutes_with_translations_of_a_finite_group():
    """Test that translating a configuration by a group element translates its image, the equivariance of the map."""
    space = _permutation_group(SYMMETRIC, 4).prepare()
    products = space._get_translation_table(TranslatedNeighborhood())[:, :, 0]
    values = np.random.default_rng(2).integers(0, space.size_, space.size_).astype(float)
    element = 5
    inverse = int(np.flatnonzero(products[element] == 0)[0])
    translated = values[products[inverse]]
    image = _values(_translated(space, values), 1)[-1]
    np.testing.assert_array_equal(_values(_translated(space, translated), 1)[-1], image[products[inverse]])


def test_translated_memory_reads_the_fill_on_a_ball():
    """Test that a product outside a ball of the free group reads the fill value, which then stays."""
    space = _free_group(2, ball=2, fill=-1).prepare()
    values = np.full(space.size_, space.size_ - 1, dtype=float)
    trajectory = _values(_translated(space, values), 2)
    assert trajectory[1, 0] == space.size_ - 1
    assert (trajectory[1] == -1).sum() > 0
    assert set(np.unique(trajectory[2][trajectory[1] == -1])) == {-1}


def test_translated_memory_gives_no_degree():
    """Test that a rule over a translated memory receives `degree` as `None`."""
    degrees = []

    def keep(value, *, degree, **kwargs):
        degrees.append(degree)
        return value

    space = _permutation_group(SYMMETRIC, 4).prepare()
    _values(_translated(space, np.zeros(space.size_), rule=keep), 1)
    assert degrees == [None]


def test_translated_memory_runs_random_sequentially():
    """Test that a random sequential schedule updates every site once from the latest values."""
    space = _permutation_group(SYMMETRIC, 4).prepare()
    values = np.zeros(space.size_)
    values[0] = 3
    trajectory = _values(_translated(space, values, schedule='random-sequential'), 1)
    assert set(np.unique(trajectory[-1])) <= set(np.unique(values))


def test_translated_memory_rejects_colorings_and_lookups_of_series():
    """Test that a colored schedule, which needs a fixed table, is rejected with a translated memory."""
    space = _permutation_group(SYMMETRIC, 4).prepare()
    with pytest.raises(ValidationError, match='has no coloring'):
        _translated(space, np.zeros(space.size_), schedule='colored').prepare().simulate(horizon=0)


def test_function_rule_updates_a_power_series_state():
    """Test that `x(n) - t x(n + 1)` acts on rows of coefficients of a power series.

    The result is the binomial coefficients of `(1 - t sigma)^s`.
    """
    ring = PowerSeries(4)
    values = np.zeros((6, 4))
    values[3, 0] = 1.0

    def difference(here, right, **kwargs):
        return here - ring.multiply(ring.get_coefficients_of('t'), right)

    cells = PowerSeriesCellElement('cells', ring=ring, value=values, space=LatticeSpace(6))
    rule = Interaction(
        'difference',
        roles={'target': 'cells'},
        laws=lambda s: [DynamicLaw(target=s.target.value, update=difference, update_params={'neighborhood': FORWARD})],
    )
    system = System(elements=[cells], interactions=[rule], random_state=0).prepare()
    final = system.simulate(horizon=np.arange(4.0)).get_values('cells.value')[-1]
    expected = np.zeros((6, 4))
    expected[3, 0], expected[2, 1], expected[1, 2], expected[0, 3] = 1, -3, 3, -1
    np.testing.assert_array_equal(final, expected)


def test_lookup_rules_reject_power_series_states():
    """Test that a totalistic rule cannot read a state of several components."""
    cells = PowerSeriesCellElement('cells', space=LatticeSpace(5))
    rule = Interaction(
        'sum',
        roles={'target': 'cells'},
        laws=lambda s: [
            DynamicLaw(
                target=s.target.value,
                update={1: 1},
                update_params={'neighborhood': FORWARD, 'rule': 'totalistic'},
            ),
        ],
    )
    with pytest.raises(ValidationError, match='one component'):
        System(elements=[cells], interactions=[rule]).prepare().simulate(horizon=1)
