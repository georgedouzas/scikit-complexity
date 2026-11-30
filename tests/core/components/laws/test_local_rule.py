"""Test the `_local_rule` module of `skcomplex.core.components.laws`."""

import itertools

import numpy as np
import pytest
from sage.all__sagemath_gap import PermutationGroup
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.laws._local_rule import (
    _LinearRule,
    _LocalRuleLaw,
    _OuterTotalisticRule,
    _TableRule,
    _TotalisticRule,
)
from skcomplex.core.components.spaces import LatticeSpace, Neighborhood
from skcomplex.core.errors import ValidationError
from skcomplex.systems.computer_science.automata import Wolfram
from skcomplex.systems.computer_science.common.automata import (
    CayleySpace,
    MemoryNeighborhood,
    StateTranslationNeighborhood,
)

LIFE = _OuterTotalisticRule({(0, 3): 1, (1, 2): 1, (1, 3): 1})


def test_local_rule_targets_one_state_or_several_together():
    """Test that a local rule targets one lattice state, or a tuple of them that it updates together."""
    height, grains = var('height grains')
    assert _LocalRuleLaw(
        height,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        _TotalisticRule({2: 1}),
    )._get_targets() == (height,)
    together = _LocalRuleLaw(
        (height, grains),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        lambda z, *n: (z, z),
    )
    assert together._get_targets() == (height, grains)


def test_local_rule_requires_discrete_time_on_sites():
    """Test that a local rule runs in discrete time on a lattice, a network, or another space with sites."""
    tags = _LocalRuleLaw(
        var('cell'),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        _TotalisticRule({2: 1}),
    )._get_law_tags()
    assert (tags.kind, tags.form, tags.time, tags.sites) == ('update', 'lattice', {'discrete'}, True)
    assert 'lattice' in tags.space
    assert "continuous" not in tags.time


def test_local_rule_rejects_an_unknown_schedule():
    """Test that a local rule rejects a schedule it does not know."""
    with pytest.raises(ValidationError, match='Unknown schedule'):
        _LocalRuleLaw(
            var('cell'),
            Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
            _TotalisticRule({2: 1}),
            schedule='parallel',
        )._check()


def _run(rule, neighborhood, space, configuration):
    """Return one step of a local rule on a space."""
    law = _LocalRuleLaw(var('alive'), neighborhood, rule)
    return law._get_value({'space': space, 'alive': configuration})


def _local_map(rule, neighborhood, space, site, states=2):
    """Return the next value at a site of every pattern of the cells it reads, by one run on every configuration."""
    size = space.prepare().size_
    patterns = list(itertools.product(range(states), repeat=size))
    return _run(rule, neighborhood, space, np.asarray(patterns))[:, site]


def test_run_shift_moves_every_cell_one_site():
    """Test that the shift reads the right neighbour, so every step rolls the ring to the left."""
    configuration = np.array([1, 0, 0, 1, 1, 0])
    image = _run(_TableRule({(1,): 1}), Neighborhood('lattice', {'offsets': ((1,),)}), LatticeSpace(6), configuration)
    np.testing.assert_array_equal(image, np.roll(configuration, -1))


def test_run_reads_a_rule_code_through_its_table():
    """Test that a Wolfram code gives rule 90, the sum of the two neighbours modulo 2."""
    image = _run(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(7),
        [0, 0, 0, 1, 0, 0, 0],
    )
    np.testing.assert_array_equal(image, [0, 0, 1, 0, 1, 0, 0])


def test_run_outer_totalistic_rule_reads_the_cell_first():
    """Test that Life turns a blinker and keeps the recorded steps of a glider."""
    space, around = LatticeSpace((5, 5)), Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
    blinker = np.zeros((5, 5), dtype=int)
    blinker[2, 1:4] = 1
    np.testing.assert_array_equal(_run(LIFE, around, space, blinker.ravel()).reshape(5, 5), blinker.T)
    glider = np.zeros((5, 5), dtype=int)
    glider[[0, 1, 2, 2, 2], [1, 2, 0, 1, 2]] = 1
    current = glider.ravel()
    assert np.flatnonzero(_run(LIFE, around, space, current)).tolist() == [5, 7, 11, 12, 16]
    for _ in range(4):
        current = _run(LIFE, around, space, current)
    assert np.flatnonzero(current).tolist() == [7, 13, 16, 17, 18]


def test_run_keeps_the_values_of_elementary_rules():
    """Test that rules 90 and 30 keep their recorded runs and local maps, on one row and on a batch of rows."""
    space = LatticeSpace(11)
    current = np.eye(11, dtype=int)[5]
    rows = [current]
    for _ in range(4):
        current = _run(Wolfram(90), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), space, current)
        rows.append(current)
    assert [np.flatnonzero(row).tolist() for row in rows] == [[5], [4, 6], [3, 7], [2, 4, 6, 8], [1, 9]]
    assert _local_map(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(3),
        1,
    ).tolist() == [
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
    ]
    batch = _run(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        space,
        np.eye(11, dtype=int)[:2],
    )
    assert [np.flatnonzero(row).tolist() for row in batch] == [[1, 10], [0, 2]]
    assert _local_map(
        Wolfram(30),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(3),
        1,
    ).tolist() == [
        0,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
    ]
    current = np.eye(41, dtype=int)[20]
    for _ in range(10):
        current = _run(
            Wolfram(30),
            Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
            LatticeSpace(41),
            current,
        )
    assert np.flatnonzero(current).tolist() == [10, 11, 14, 19, 21, 22, 23, 24, 26, 27, 30]


def test_run_keeps_the_values_of_other_rules():
    """Test that fixed edges with a fill, totalistic, function, and three-state rules keep their recorded steps."""
    fixed = LatticeSpace(5, boundary='fixed', fill=1)
    assert _run(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        fixed,
        [0, 0, 1, 0, 0],
    ).tolist() == [
        1,
        1,
        0,
        1,
        1,
    ]
    parity = _TotalisticRule(lambda total: total % 2)
    assert _run(
        parity,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 0, 1, 0, 0],
    ).tolist() == [
        0,
        1,
        1,
        1,
        0,
    ]

    def outer_sum(left, _, right):
        """Return the sum of the outer neighbours modulo 2."""
        return (left + right) % 2

    assert _run(
        outer_sum,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 0, 1, 0, 0],
    ).tolist() == [
        0,
        1,
        0,
        1,
        0,
    ]
    three = _TotalisticRule(lambda total: total % 3, states=3)
    assert _run(
        three,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 2, 1, 0, 0],
    ).tolist() == [
        2,
        0,
        0,
        1,
        0,
    ]
    pair = Neighborhood('lattice', {'offsets': ((0,), (1,))})
    assert _local_map(three, pair, LatticeSpace(2), 0, states=3).tolist() == [0, 1, 2, 1, 2, 0, 2, 0, 1]
    mapping = _TotalisticRule({1: 1}, default=0)
    assert _run(
        mapping,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 0, 1, 0, 0],
    ).tolist() == [
        0,
        1,
        1,
        1,
        0,
    ]
    outer = _OuterTotalisticRule(lambda center, total: (center + total) % 2)
    assert _run(outer, Neighborhood('lattice', {'offsets': ((1,),)}), LatticeSpace(3), [1, 0, 0]).tolist() == [1, 0, 1]


def test_run_keeps_the_values_of_linear_rules():
    """Test that linear rules keep their recorded steps over a prime field and the rationals."""
    around = Neighborhood('lattice', {'offsets': ((-1,), (1,))})
    rule90 = _LinearRule((1, 1), 'GF(2)')
    assert _run(rule90, around, LatticeSpace(6), [0, 0, 1, 0, 0, 0]).tolist() == [0, 1, 0, 1, 0, 0]
    assert _run(rule90, around, LatticeSpace(6), [1, 0, 1, 1, 0, 0]).tolist() == [0, 0, 1, 1, 1, 1]
    laplacian = _LinearRule((1, -2, 1), 'QQ')
    assert _run(
        laplacian,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [1, 0, 0, 1, 0],
    ).tolist() == [
        -2,
        1,
        1,
        -2,
        2,
    ]
    fractions = _LinearRule((0.5, 0.25), 'QQ')
    pair = Neighborhood('lattice', {'offsets': ((0,), (1,))})
    assert _run(fractions, pair, LatticeSpace(3), [1, 2, 4]).tolist() == [1.0, 2.0, 2.25]
    modular = _LinearRule((1, -2, 1), 'GF(3)')
    assert _run(
        modular,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [1, 0, 0, 2, 0],
    ).tolist() == [
        1,
        1,
        2,
        2,
        0,
    ]


def test_run_function_rule_reads_keywords_and_sets_several_targets():
    """Test that a function rule reads the keywords of the input, and returns one array per target."""
    height, grains = var('height grains')
    own = Neighborhood('lattice', {'offsets': ((0,),)})
    reading = _LocalRuleLaw((height, grains), own, lambda x, y: (x + y, x - y), reads=(height, grains))
    first, second = reading._get_value({'space': LatticeSpace(2), 'height': [1, 2], 'grains': [3, 5]})
    assert first.tolist() == [4, 7]
    assert second.tolist() == [-2, -3]
    scaled = _LocalRuleLaw(var('cell'), Neighborhood('lattice', {'offsets': ((0,),)}), lambda x, *, scale: x * scale)
    assert scaled._get_value({'space': LatticeSpace(2), 'cell': [1, 2], 'scale': 0.5}).tolist() == [0.5, 1.0]


def test_run_rejects_invalid_inputs_and_rules():
    """Test that a run without the space or a state, or with an unknown rule or coefficients, raises an error."""
    law = _LocalRuleLaw(var('cell'), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), Wolfram(90))
    with pytest.raises(ValidationError, match='reads a mapping'):
        law._get_value({'cell': [0, 1, 0]})
    with pytest.raises(ValidationError, match='reads a mapping'):
        law._get_value({'space': LatticeSpace(3)})
    with pytest.raises(ValidationError, match='is not a table'):
        _run(object(), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), LatticeSpace(3), [0, 1, 0])
    with pytest.raises(ValidationError, match='not a linear rule of 3 neighbours'):
        _run(_LinearRule((1,)), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), LatticeSpace(3), [0, 1, 0])
    graph = Neighborhood('adjacency')
    with pytest.raises(ValidationError, match='gives no fixed places'):
        _run(LIFE, graph, LatticeSpace(3), [0, 1, 0])


def test_run_outer_rule_on_a_memory_set_reads_the_identity_first():
    """Test that an outer totalistic rule on a group space reads the site itself before its memory."""
    space = CayleySpace(PermutationGroup([[(1, 2, 3)]]))
    rule = _OuterTotalisticRule({(1, 0): 1, (0, 1): 1})
    assert sorted(_run(rule, MemoryNeighborhood(('a',)), space, [1, 0, 0]).tolist()) == [0, 1, 1]


def test_run_translated_memory_reads_the_product_of_a_site_and_its_value():
    """Test that `x(g · x(g))` reads the product of every site and its value, row by row of configurations."""
    space = CayleySpace(PermutationGroup([[(1, 2)], [(1, 2, 3)]])).prepare()
    products = space._get_translation_table(StateTranslationNeighborhood())[:, :, 0]
    configurations = np.random.default_rng(0).integers(0, space.size_, (4, space.size_))
    images = _run(lambda value: value, StateTranslationNeighborhood(), space, configurations)
    sites = np.arange(space.size_)
    for configuration, image in zip(configurations, images, strict=True):
        np.testing.assert_array_equal(image, configuration[products[sites, configuration]])


def test_run_translated_memory_reads_the_fill_outside_a_ball_or_for_no_element():
    """Test that a product outside a ball, or a value that names no site, reads the fill value."""
    space = CayleySpace(PermutationGroup([[(1, 2, 3, 4, 5, 6)]]), ball=1, fill=-1).prepare()
    image = _run(lambda value: value, StateTranslationNeighborhood(), space, [1, 1, -1])
    assert image.tolist() == [1, -1, -1]


def test_linear_rule_characteristic_reads_the_field():
    """Test that the characteristic is the prime of a finite field and 0 for the rationals."""
    assert _LinearRule((1, 1), 'GF(3)').characteristic == 3
    assert _LinearRule((1, 1), 'GF( 5 )').characteristic == 5
    assert _LinearRule((1, 1), 'QQ').characteristic == 0
