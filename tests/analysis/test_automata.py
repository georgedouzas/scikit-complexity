"""Test the automaton analysis: decisions, inverses, compositions, differences, entropies, subshifts, and cycles."""

import dataclasses
import functools
import hashlib
import itertools
import re
from collections.abc import Hashable, Sequence
from types import ModuleType, SimpleNamespace
from typing import Annotated, ClassVar

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import GF, SR, matrix, var
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from scipy.linalg import circulant
from sklearn.base import clone

from skcomplex import Tags
from skcomplex.analysis import automaton, entropy
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseNeighborhood, BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import NumpyBackend
from skcomplex.engine.compile import LocalRuleLaw
from skcomplex.engine.solvers import IterationSolver
from skcomplex.errors import AnalysisError
from skcomplex.extras import load_extra
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Call, IntArray, Role, Subshift, check_random_state

LIFE = {(0, 3): 1, (1, 2): 1, (1, 3): 1}
GOLDEN_RATIO = (1 + np.sqrt(5)) / 2
QUOTIENT_EDEN = [0, 1, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 25, 26, 28, 29, 30]
LIFE_EDEN = [*QUOTIENT_EDEN, 33, 35]
GOLDEN_PAIR = Neighborhood('lattice', {'offsets': ((0,), (1,))})
IDENTITY = '1'
IDENTITY_WORDS = ('', IDENTITY)
IDENTIFIER = re.compile(r'^[A-Za-z_]\w*$')
TOKEN = re.compile(r'^([A-Za-z_]\w*)(?:\^(-?\d+))?$')
LAMPLIGHTER_RECURSION = 'a = (a, b)(1, 2), b = (a, b)'
BOOLEAN = FiniteEnumeratedSet([0, 1])
YEAST_NODES = ('Cln3', 'MBF', 'SBF', 'Cln1_2', 'Cdh1', 'Swi5', 'Cdc20', 'Clb5_6', 'Sic1', 'Clb1_2', 'Mcm1')
YEAST_INPUTS = {
    'Cln3': (),
    'MBF': (('Cln3', 1), ('Clb1_2', -1)),
    'SBF': (('Cln3', 1), ('Clb1_2', -1)),
    'Cln1_2': (('SBF', 1),),
    'Cdh1': (('Cln1_2', -1), ('Clb5_6', -1), ('Clb1_2', -1), ('Cdc20', 1)),
    'Swi5': (('Clb1_2', -1), ('Mcm1', 1), ('Cdc20', 1)),
    'Cdc20': (('Clb1_2', 1), ('Mcm1', 1)),
    'Clb5_6': (('MBF', 1), ('Cdc20', -1), ('Sic1', -1)),
    'Sic1': (('Cln1_2', -1), ('Clb5_6', -1), ('Clb1_2', -1), ('Cdc20', 1), ('Swi5', 1)),
    'Clb1_2': (('Clb5_6', 1), ('Mcm1', 1), ('Cdc20', -1), ('Cdh1', -1), ('Sic1', -1)),
    'Mcm1': (('Clb5_6', 1), ('Clb1_2', 1)),
}
YEAST_DECAYING = ('Cln3', 'Cln1_2', 'Swi5', 'Cdc20', 'Mcm1')
YEAST_START = ('Cln3', 'Cdh1', 'Sic1')


class MemoryNeighborhood(BaseNeighborhood):
    """Memory set of a cellular automaton on a group, the words `s` whose cells `g s` the cell at `g` reads."""

    def __init__(self, elements: Sequence[str], *, label: str = 'neighborhood') -> None:
        super().__init__(label)
        self.elements = elements

    def _get_slots(self) -> tuple[str, ...]:
        """Return the words of the memory set, in the order a rule reads them."""
        return self.prepare().elements_

    def _join_slots(self, base: Hashable, slot: Hashable) -> str:
        """Return the word `b s` of a word `s` read after a word `b`, `1` for the identity."""
        parts = [str(part) for part in (base, slot) if str(part).strip() not in IDENTITY_WORDS]
        return '*'.join(parts) or IDENTITY

    def _get_from_slots(self, slots: Sequence[Hashable]) -> 'MemoryNeighborhood':
        """Return the memory set of other words."""
        return MemoryNeighborhood(tuple(str(slot) for slot in slots))

    def _get_centered(self) -> 'MemoryNeighborhood':
        """Return the memory set with the identity, the cell itself, first."""
        return MemoryNeighborhood((IDENTITY, *self.elements))

    def _count_centers(self, n_dim: int | None = None) -> int:
        """Return the number of words of the memory set that read the cell itself."""
        del n_dim
        return sum(element.strip() in IDENTITY_WORDS for element in self.prepare().elements_)

    def _get_spaces(self) -> tuple[type, ...]:
        """Return the classes of the spaces a memory set is read on."""
        return (CayleySpace,)

    def _prepare(self, context: None = None) -> None:
        """Set `elements_`, the words of the memory set as strings."""
        super()._prepare(context)
        self.elements_ = tuple(str(element) for element in self.elements)


class CayleySpace(BaseSpace):
    """Space of the elements of a finite group, joined by its generators, numbered by word length and discovery."""

    _space_tag: ClassVar[str] = 'lattice'

    def __init__(self, group: object, *, label: str = 'space') -> None:
        super().__init__(label)
        self.group = group

    def _get_tags(self) -> Tags:
        """Return the tags of the space, with the extra `algebra`, whose GAP enumerates the group."""
        return dataclasses.replace(super()._get_tags(), extras=frozenset({'algebra'}))

    def _parse_word(self, text: str) -> list[int]:
        """Return a word written as `a*b^-1*a^2` as signed generator numbers, generator `i` numbered `i + 1`."""
        if text.strip() in IDENTITY_WORDS:
            return []
        letters: list[int] = []
        for factor in text.replace(' ', '').split('*'):
            match = TOKEN.match(factor)
            assert match is not None
            letter = self.generators_.index(match.group(1)) + 1
            exponent = int(match.group(2) or 1)
            letters += [letter if exponent > 0 else -letter] * abs(exponent)
        return letters

    @staticmethod
    def _enumerate(identity: object, letters: list[object]) -> tuple[list[list[int]], list[list[int]], list[int]]:
        """Return the word and the neighbours by letter of every site, and the ball sizes, by a breadth-first search."""
        elements: list[object] = [identity]
        words: list[list[int]] = [[]]
        rows = [[-1] * len(letters)]
        sites = {str(elements[0]): 0}
        frontier, sizes = [0], [1]
        while frontier:
            found: list[int] = []
            for site, column in ((site, column) for site in frontier for column in range(len(letters))):
                if rows[site][column] != -1:
                    continue
                element = elements[site] * letters[column]
                neighbour = sites.get(str(element))
                if neighbour is None:
                    elements.append(element)
                    neighbour = sites[str(element)] = len(elements) - 1
                    words.append([*words[site], (column // 2 + 1) * (-1 if column % 2 else 1)])
                    rows.append([-1] * len(letters))
                    found.append(neighbour)
                rows[site][column] = neighbour
                rows[neighbour][column + 1 if column % 2 == 0 else column - 1] = site
            if found:
                sizes.append(len(elements))
            frontier = found
        return words, rows, sizes

    def _prepare(self, context: None = None) -> None:
        """Enumerate the sites and set their words and their neighbours by generator."""
        super()._prepare(context)
        libgap = load_extra('sage.all__sagemath_gap', 'algebra', 'CayleySpace').libgap
        group = self.group if hasattr(self.group, 'GeneratorsOfGroup') else libgap(self.group)
        generators = list(libgap.GeneratorsOfGroup(group))
        names = [str(generator) for generator in generators]
        if not all(IDENTIFIER.match(name) for name in names) or len(set(names)) != len(names):
            names = [chr(ord('a') + index) for index in range(len(names))]
        self.generators_ = tuple(names)
        letters = [generator**sign for generator in generators for sign in (1, -1)]
        words, rows, sizes = self._enumerate(libgap.One(group), letters)
        self.generator_table_ = np.asarray(rows, dtype=np.int64)
        self.words_ = [
            '*'.join(self.generators_[abs(letter) - 1] + ('' if letter > 0 else '^-1') for letter in word) or IDENTITY
            for word in words
        ]
        self.lengths_ = np.asarray([len(word) for word in words], dtype=np.int64)
        self.ball_sizes_ = sizes
        self.edges_ = [
            (site, int(self.generator_table_[site, 2 * generator]), generator)
            for generator in range(self.generator_table_.shape[1] // 2)
            for site in range(self.generator_table_.shape[0])
        ]
        self.size_ = len(self.words_)
        self.n_dim_ = 1
        self.shape_ = (self.size_,)
        self.periodic_ = True
        self.default_visual_ = None

    def _has_sites(self) -> bool:
        """Check whether the space has sites joined by neighbours, its group elements."""
        return True

    def _get_lacks(self) -> frozenset[str]:
        """Return the options lattices offer that a Cayley graph does not: image visuals."""
        return frozenset({'image'})

    def _get_default_neighborhood(self) -> MemoryNeighborhood:
        """Return the memory set of the generators and their inverses."""
        return MemoryNeighborhood(tuple(word for name in self.generators_ for word in (name, f'{name}^-1')))

    def _get_index_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site `g s` of every site `g` and element `s` of a memory set."""
        assert isinstance(neighborhood, MemoryNeighborhood)
        elements = neighborhood.prepare().elements_
        table = np.empty((self.size_, len(elements)), dtype=np.intp)
        for position, element in enumerate(elements):
            sites = np.arange(self.size_)
            for letter in self._parse_word(element):
                sites = self.generator_table_[sites, 2 * (abs(letter) - 1) + (letter < 0)]
            table[:, position] = sites
        return table

    def _get_ball(self, radius: int) -> MemoryNeighborhood:
        """Return the memory set of the shortest words of the sites within a radius, the identity first."""
        sizes = self.ball_sizes_
        return MemoryNeighborhood(tuple(self.words_[: sizes[min(radius, len(sizes) - 1)]]))

    def _get_neighbor_pairs(self, layer: str | None = None) -> list[tuple[int, int]]:
        """Return the pairs of distinct sites joined by an edge of the Cayley graph, each pair once."""
        del layer
        found = {frozenset((first, second)): (first, second) for first, second, _ in self.edges_ if first != second}
        return list(found.values())


class BooleanNodeElement(Element):
    """Nodes of a Boolean network, each 0 or 1."""

    def __init__(self, label: str, *, x: Annotated[object, BOOLEAN] = 0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


class ThresholdFunctionInteraction(Interaction):
    """Update of a node by the sign of the weighted sum of its active inputs, held or decayed at zero."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        inputs: tuple[Role, ...],
        weights: Sequence[float] = (),
        decays: bool = False,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.weights = weights
        self.decays = decays

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of a node from its weighted input."""
        super()._prepare(context)
        weights = context.get_value('weights') if self.inputs else ()
        inputs = [context.get_value(f'{label}.x') for label in self.inputs]
        total = sum((weight * x for weight, x in zip(weights, inputs, strict=True)), start=SR(0))
        x = context.get_value(f'{self.target}.x')
        unchanged = 0 if self.decays else x
        self.laws_ = [DynamicLaw(target=x, update=where(total > 0, 1, where(total < 0, 0, unchanged)))]


class TruthTablesInteraction(Interaction):
    """Update of every node of a group by its own truth table of its `k` inputs, synchronous or one node at a time."""

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'nodes',
        k: int = 2,
        update: str = 'synchronous',
        annealed: bool = False,
        bias: float = 0.5,
        inputs: tuple[tuple[int, ...], ...] | None = None,
        table: tuple[tuple[int, ...], ...] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.update = update
        self.annealed = annealed
        self.bias = bias
        self.inputs = inputs
        self.table = table

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next values of the nodes by their tables, which draw when annealed or asynchronous."""
        super()._prepare(context)
        nodes = context.get_value(self.target)
        random = self.annealed or self.update == 'asynchronous'
        self.laws_ = [
            DynamicLaw(target=nodes.x, update=Call(self._get_next, (nodes.x,), random=random, vectorized=True)),
        ]

    def _get_next(self, t: float, x: npt.ArrayLike, random_state: np.random.Generator | None = None) -> IntArray:
        """Return the next values of the nodes, which may come with leading axes of configurations."""
        del t
        values = np.asarray(x).astype(np.int64)
        size = values.shape[-1]
        if self.annealed and random_state is not None:
            table = (random_state.random((size, 2**self.k)) < self.bias).astype(np.int64)
            inputs = random_state.random((size, size)).argsort(axis=1)[:, : self.k]
        else:
            inputs = np.asarray(self.inputs, dtype=np.int64)
            table = np.asarray(self.table, dtype=np.int64)
        weights = 2 ** np.arange(self.k - 1, -1, -1)
        if self.update == 'synchronous' or random_state is None:
            return table[np.arange(size), values[..., inputs] @ weights]
        values = values.copy()
        for node in random_state.integers(size, size=(size,)):
            values[node] = table[node, values[inputs[node]] @ weights]
        return values


def _random_boolean_network(
    *,
    n_nodes: int = 20,
    k: int = 2,
    bias: float = 0.5,
    update: str = 'synchronous',
    annealed: bool = False,
    random_state: int | None = None,
) -> System:
    """Return a Kauffman random Boolean network `nodes` whose `functions` hold the inputs and truth tables."""
    rng = check_random_state(random_state)
    x = rng.integers(2, size=n_nodes)
    nodes = BooleanNodeElement('nodes', x=x, n_members=n_nodes)
    inputs = table = None
    if not annealed:
        drawn = [rng.choice(n_nodes, size=k, replace=False) for _ in range(n_nodes)]
        inputs = tuple(tuple(int(item) for item in row) for row in drawn)
        entries = rng.random((n_nodes, 2**k)) < bias
        table = tuple(tuple(int(item) for item in row) for row in entries)
    functions = TruthTablesInteraction(
        'functions',
        target='nodes',
        k=k,
        update=update,
        annealed=annealed,
        bias=bias,
        inputs=inputs,
        table=table,
    )
    return System(components=[nodes, functions], backend=NumpyBackend(), random_state=random_state)


def _yeast_cell_cycle() -> System:
    """Return the Boolean network of the budding yeast cell cycle of Li et al., started in the G1 state."""
    nodes = [BooleanNodeElement(name, x=int(name in YEAST_START)) for name in YEAST_NODES]
    functions = [
        ThresholdFunctionInteraction(
            f'regulation_{name}',
            target=name,
            inputs=tuple(source for source, _ in YEAST_INPUTS[name]),
            weights=[float(weight) for _, weight in YEAST_INPUTS[name]],
            decays=name in YEAST_DECAYING,
        )
        for name in YEAST_NODES
    ]
    return System(components=[*nodes, *functions])


def _lamplighter(gap: ModuleType) -> object:
    """Return the lamplighter group as the automaton group of Grigorchuk and Zuk."""
    gap.libgap.LoadPackage('automgrp')
    return gap.libgap.AutomatonGroup(LAMPLIGHTER_RECURSION)


class CellElement(Element):
    """Cells of an automaton with the values 0 and 1, one per site of a space."""

    def __init__(self, label, alive: Annotated[int, FiniteEnumeratedSet([0, 1])] = 0, space=None):
        super().__init__(label, space=space)
        self.alive = alive


class SubshiftCellElement(Element):
    """Cells whose value has a subshift as its allowed values, one per site of a space."""

    def __init__(self, label, *, subshift=None, space=None):
        super().__init__(label, states={'alive': 0}, space=space)
        self.subshift = subshift

    def _get_hints(self):
        """Return the subshift as the allowed values of the cells, which is no value itself."""
        return {'alive': Annotated[int, self.subshift]}


def _rule_laws(s, *, value, neighborhood, **settings):
    """Return the update law of the cells by a rule of their neighbourhood."""
    params = {'neighborhood': neighborhood, **settings}
    return [DynamicLaw(target=s.get_value('cells.alive'), update=value, update_params=params, label='rule')]


def _automaton_system(space, neighborhood, value, **settings):
    """Return the system of an automaton of a space, a neighbourhood, and a rule with its settings."""
    laws = functools.partial(_rule_laws, value=value, neighborhood=neighborhood, **settings)
    interaction = Interaction('rule', laws=laws)
    return System(components=[CellElement('cells', space=space), interaction])


def _subshift_system(space, neighborhood, forbidden, states=2):
    """Return the system of a group of cells whose state has a subshift as its allowed values."""
    domain = Subshift(neighborhood, forbidden, states)
    return System(components=[SubshiftCellElement('cells', subshift=domain, space=space)])


class GoldenCellElement(Element):
    """Cells of the golden mean shift, written as a plain element with the subshift in `Annotated`."""

    def __init__(self, label, alive: Annotated[int, Subshift(GOLDEN_PAIR, ((1, 1),))] = 0, space=None):
        super().__init__(label, space=space)
        self.alive = alive


def test_automaton_reads_a_subshift_in_the_annotation_of_a_plain_element():
    """Test that six cells of the golden mean shift hold 21 words, and that two adjacent ones are not one of them."""
    golden = System(components=[GoldenCellElement('cells', space=LatticeSpace(6, boundary='fixed'))])
    assert _automaton('count', golden).count == 21
    assert not _automaton('admissible', golden, kind_params={'configuration': np.array([0, 1, 1, 0, 0, 0])}).admissible


def _automaton(kind, source, **settings):
    """Return the decision or measure of an automaton for one kind."""
    return automaton(source, kind=kind, **settings)


def _law(system):
    """Return the local rule that the one interaction of a system sets on the cells."""
    label = system._get_elements()[0].label
    namespace = SimpleNamespace(**{label: SimpleNamespace(alive=var('alive'))}, t=var('t'))
    (law,) = clone(system._get_interactions()[0])._prepare_in(namespace).laws_[0]._get_terms()
    return LocalRuleLaw._get_local_rule_of(law)


def _step(system, configuration):
    """Return the image of a configuration under one run of the law of a system."""
    inputs = {'space': system._get_elements()[0].space, 'alive': np.asarray(configuration)}
    return _law(system)._get_value(inputs)


def _elementary(number, size):
    """Return an elementary automaton by its Wolfram number on a ring."""
    patterns = [(left, center, right) for left in (0, 1) for center in (0, 1) for right in (0, 1)]
    table = {pattern: (number >> (4 * pattern[0] + 2 * pattern[1] + pattern[2])) & 1 for pattern in patterns}
    return _automaton_system(
        LatticeSpace(size),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        table,
        rule='table',
    )


def _cycle(gap, size):
    """Return the cyclic group of an order as a group space."""
    return CayleySpace(gap.PermutationGroup([[tuple(range(1, size + 1))]]))


@pytest.mark.extra('algebra')
def test_life_is_not_surjective_with_a_garden_of_eden():
    """Test that Life on a 6 x 6 torus is not surjective and that the found configuration has no preimage."""
    life = _automaton_system(
        LatticeSpace((6, 6)),
        Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}),
        LIFE,
        rule='outer-totalistic',
    )
    assert not _automaton('surjective', life, kind_params={'method': 'sat'}).surjective
    eden = _automaton('garden-of-eden', life, random_state=0).pattern
    assert eden is not None
    garden = _automaton('garden-of-eden', life, random_state=0, kind_params={'window': range(36), 'n_tries': 1})
    assert garden.pattern is not None


@pytest.mark.extra('algebra')
def test_enumeration_and_sat_agree():
    """Test that enumeration and SAT decide injectivity and pre-injectivity alike on small rings."""
    for number in (15, 30, 90, 170, 204):
        automaton = _elementary(number, 8)
        enumerated = _automaton('injective', automaton, kind_params={'method': 'enumeration'}).injective
        assert enumerated == _automaton('injective', automaton, kind_params={'method': 'sat'}).injective, number
        window = [2, 3]
        enumerated = _automaton('pre-injective', automaton, kind_params={'window': window, 'method': 'enumeration'})
        solved = _automaton('pre-injective', automaton, kind_params={'window': window, 'method': 'sat'})
        assert enumerated.pre_injective == solved.pre_injective, number


def test_enumeration_limit_raises():
    """Test that enumeration of too many configurations raises an error that names the SAT method."""
    with pytest.raises(AnalysisError, match='SAT method'):
        _automaton('injective', _elementary(30, 40), kind_params={'method': 'enumeration'})


def test_inverse_of_the_shift_is_the_opposite_shift():
    """Test that the inverse of the shift reads the other neighbour, and that their composition is the identity."""
    shift = _automaton_system(LatticeSpace(8), Neighborhood('lattice', {'offsets': ((1,),)}), {(1,): 1}, rule='table')
    back = _automaton('inverse', shift, kind_params={'max_radius': 1}).inverse
    configuration = np.random.default_rng(0).integers(2, size=8)
    np.testing.assert_array_equal(_step(back, configuration), np.roll(configuration, 1))
    composition = _automaton('compose', shift, kind_params={'second': back}).composition
    np.testing.assert_array_equal(_step(composition, configuration), configuration)
    assert _automaton('inverse', _elementary(30, 8)).inverse is None


@pytest.mark.extra('algebra')
def test_inverse_on_a_group_space(gap):
    """Test that the inverse of the rotation of the cyclic group of order 6 is found within the ball of radius 1."""
    rotation = _automaton_system(_cycle(gap, 6), MemoryNeighborhood(('a',)), {(1,): 1}, rule='table')
    configuration = np.array([1, 0, 0, 1, 1, 0])
    back = _automaton('inverse', rotation, kind_params={'max_radius': 1}).inverse
    np.testing.assert_array_equal(_step(back, _step(rotation, configuration)), configuration)


@pytest.mark.extra('algebra')
def test_laplacian_over_gf2_matches_its_circulant(gap):
    """Test that the Laplacian of a 5-cycle over GF(2) is invertible as its circulant.

    The Laplacian is the discrete Laplacian on the cycle of length 5.
    """
    space = _cycle(gap, 5)
    laplacian = _automaton_system(
        space,
        MemoryNeighborhood(('a^-1', '1', 'a')),
        (1, -2, 1),
        rule='linear',
        rule_params={'field': 'GF(2)'},
    )
    column = np.zeros(5, dtype=int)
    column[[1, 4]] = 1
    expected = matrix(GF(2), circulant(column).tolist()).is_invertible()
    assert _automaton('injective', laplacian).injective == expected
    assert _automaton('surjective', laplacian).surjective == expected
    configuration = np.array([1, 0, 0, 1, 0])
    neighbours = space.prepare()._get_index_table(MemoryNeighborhood(('a^-1', 'a')))
    np.testing.assert_array_equal(_step(laplacian, configuration), configuration[neighbours].sum(axis=1) % 2)


@pytest.mark.slow
def test_linear_automaton_on_the_integers():
    """Test that rule 90 is surjective but not invertible on Z, and the identity plus shift over QQ likewise."""
    rule90 = _automaton_system(
        LatticeSpace(7),
        Neighborhood('lattice', {'offsets': ((-1,), (1,))}),
        (1, 1),
        rule='linear',
        rule_params={'field': 'GF(2)'},
    )
    assert _automaton('surjective', rule90, kind_params={'infinite': True}).surjective
    assert _automaton('pre-injective', rule90, kind_params={'infinite': True}).pre_injective
    assert not _automaton('injective', rule90, kind_params={'infinite': True}).injective
    shift = _automaton_system(
        LatticeSpace(7),
        Neighborhood('lattice', {'offsets': ((1,),)}),
        (2,),
        rule='linear',
        rule_params={'field': 'QQ'},
    )
    assert _automaton('injective', shift, kind_params={'infinite': True}).injective
    assert _automaton('injective', shift).injective


def test_golden_mean_shift_entropy_nears_log_phi():
    """Test that the entropy of the golden mean shift on growing windows decreases towards log2 of phi."""
    golden = _subshift_system(LatticeSpace(10, boundary='fixed'), GOLDEN_PAIR, ((1, 1),))
    windows = [LatticeSpace(length, boundary='fixed') for length in (10, 16, 22)]
    entropies = _automaton('entropy', golden, kind_params={'windows': windows}).entropy
    assert np.all(np.diff(entropies) < 0)
    assert entropies[-1] == pytest.approx(np.log2(GOLDEN_RATIO), abs=0.02)


def test_configuration_entropy_of_an_automaton_image():
    """Test that the image of a surjective rule has full entropy and that of the majority rule less."""
    windows = [LatticeSpace(12, boundary='fixed')]
    assert _automaton('entropy', _elementary(90, 12), kind_params={'windows': windows}).entropy[0] == pytest.approx(1.0)
    majority = _automaton_system(
        LatticeSpace(12),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        {2: 1, 3: 1},
        rule='totalistic',
    )
    assert _automaton('entropy', majority, kind_params={'windows': windows}).entropy[0] < 0.9


@pytest.mark.slow
def test_spatial_entropy_rate_does_not_increase():
    """Test that rule 18 from a random configuration of a large ring never raises the spatial entropy rate.

    The block estimates of length 6 on 20,000 cells fluctuate by about 0.02, so rises within that are estimation error,
    while the rate falls by more than 0.2 in all.
    """
    rule = _elementary(18, 20000)
    rows = [np.random.default_rng(0).integers(2, size=20000)]
    for _ in range(20):
        rows.append(_step(rule, rows[-1]))
    rates = entropy(np.stack(rows).T, kind='rate', kind_params={'dimension': 6}).entropy
    assert np.diff(rates).max() < 0.03
    assert rates[-1] < rates[0] - 0.2


def test_difference_pattern_spreads_at_the_speed_of_light():
    """Test that a flip under rule 30 spreads at most one cell per step on each side."""
    rule = _elementary(30, 41)
    differences = _automaton(
        'difference',
        rule,
        kind_params={'configuration': np.zeros(41, dtype=int), 'site': 20, 'n_steps': 10},
    ).differences
    widths = differences.sum(axis=1)
    assert widths[0] == 1
    assert (widths <= 2 * np.arange(11) + 1).all()
    assert widths[-1] > 5


def test_kind_reads_its_system():
    """Test that a subshift is rejected by a decision, and a setting another kind reads by the check."""
    golden = _subshift_system(LatticeSpace(5), GOLDEN_PAIR, ((1, 1),))
    with pytest.raises(AnalysisError, match='reads a system with an automaton or a linear automaton'):
        automaton(golden)
    with pytest.raises(AnalysisError, match="does not read 'n_tries'"):
        automaton(golden, kind_params={'n_tries': 3})
    with pytest.raises(AnalysisError, match='reads a system with a subshift, not ndarray'):
        automaton(np.zeros(3), kind='count')
    with pytest.raises(AnalysisError, match='needs configuration'):
        automaton(golden, kind='admissible')


@pytest.mark.extra('algebra')
def test_reference_values_on_a_lattice():
    """Test that the decisions, gardens of Eden, inverses, and compositions on lattices keep their recorded values."""
    life = _automaton_system(
        LatticeSpace((6, 6)),
        Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}),
        LIFE,
        rule='outer-totalistic',
    )
    assert not _automaton('surjective', life).surjective
    assert not _automaton('injective', life).injective
    assert np.flatnonzero(_automaton('garden-of-eden', life, random_state=0).pattern).tolist() == LIFE_EDEN
    majority = _automaton_system(
        LatticeSpace(5),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        lambda total: total >= 2,
        rule='totalistic',
    )
    assert _automaton('garden-of-eden', majority).pattern.tolist() == [0, 0, 1, 0, 1]
    assert _automaton('garden-of-eden', _elementary(90, 8)).pattern.tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
    decisions = {
        number: (
            _automaton('injective', _elementary(number, 8)).injective,
            _automaton('pre-injective', _elementary(number, 8), kind_params={'window': [2, 3]}).pre_injective,
        )
        for number in (15, 30, 90, 170, 204)
    }
    assert decisions == {
        15: (True, True),
        30: (False, True),
        90: (False, True),
        170: (True, True),
        204: (True, True),
    }
    shift = _automaton_system(LatticeSpace(8), Neighborhood('lattice', {'offsets': ((1,),)}), {(1,): 1}, rule='table')
    assert _automaton('inverse', _elementary(30, 8)).inverse is None
    back = _automaton('inverse', shift).inverse
    assert _law(back).over.prepare().offsets_ == ((-1,), (0,), (1,))
    assert _law(back).rule.n_states == 2
    assert sorted(pattern for pattern, value in _law(back).rule.mapping.items() if value) == [
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    ]
    composition = _automaton('compose', shift, kind_params={'second': back}).composition
    assert _law(composition).over.prepare().offsets_ == ((0,), (1,), (2,))
    configurations = np.zeros((8, 8), dtype=int)
    configurations[:, :3] = list(itertools.product((0, 1), repeat=3))
    assert _step(composition, configurations)[:, 0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert _step(composition, [1, 0, 1, 1, 0, 0, 0, 1]).tolist() == [1, 0, 1, 1, 0, 0, 0, 1]


@pytest.mark.extra('algebra')
def test_reference_values_on_a_group(gap):
    """Test that the kinds on a cyclic group and on a quotient of the lamplighter group keep their recorded values."""
    space = _cycle(gap, 6)
    rotation = _automaton_system(space, MemoryNeighborhood(('a',)), {(1,): 1}, rule='table')
    assert _step(rotation, [1, 0, 0, 1, 1, 0]).tolist() == [0, 1, 1, 0, 0, 1]
    assert space.prepare()._get_index_table(MemoryNeighborhood(('a',))).ravel().tolist() == [1, 3, 0, 5, 2, 4]
    assert _automaton('injective', rotation).injective
    assert _automaton('surjective', rotation).surjective
    assert _automaton('pre-injective', rotation, kind_params={'window': [1, 2]}).pre_injective
    assert _automaton('garden-of-eden', rotation, random_state=0, kind_params={'n_tries': 5}).pattern is None
    back = _automaton('inverse', rotation, kind_params={'max_radius': 1}).inverse
    assert _law(back).over.elements == ('1', 'a', 'a^-1')
    assert sorted(pattern for pattern, value in _law(back).rule.mapping.items() if value) == [
        (0, 0, 1),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 1),
    ]
    lamplighter = _lamplighter(gap)
    quotient = CayleySpace(gap.libgap.PermGroupOnLevel(lamplighter, 3))
    memory = MemoryNeighborhood(('1', 'a', 'b'))
    parity = _automaton_system(quotient, memory, lambda total: total % 2, rule='totalistic')
    assert _automaton('injective', parity, kind_params={'method': 'sat'}).injective
    assert _automaton('surjective', parity, kind_params={'method': 'sat'}).surjective
    majority = _automaton_system(quotient, memory, lambda total: total >= 2, rule='totalistic')
    assert not _automaton('injective', majority).injective
    assert not _automaton('pre-injective', majority, kind_params={'window': [0, 1]}).pre_injective
    assert np.flatnonzero(_automaton('garden-of-eden', majority, random_state=0).pattern).tolist() == QUOTIENT_EDEN
    linear = _automaton_system(quotient, memory, (1, 1, 1), rule='linear', rule_params={'field': 'GF(2)'})
    assert _automaton('matrix', linear).matrix.rank() == 32
    assert _automaton('injective', linear).injective
    assert _automaton('surjective', linear).surjective


@pytest.mark.extra('algebra')
def test_reference_values_of_linear_decisions_and_measures(gap):
    """Test that the linear decisions, the difference pattern, and the entropies keep their recorded values."""
    rule90 = _automaton_system(
        LatticeSpace(6),
        Neighborhood('lattice', {'offsets': ((-1,), (1,))}),
        (1, 1),
        rule='linear',
        rule_params={'field': 'GF(2)'},
    )
    assert not _automaton('injective', rule90).injective
    assert not _automaton('surjective', rule90).surjective
    assert not _automaton('injective', rule90, kind_params={'infinite': True}).injective
    assert _automaton('surjective', rule90, kind_params={'infinite': True}).surjective
    assert _automaton('pre-injective', rule90, kind_params={'infinite': True}).pre_injective
    memory = MemoryNeighborhood(('a^-1', '1', 'a'))
    laplacian = _automaton_system(_cycle(gap, 5), memory, (1, -2, 1), rule='linear', rule_params={'field': 'GF(2)'})
    assert _step(laplacian, [1, 0, 0, 1, 0]).tolist() == [0, 0, 1, 0, 1]
    assert not _automaton('pre-injective', laplacian).pre_injective
    settings = {'configuration': np.zeros(41, dtype=int), 'site': 20, 'n_steps': 10}
    differences = _automaton('difference', _elementary(30, 41), kind_params=settings).differences
    assert differences.sum(axis=1).tolist() == [1, 3, 3, 6, 4, 9, 5, 12, 7, 12, 11]
    golden = _subshift_system(LatticeSpace(10), GOLDEN_PAIR, ((1, 1),))
    windows = [LatticeSpace(length, boundary='fixed') for length in (10, 20)]
    entropies = _automaton('entropy', golden, kind_params={'windows': windows}).entropy
    assert entropies.tolist() == pytest.approx([0.7169925001442313, 0.7056179025755023])
    natural = _automaton('entropy', golden, kind_params={'windows': windows[1:], 'base': np.e}).entropy
    assert natural.tolist() == pytest.approx([0.4890970597228316])
    majority = _automaton_system(
        LatticeSpace(12),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        {2: 1, 3: 1},
        rule='totalistic',
    )
    image = _automaton('entropy', majority, kind_params={'windows': [LatticeSpace(12, boundary='fixed')]}).entropy
    assert image.tolist() == pytest.approx([0.8954196310386876])


@pytest.mark.slow
def test_rule_90_matrix_and_step_agree():
    """Test that rule 90 on a ring of 6 cells steps as its matrix over GF(2) maps, with recorded entries and symbol."""
    rule90 = _automaton_system(
        LatticeSpace(6),
        Neighborhood('lattice', {'offsets': ((-1,), (1,))}),
        (1, 1),
        rule='linear',
        rule_params={'field': 'GF(2)'},
    )
    configuration = np.array([1, 0, 1, 1, 0, 0])
    found = _automaton('matrix', rule90).matrix
    entries = np.asarray([[int(entry) for entry in row] for row in found.rows()])
    np.testing.assert_array_equal(_step(rule90, configuration), entries @ configuration % 2)
    assert entries.tolist() == [
        [0, 1, 0, 0, 0, 1],
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
        [1, 0, 0, 0, 1, 0],
    ]
    assert found.rank() == 4
    assert str(_automaton('polynomial', rule90).polynomial) == 'x0^-1 + x0'


def test_reference_values_of_polynomials_and_matrices():
    """Test that the Laplacian over QQ and GF(3) and a rule on a plane keep their recorded matrices and symbols."""
    laplacian = _automaton_system(
        LatticeSpace(5),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        (1, -2, 1),
        rule='linear',
        rule_params={'field': 'QQ'},
    )
    polynomial = _automaton('polynomial', laplacian).polynomial
    assert str(polynomial) == 'x0^-1 - 2 + x0'
    assert sorted(polynomial.exponents()) == [-1, 0, 1]
    assert polynomial(1) == 0
    assert _automaton('matrix', laplacian).matrix.rank() == 4
    modular = _automaton_system(
        LatticeSpace(5),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        (1, -2, 1),
        rule='linear',
        rule_params={'field': 'GF(3)'},
    )
    assert str(_automaton('polynomial', modular).polynomial) == 'x0^-1 + 1 + x0'
    assert [int(entry) for entry in _automaton('matrix', modular).matrix.rows()[0]] == [1, 1, 0, 0, 1]
    offsets = Neighborhood('lattice', {'offsets': ((1, 0), (0, -1))})
    plane = _automaton_system(LatticeSpace((3, 3)), offsets, (1, 1), rule='linear', rule_params={'field': 'GF(2)'})
    assert str(_automaton('polynomial', plane).polynomial) == 'x0 + x1^-1'


@pytest.mark.extra('algebra')
def test_matrix_on_a_ball_and_polynomial_without_offsets_raise(gap):
    """Test that a matrix on a lattice with fixed edges and a polynomial on a memory set are rejected."""
    fixed = _automaton_system(
        LatticeSpace(5, boundary='fixed'),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        (1, 1, 1),
        rule='linear',
    )
    with pytest.raises(AnalysisError, match='not on a ball'):
        _automaton('matrix', fixed)
    group = _automaton_system(_cycle(gap, 5), MemoryNeighborhood(('a',)), (1,), rule='linear')
    with pytest.raises(AnalysisError, match='with offsets'):
        _automaton('polynomial', group)


def test_local_map_is_read_by_the_decisions():
    """Test that Life keeps the hash of its recorded local map, read from the run on a torus of 3 x 3 cells."""
    neighbors = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})._get_offsets(2)
    positions = [4, *[(1 + first) * 3 + (1 + second) for first, second in neighbors]]
    configurations = np.zeros((512, 9), dtype=int)
    configurations[:, positions] = list(itertools.product((0, 1), repeat=9))
    life = _automaton_system(
        LatticeSpace((3, 3)),
        Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'}),
        LIFE,
        rule='outer-totalistic',
    )
    local_map = _step(life, configurations)[:, 4]
    assert local_map.size == 512
    assert int(local_map.sum()) == 140
    assert hashlib.sha256(local_map.astype(np.int64).tobytes()).hexdigest()[:16] == '9c774357e78bfee0'


def test_rule_values_outside_the_states_raise():
    """Test that a rule returning a value outside 0 to states - 1 is rejected."""
    wrong = _automaton_system(
        LatticeSpace(5),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        lambda total: total,
        rule='totalistic',
    )
    with pytest.raises(AnalysisError, match='outside the integers 0 to 1'):
        automaton(wrong)


def test_rules_that_are_no_map_of_configurations_raise():
    """Test that a stochastic rule, an asynchronous rule, a rule naming a constant, and two rules are rejected."""
    rule = {1: 1}
    space = LatticeSpace(5)
    with pytest.raises(AnalysisError, match='synchronous'):
        automaton(
            _automaton_system(
                space,
                Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
                rule,
                rule='totalistic',
            ).set_params(solver=IterationSolver(schedules={'rule': 'random-sequential'})),
        )

    def needs_degree(*values, degree):
        """Return a rule value that needs the degree of the site."""
        return sum(values) // degree

    with pytest.raises(AnalysisError, match='of the cells alone'):
        automaton(_automaton_system(space, Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), needs_degree))
    double = _automaton_system(
        space,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        rule,
        rule='totalistic',
    )
    first = double._get_interactions()[0]
    double.components = [*double._get_elements(), first, Interaction('again', laws=first.laws)]
    with pytest.raises(AnalysisError, match='one local rule'):
        automaton(double)


def test_composition_runs_in_a_simulation():
    """Test that the system of a composition runs as the identity in a simulation."""
    shift = _automaton_system(LatticeSpace(8), Neighborhood('lattice', {'offsets': ((1,),)}), {(1,): 1}, rule='table')
    back = _automaton('inverse', shift).inverse
    composition = _automaton('compose', shift, kind_params={'second': back}).composition
    start = np.array([1, 0, 1, 1, 0, 0, 0, 1])
    assert isinstance(composition, System)
    trajectory = composition.prepare({'cells.alive': start}).simulate(horizon=np.arange(2.0))
    np.testing.assert_array_equal(trajectory.get_values('cells.alive')[-1].astype(int), start)


def test_golden_mean_shift_counts_follow_fibonacci():
    """Test that the words of length n of the golden mean shift number F(n + 2), with the recorded larger counts."""
    counts = [
        _automaton('count', _subshift_system(LatticeSpace(length, boundary='fixed'), GOLDEN_PAIR, ((1, 1),))).count
        for length in range(1, 11)
    ]
    assert counts == [2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
    ring = _subshift_system(LatticeSpace(6), GOLDEN_PAIR, ((1, 1),))
    assert _automaton('count', ring).count == 18
    long_window = _subshift_system(LatticeSpace(30, boundary='fixed'), GOLDEN_PAIR, ((1, 1),))
    assert _automaton('count', long_window).count == 2178309


def test_violations_mark_the_forbidden_patterns():
    """Test that two adjacent ones are flagged at the first of them, and that the edge of a window is not checked."""
    window = _subshift_system(LatticeSpace(5, boundary='fixed'), GOLDEN_PAIR, ((1, 1),))
    violations = _automaton('violations', window, kind_params={'configuration': [0, 1, 1, 0, 1]}).violations
    np.testing.assert_array_equal(violations, [False, True, False, False, False])
    assert _automaton('admissible', window, kind_params={'configuration': [1, 0, 1, 0, 1]}).admissible
    ring = _subshift_system(LatticeSpace(5), GOLDEN_PAIR, ((1, 1),))
    assert _automaton('violations', ring, kind_params={'configuration': [1, 0, 0, 0, 1]}).violations.tolist() == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert not _automaton('admissible', ring, kind_params={'configuration': [1, 0, 1, 0, 1]}).admissible


def test_reference_values_of_samples():
    """Test that the golden mean shift keeps its recorded samples with fixed seeds, from zeros and from a start."""
    ring = _subshift_system(LatticeSpace(12), GOLDEN_PAIR, ((1, 1),))
    assert _automaton('sample', ring, random_state=0, kind_params={'n_sweeps': 10}).sample.tolist() == [
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
        0,
    ]
    window = _subshift_system(LatticeSpace(12, boundary='fixed'), GOLDEN_PAIR, ((1, 1),))
    assert np.flatnonzero(
        _automaton(
            'sample',
            window,
            random_state=7,
            kind_params={'n_sweeps': 5},
        ).sample,
    ).tolist() == [0, 8, 10]
    initial = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    small = _subshift_system(LatticeSpace(10), GOLDEN_PAIR, ((1, 1),))
    sample = _automaton('sample', small, random_state=3, kind_params={'n_sweeps': 3, 'configuration': initial}).sample
    assert sample.tolist() == [0, 0, 1, 0, 0, 1, 0, 1, 0, 1]


@pytest.mark.extra('algebra')
def test_reference_values_on_a_group_and_with_three_values(gap):
    """Test that subshifts on a cyclic group and over three values keep their recorded counts and samples."""
    golden = _subshift_system(_cycle(gap, 12), MemoryNeighborhood(('1', 'a')), ((1, 1),))
    assert _automaton('count', golden).count == 322
    sample = _automaton('sample', golden, random_state=0, kind_params={'n_sweeps': 20}).sample
    assert sample.tolist() == [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0]
    violations = _automaton(
        'violations',
        golden,
        kind_params={'configuration': [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]},
    ).violations
    assert np.flatnonzero(violations).tolist() == [0]
    window = _subshift_system(LatticeSpace(5, boundary='fixed'), GOLDEN_PAIR, ((0, 2), (2, 0)), 3)
    assert _automaton('count', window).count == 99
    ring = _subshift_system(LatticeSpace(8), GOLDEN_PAIR, ((0, 2), (2, 0)), 3)
    assert _automaton(
        'sample',
        ring,
        random_state=1,
        kind_params={'n_sweeps': 5},
    ).sample.tolist() == [0, 1, 1, 1, 1, 0, 0, 1]


@pytest.mark.extra('algebra')
def test_golden_mean_shift_samples_admissible_configurations(gap):
    """Test that the Markov chain keeps configurations without two adjacent ones, and rejects a bad start."""
    golden = _subshift_system(_cycle(gap, 60), MemoryNeighborhood(('1', 'a')), ((1, 1),))
    sample = _automaton('sample', golden, random_state=0, kind_params={'n_sweeps': 20}).sample
    assert _automaton('admissible', golden, kind_params={'configuration': sample}).admissible
    assert 0 < sample.mean() < 0.5
    with pytest.raises(AnalysisError, match='forbidden pattern'):
        _automaton('sample', golden, kind_params={'configuration': np.ones(60)})


class ParityInteraction(Interaction):
    """Parity of every cell and its two neighbours on a ring, as an update law with a neighbourhood."""

    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        parity = {total: total % 2 for total in range(4)}
        neighborhood = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.alive'),
                update=parity,
                update_params={'neighborhood': neighborhood, 'rule': 'totalistic'},
            ),
        ]


def test_automaton_of_a_system_with_plain_cells():
    """Test that a `System` of plain cells with a local rule is an automaton, as its declared form is."""
    neighborhood = Neighborhood('lattice', {'offsets': ((-1,), (1,))})
    interaction = Interaction(
        'rule',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('cells.alive'),
                update=(1, 1),
                update_params={'neighborhood': neighborhood, 'rule': 'linear'},
            ),
        ],
    )
    system = System(components=[Element('cells', states={'alive': 0}, space=LatticeSpace(7)), interaction])
    assert _automaton('surjective', system, kind_params={'infinite': True}).surjective
    assert not _automaton('injective', system, kind_params={'infinite': True}).injective


def test_automaton_of_an_interaction_that_sets_an_update_with_a_neighbourhood():
    """Test that an interaction whose `_prepare` sets an update law with a neighbourhood is an automaton."""
    cells = Element('cells', states={'alive': np.zeros(5, dtype=int)}, space=LatticeSpace(5))
    system = System(components=[cells, ParityInteraction('parity', target='cells')])
    declared = _automaton_system(
        LatticeSpace(5),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        {0: 0, 1: 1, 2: 0, 3: 1},
        rule='totalistic',
    )
    assert _automaton('injective', system).injective == _automaton('injective', declared).injective


def _get_brute_force(step, configurations):
    """Return the transient and the cycle length of every configuration by iterating a map one by one."""
    found = []
    for configuration in configurations:
        seen = {}
        state = tuple(configuration)
        while state not in seen:
            seen[state] = len(seen)
            state = tuple(step(np.asarray(state)))
        found.append((seen[state], len(seen) - seen[state]))
    return found


def _get_codes(configurations):
    """Return the code of every configuration of zeros and ones, the first value the most significant."""
    return configurations @ 2 ** np.arange(configurations.shape[1] - 1, -1, -1)


def test_attractors_of_rule_90_on_a_ring():
    """Test that rule 90 maps every configuration of a ring of 8 to zero and has cycles of 1 or 2 on a ring of 6."""
    eight = automaton(_elementary(90, 8), kind='attractors')
    six = automaton(_elementary(90, 6), kind='attractors')
    assert eight.attractors.size == 256
    assert [len(cycle) for cycle in eight.cycles] == [1]
    np.testing.assert_array_equal(eight.cycles[0], np.zeros((1, 8)))
    assert six.attractors.size == 64
    assert all(2 % len(cycle) == 0 for cycle in six.cycles)


@pytest.mark.slow
def test_attractors_match_the_iteration_of_every_configuration():
    """Test that the transients and cycle lengths of rule 30 on a ring of 10 are those of iterating each one."""
    result = automaton(_elementary(30, 10), kind='attractors')
    configurations = np.asarray(list(itertools.product((0, 1), repeat=10)))

    def step(cells):
        """Return the next cells of rule 30 on the ring."""
        return np.roll(cells, 1) ^ (cells | np.roll(cells, -1))

    expected = _get_brute_force(step, configurations)
    assert result.transients.tolist() == [transient for transient, _ in expected]
    lengths = np.asarray([len(cycle) for cycle in result.cycles])
    assert lengths[result.attractors].tolist() == [length for _, length in expected]
    for cycle in result.cycles:
        np.testing.assert_array_equal(np.roll(cycle, -1, axis=0), [step(cells) for cells in cycle])
        assert _get_codes(cycle)[0] == _get_codes(cycle).min()


@pytest.mark.slow
def test_attractors_of_the_yeast_cell_cycle():
    """Test that the yeast network has seven fixed points and the stationary G1 state drains 1764 of 2048 states."""
    system = _yeast_cell_cycle()
    result = automaton(system, kind='attractors')
    basins = np.bincount(result.attractors)
    largest = int(np.argmax(basins))
    g1 = [int(node.label in ('Cdh1', 'Sic1')) for node in system.prepare().system_.elements]
    assert [len(cycle) for cycle in result.cycles] == [1] * 7
    assert basins[largest] == 1764
    np.testing.assert_array_equal(result.cycles[largest], [g1])


def test_attractors_of_a_random_boolean_network_follow_its_tables():
    """Test that the attractors of a random Boolean network come from iterating its tables on every configuration."""
    system = _random_boolean_network(n_nodes=10, k=2, random_state=5)
    params = system.prepare().system_.get_params()
    table, inputs = np.asarray(params['functions__table']), np.asarray(params['functions__inputs'])
    result = automaton(system, kind='attractors')
    configurations = np.asarray(list(itertools.product((0, 1), repeat=10)))

    def step(values):
        """Return the next values of the nodes by their tables."""
        return table[np.arange(10), values[inputs] @ np.array([2, 1])]

    expected = _get_brute_force(step, configurations)
    assert result.transients.tolist() == [transient for transient, _ in expected]
    assert result.attractors.size == 1024
    assert (result.attractors >= 0).all()


def test_attractors_refuse_more_than_two_to_the_twenty_four_configurations():
    """Test that the attractors of a ring of 25 cells raise an error that names the number of configurations."""
    with pytest.raises(AnalysisError, match=r'2\^25 = 33554432 configurations'):
        automaton(_elementary(30, 25), kind='attractors')


def test_attractors_refuse_a_network_that_draws():
    """Test that an annealed or asynchronous network maps no configuration to one image."""
    for options in ({'annealed': True}, {'update': 'asynchronous'}):
        with pytest.raises(AnalysisError, match='draws nothing'):
            automaton(_random_boolean_network(n_nodes=6, k=2, **options), kind='attractors')


@pytest.mark.slow
def test_difference_of_an_ordered_boolean_network_stays_small():
    """Test that one flipped node of a network with one input per node changes few nodes, unlike three inputs."""
    distances = {}
    for k in (1, 3):
        system = _random_boolean_network(n_nodes=2000, k=k, random_state=2)
        start = np.asarray(system.prepare().system_.elements[0].x)
        result = automaton(system, kind='difference', kind_params={'configuration': start, 'site': 7, 'n_steps': 50})
        distances[k] = result.differences.sum(axis=1)
    assert distances[1][0] == 1
    assert distances[1].max() <= 5
    assert distances[3][-1] > 100


def test_difference_of_a_network_changes_several_nodes():
    """Test that the copies of a network start apart at every given node and follow its tables."""
    system = _random_boolean_network(n_nodes=30, k=2, random_state=1)
    params = system.prepare().system_.get_params()
    table, inputs = np.asarray(params['functions__table']), np.asarray(params['functions__inputs'])
    start = np.zeros(30, dtype=int)
    result = automaton(system, kind='difference', kind_params={'configuration': start, 'site': [0, 4, 9], 'n_steps': 3})
    changed = start.copy()
    changed[[0, 4, 9]] = 1
    runs = [start, changed]
    for _ in range(3):
        runs = [table[np.arange(30), run[inputs] @ np.array([2, 1])] for run in runs]
    distances = result.differences.sum(axis=1)
    assert distances[0] == 3
    assert distances[-1] == np.sum(runs[0] != runs[1])
