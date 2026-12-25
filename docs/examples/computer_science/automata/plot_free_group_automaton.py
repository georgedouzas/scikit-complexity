"""
# Majority automaton on the free group

The cells sit on a ball of radius 6 of the free group of rank 2, a tree in which every cell has four neighbours. Each
cell takes the majority value of itself and its neighbours along `a`, `a^-1`, `b`, and `b^-1`, counting only the
neighbours inside the ball, so the random start freezes within a few steps into blocks of agreeing cells.
"""

# %%
# The ball holds 1457 elements on rings by word length, colored by their state.

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import ZZ, matrix
from sage.groups.matrix_gps.finitely_generated import MatrixGroup
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

import shared.computer_science.automata._cayley as cayley
from shared.checks import check_system, expect_error
from shared.computer_science.automata import (
    BinaryCellElement,
    CayleySpace,
    CayleyVisual,
    GeneratorNeighborhood,
    MajorityRuleInteraction,
    MemoryNeighborhood,
    StateTranslationNeighborhood,
    free_group,
)
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.problems import Frame
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SpaceError, SpaceTooLargeError, ValidationError
from skcomplex.extras import load_extra
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state


class FreeGroupAutomatonSystem(BaseSystem):
    """The majority automaton on a ball of the free group.

    The ball is a tree in which every cell follows its neighbours. Every cell reads itself and the cells at its
    generators and their inverses, and takes the majority value, so the random start freezes into blocks of agreeing
    cells. Cells on the boundary count only their neighbours inside the ball. The system has the cells `cells.alive`.

    Args:
        rank:
            The number of generators.

        radius:
            The radius of the ball.

        density:
            The probability that a cell starts at 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('group', 'cellular automaton', 'majority', 'free group')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        rank: int = 2,
        radius: int = 6,
        density: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('density', group='cells', variable='alive'),),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.rank = rank
        self.radius = radius
        self.density = density

    def _get_cells(self, space: BaseSpace) -> Array:
        """Return cells that are 1 with the probability `density`, one per site of a prepared space."""
        size = space.prepare().size_
        return np.asarray(check_random_state(self.random_state).random(size) < self.density, dtype=float)

    def _build_system(self) -> System:
        """Return the system of random cells on a ball of the group and their majority rule."""
        space = CayleySpace(free_group(self.rank), ball=self.radius)
        neighborhood = GeneratorNeighborhood(space.prepare().generators_)
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=self._get_cells(space), space=space)],
            interactions=[MajorityRuleInteraction('majority', target='cells', neighborhood=neighborhood)],
        )


SYSTEM = 'free_group_automaton'

system = FreeGroupAutomatonSystem(radius=6, density=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(21), observers=[observer])

# %%
# Changes and agreement
# ---------------------
# The majority rule freezes, so the fraction of cells that change at a step should fall to 0 within a few steps, and
# the fraction of edges whose two cells agree should rise from one half, the value of the random start.

space = system.prepare().system_.elements[0].space
alive = trajectory.get_values('cells.alive')
edges = np.asarray([(first, second) for first, second, _ in space.edges_])
agreement = (alive[:, edges[:, 0]] == alive[:, edges[:, 1]]).mean(axis=1)
changed = (np.diff(alive, axis=0) != 0).mean(axis=1)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(trajectory.times, agreement, 'o-', label='edges whose cells agree')
ax.plot(trajectory.times[1:], changed, 's-', label='cells that change')
ax.set_xlabel('step')
ax.set_ylabel('fraction')
ax.set_title('The majority rule freezes on the free group')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and every interior cell of the ball of 1457 sites takes the
# majority of itself and its four neighbours. The shared automata on groups hold too: the generator neighbourhood lists
# the identity and the inverses, Cayley spaces number, place, and join the sites of free, finite, presented, matrix,
# and automaton groups, local rules and translated memory sets read them, and the Cayley visual draws them.

gap = load_extra('sage.all__sagemath_gap', 'algebra', 'The checks')
HEISENBERG = (((1, 1, 0), (0, 1, 0), (0, 0, 1)), ((1, 0, 0), (0, 1, 1), (0, 0, 1)))
GRIGORCHUK = 'a = (1, 1)(1, 2), b = (a, c), c = (a, d), d = (1, b)'
MAJORITY = {3: 1, 4: 1, 5: 1}
FREE_MEMORY = MemoryNeighborhood(('1', 'a', 'a^-1', 'b', 'b^-1'))
COPY = {'value': {(1,): 1}, 'rule': 'table', 'neighborhood': MemoryNeighborhood(('a',))}
PARITY = {'value': {1: 1, 3: 1}, 'rule': 'totalistic', 'neighborhood': MemoryNeighborhood(('1', 'a', 'b'))}


def _run(system, until):
    """Return the system of the components of a ready-made system and its trajectory, seeded with 0 when unset."""
    prepared = system.prepare()
    if prepared.get_params(deep=False).get('random_state', 0) is None:
        prepared = prepared.set_params(random_state=0)
    return prepared.system_, prepared.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


def _majority_holds(space, memory, before, after):
    """Return whether every interior cell takes the majority value of its memory set."""
    table = space._get_index_table(memory)
    interior = (table < space.size_).all(axis=1)
    expected = before[table[interior]].sum(axis=1) > table.shape[1] / 2
    return bool(np.array_equal(after[interior], expected))


def _grigorchuk():
    """Return the Grigorchuk group as an automaton group of AutomGrp."""
    gap.libgap.LoadPackage('automgrp')
    return gap.libgap.AutomatonGroup(GRIGORCHUK)


def _cyclic_presentation(order):
    """Return the cyclic group of an order as the finitely presented group `<a | a^order>`."""
    free = gap.libgap.FreeGroup(['a'])
    (a,) = free.GeneratorsOfGroup()
    return free / [a**order]


class CellElement(Element):
    """Binary cells on the sites of a space."""

    def __init__(
        self,
        label: str,
        *,
        alive: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.alive = alive


class CayleyRuleInteraction(Interaction):
    """Local rule of the cells, a table or a totalistic rule over a memory set."""

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'cells',
        value=MAJORITY,
        rule='totalistic',
        neighborhood=FREE_MEMORY,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.value = value
        self.rule = rule
        self.neighborhood = neighborhood

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the local rule of every cell."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.target.alive,
                update=self.value,
                update_params={'neighborhood': self.neighborhood, 'rule': self.rule},
            ),
        ]


def _cells(space, cells, **rule):
    """Return a system of binary cells on a space with a local rule."""
    return System(
        elements=[CellElement('cells', alive=cells, space=space)],
        interactions=[CayleyRuleInteraction('rule', **rule)],
    )


def _run_cells(system, until):
    """Return the trajectory of a system of cells."""
    return system.set_params(random_state=0).prepare().simulate(horizon=np.arange(0.0, until + 1 / 2, 1))


class Logs:
    """Recording stand-in that keeps the entity paths, archetypes, and static flags it receives."""

    def __init__(self):
        self.logs = []

    def log(self, path, archetype, static=False):
        """Keep a logged entity."""
        self.logs.append((path, archetype, static))


def _parity_trajectory():
    """Return the trajectory of the parity rule on a ball of radius 3 of the free group of rank 2."""
    space = CayleySpace(gap.libgap.FreeGroup(['a', 'b']), ball=3).prepare()
    cells = np.zeros(space.size_)
    cells[0] = 1.0
    return _cells(space, cells, **PARITY).prepare().simulate(horizon=2)


check_system(FreeGroupAutomatonSystem(radius=6, density=0.5, random_state=0))
composite, trajectory = _run(FreeGroupAutomatonSystem(radius=6, random_state=0), 1)
space = composite.elements[0].space
alive = trajectory.get_values('cells.alive')
assert space.size_ == 1457
assert _majority_holds(space, MemoryNeighborhood(('1', 'a', 'a^-1', 'b', 'b^-1')), alive[0], alive[1])

# The generator neighbourhood holds the identity first and every generator with its inverse.
assert GeneratorNeighborhood(('a', 'b')).prepare().elements_ == ('1', 'a', 'a^-1', 'b', 'b^-1')
assert GeneratorNeighborhood(('a', 'b'), center=False, inverses=False).prepare().elements_ == ('a', 'b')

# A Cayley space checks its group and ball.
with expect_error(ValidationError, 'Sage or GAP group'):
    CayleySpace([[1, 0]]).prepare()
with expect_error(ValidationError, 'nonnegative integer'):
    CayleySpace(gap.libgap.FreeGroup(['a']), ball=-1).prepare()

# It numbers the sites by word length, a ball a prefix of a larger ball.
group = gap.libgap.FreeGroup(['a', 'b'])
small, large = CayleySpace(group, ball=2).prepare(), CayleySpace(group, ball=3).prepare()
assert small.words_ == large.words_[: small.size_]
assert list(large.lengths_) == sorted(large.lengths_)
assert small.words_[:3] == ['1', 'a', 'a^-1']
assert small.ball_sizes_ == [1, 5, 17]

# Its index table reads outside the ball as the number of sites.
space = CayleySpace(gap.libgap.FreeGroup(['a']), ball=1).prepare()
table = space._get_index_table(MemoryNeighborhood(('1', 'a')))
a = space.words_.index('a')
assert table[:, 0].tolist() == list(range(space.size_))
assert table[0, 1] == a
assert table[a, 1] == space.size_
assert space._get_neighbors(a, MemoryNeighborhood(('1', 'a'))).tolist() == [a]
assert sorted(space._get_neighbors(0).tolist()) == [1, 2]

# The index table needs a memory set of known generators.
space = CayleySpace(gap.PermutationGroup([[(1, 2)]])).prepare()
with expect_error(ValidationError, 'memory set'):
    space._get_index_table(Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}))
with expect_error(ValidationError, 'not a generator'):
    space._get_index_table(MemoryNeighborhood(('z',)))

# The sites lie on rings by word length, and the edges of a cyclic group of order 4 form a cycle.
space = CayleySpace(gap.libgap.FreeGroup(['a', 'b']), ball=3).prepare()
np.testing.assert_allclose(np.linalg.norm(space.positions_, axis=1), space.lengths_)
space = CayleySpace(gap.PermutationGroup([[(1, 2, 3, 4)]])).prepare()
assert sorted((first, second) for first, second, _ in space.edges_) == [(0, 1), (1, 3), (2, 0), (3, 2)]
assert len(space._get_neighbor_pairs()) == 4
assert (space.periodic_, space.default_visual_) == (True, CayleyVisual)

# A finitely presented group is solved, also after the folder GAP last knew is removed.
space = CayleySpace(_cyclic_presentation(3)).prepare()
assert space.size_ == 3
assert space.ball_sizes_ == [1, 3]
former = Path.cwd()
with tempfile.TemporaryDirectory() as folder:
    first, second = Path(folder) / 'first', Path(folder) / 'second'
    first.mkdir()
    second.mkdir()
    try:
        os.chdir(first)
        gap.libgap.ChangeDirectoryCurrent(str(first))
        os.chdir(second)
        first.rmdir()
        assert CayleySpace(_cyclic_presentation(4)).prepare().size_ == 4
    finally:
        os.chdir(former)
        gap.libgap.ChangeDirectoryCurrent(str(former))

# A ball of a finite group stops at the group, a ball above the site limit is refused, and a ball is a memory set.
space = CayleySpace(gap.PermutationGroup([[(1, 2)], [(1, 2, 3)]]), ball=3).prepare()
assert (space.size_, space.ball_sizes_) == (6, [1, 4, 6, 6])
with expect_error(SpaceTooLargeError, 'more than 100 sites'):
    CayleySpace(gap.libgap.FreeGroup(['a', 'b', 'c']), ball=6, max_sites=100).prepare()
space = CayleySpace(gap.libgap.FreeGroup(['a', 'b']), ball=2).prepare()
assert space._get_ball(1).prepare().elements_ == tuple(space.words_[:5])

# A local rule runs the majority on a free group ball.
space = CayleySpace(gap.libgap.FreeGroup(['a', 'b']), ball=6).prepare()
cells = (np.random.default_rng(0).random(space.size_) < 0.5).astype(float)
alive = _run_cells(_cells(space, cells), 1).get_values('cells.alive')
table = space._get_index_table(FREE_MEMORY)
interior = (table < space.size_).all(axis=1)
np.testing.assert_array_equal(alive[1][interior], cells[table[interior]].sum(axis=1) >= 3)

# On the Heisenberg group a cell copies the value at `g a`, not at `a g`.
space = CayleySpace(MatrixGroup([matrix(ZZ, generator) for generator in HEISENBERG]), ball=3).prepare()
sites = {word: site for site, word in enumerate(space.words_)}
cells = np.zeros(space.size_)
cells[sites['b']] = 1.0
alive = _run_cells(_cells(space, cells, **COPY), 1).get_values('cells.alive')[1]
assert alive[sites['b*a^-1']] == 1
assert alive[sites['a^-1*b']] == 0

# A rule runs on a ball of the Grigorchuk group and on its level-2 quotient, where the copy rule permutes the cells.
space = CayleySpace(_grigorchuk(), ball=4).prepare()
cells = (np.random.default_rng(1).random(space.size_) < 0.5).astype(float)
assert space.level_ > 0
assert _run_cells(_cells(space, cells, **COPY), 50).get_values('cells.alive').shape == (51, 40)
space = CayleySpace(_grigorchuk().PermGroupOnLevel(2)).prepare()
cells = np.arange(space.size_) % 2.0
alive = _run_cells(_cells(space, cells, **COPY), 3).get_values('cells.alive')
assert space.size_ == 8
assert (alive.sum(axis=1) == cells.sum()).all()

# Memory sets keep their words in order.
assert MemoryNeighborhood(['a*b', '1', 'a^-1']).prepare().elements_ == ('a*b', '1', 'a^-1')
assert StateTranslationNeighborhood().prepare().elements_ == ('1',)
assert StateTranslationNeighborhood(['1', 'a']).prepare().elements_ == ('1', 'a')

# The translation table of a finite group is its Cayley table, and words multiply the product on the right.
symmetric = gap.PermutationGroup([[(1, 2)], [(1, 2, 3)]])
space = CayleySpace(symmetric).prepare()
table = space._get_translation_table(StateTranslationNeighborhood())[:, :, 0]
sites = np.arange(space.size_)
np.testing.assert_array_equal(table[:, 0], sites)
np.testing.assert_array_equal(table[0], sites)
np.testing.assert_array_equal(np.sort(table, axis=1), np.broadcast_to(sites, table.shape))
for first in sites:
    for second in sites:
        np.testing.assert_array_equal(table[table[first, second]], table[first][table[second]])
np.testing.assert_array_equal(table[:, space.words_.index('a')], space.generator_table_[:, 0])
table = space._get_translation_table(StateTranslationNeighborhood(('1', 'a')))
letter = space.generator_table_[:, 0]
np.testing.assert_array_equal(table[:, :, 1], letter[table[:, :, 0]])

# The translation table of a ball leaves the products outside it.
space = CayleySpace(gap.libgap.FreeGroup(['a', 'b']), ball=2).prepare()
table = space._get_translation_table(StateTranslationNeighborhood())[:, :, 0]
lengths = space.lengths_
inside = lengths[:, None] + lengths[None, :] <= 2
assert np.all(table[inside] < space.size_)
assert np.all((table == space.size_) | (lengths[np.minimum(table, space.size_ - 1)] <= 2))
assert (table == space.size_).any()

# The translation table takes a translated memory on a group space within the size limit.
space = CayleySpace(symmetric).prepare()
with expect_error(ValidationError, 'translates a memory set'):
    space._get_translation_table(MemoryNeighborhood(('1',)))
with expect_error(SpaceError, 'no group space'):
    LatticeSpace(5).prepare()._get_translation_table(StateTranslationNeighborhood())
limit = cayley.MAX_PRODUCTS
cayley.MAX_PRODUCTS = 20
try:
    with expect_error(SpaceTooLargeError, 'finite quotient'):
        space._get_translation_table(StateTranslationNeighborhood())
finally:
    cayley.MAX_PRODUCTS = limit

# The Cayley visual logs the nodes on rings by word length, colored by state, and the edges once as static.
trajectory = _parity_trajectory()
problem = trajectory.problem
logs = Logs()
visual = CayleyVisual(path=problem.elements[0].path, recording=logs).prepare(problem)
for _ in range(2):
    visual.apply(Frame(0, 0.0, trajectory.states[-1], trajectory.parameters[-1], problem))
nodes = [archetype for path, archetype, static in logs.logs if not static]
edges = [archetype for path, archetype, static in logs.logs if static]
assert len(nodes) == 2
assert len(edges) == 1
positions = np.asarray(nodes[0].positions.as_arrow_array().to_pylist())
space = problem.elements[0].element.space
np.testing.assert_allclose(np.linalg.norm(positions, axis=1) / 40.0, space.lengths_)
assert len(edges[0].edges.as_arrow_array().to_pylist()) == len(space.edges_)

# Cells on a group space default to the Cayley visual, whose view is a graph view of their state.
views = CayleyVisual(path=problem.elements[0].path).prepare(problem).views_
assert [(type(view).__name__, str(view.origin)) for view in views] == [('GraphView', 'cells/alive')]
assert problem.elements[0].visual[0] is CayleyVisual
assert RerunObserver(blueprint='default').prepare(problem).blueprint_ is not None
