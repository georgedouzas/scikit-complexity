"""
# Majority automaton on the Grigorchuk group

The cells sit on a ball of radius 8 of the Cayley graph of the Grigorchuk group, on rings by word length. Each cell
takes the majority value of itself and its neighbours along the generators `a`, `b`, `c`, and `d`, counting only the
neighbours inside the ball, so the random start freezes into clusters of agreeing cells.
"""

# %%
# The ball holds 271 elements of the group, each a node colored by its state, and the edges join every element `g` to
# `g s` for the four generators `s`.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.computer_science.automata import (
    BinaryCellElement,
    CayleySpace,
    CayleyVisual,
    MajorityRuleInteraction,
    MemoryNeighborhood,
)
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.problems import Frame
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

GRIGORCHUK_RECURSION = 'a = (1, 1)(1, 2), b = (a, c), c = (a, d), d = (1, b)'


def grigorchuk_group() -> object:
    """Return the Grigorchuk group as an automaton group.

    It has intermediate growth, and it is the automaton group of its action on the binary tree. The generators act by
    the wreath recursion `a = (1, 1)(0 1)`, `b = (a, c)`, `c = (a, d)`, `d = (1, b)`. The group is amenable, not
    finitely presented, and its balls grow faster than any polynomial and slower than any exponential.

    Returns:
        group:
            The GAP automaton group of the AutomGrp package.

    Raises:
        MissingExtraError:
            The extra `algebra` is not installed.
    """
    libgap = load_extra('sage.all__sagemath_gap', 'algebra', 'grigorchuk_group').libgap
    libgap.LoadPackage('automgrp')
    return libgap.AutomatonGroup(GRIGORCHUK_RECURSION)


GRIGORCHUK_MEMORY = MemoryNeighborhood(('1', 'a', 'b', 'c', 'd'))


class GrigorchukAutomatonSystem(BaseSystem):
    """The majority automaton on a ball of the Grigorchuk group.

    The group has intermediate growth. Every cell reads itself and the cells at the generators `a`, `b`, `c`, and `d`,
    all of order 2, and takes the majority value. The ball of radius 8 holds 271 sites, and cells on its boundary count
    only their neighbours inside it. The system has the cells `cells.alive`.

    Args:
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
        - Grigorchuk 1984
    """

    _topics = ('group', 'cellular automaton', 'majority', 'intermediate growth')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        radius: int = 8,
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
        self.radius = radius
        self.density = density

    def _get_cells(self, space: BaseSpace) -> Array:
        """Return cells that are 1 with the probability `density`, one per site of a prepared space."""
        size = space.prepare().size_
        return np.asarray(check_random_state(self.random_state).random(size) < self.density, dtype=float)

    def _build_system(self) -> System:
        """Return the system of random cells on a ball of the group and their majority rule."""
        space = CayleySpace(grigorchuk_group(), ball=self.radius)
        neighborhood = GRIGORCHUK_MEMORY
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=self._get_cells(space), space=space)],
            interactions=[MajorityRuleInteraction('majority', target='cells', neighborhood=neighborhood)],
        )


SYSTEM = 'grigorchuk_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    GrigorchukAutomatonSystem(radius=8, density=0.5, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(21), observers=[observer])
)

# %%
# Growth of the balls
# -------------------
# The Grigorchuk group grows faster than any polynomial and slower than any exponential. On logarithmic axes the
# local log-log slope of the ball sizes rises with the radius, which no polynomial does, while `log |B(n)| / n` falls,
# which no exponential does. The ball sizes are 1, 5, 11, 23, 40, 68, 108, 176, 271, 427, and 643 for radii 0 to 10,
# far below the free group of rank 2 and the exponential `5^n`.

sizes = np.asarray(CayleySpace(grigorchuk_group(), ball=10).prepare().ball_sizes_, dtype=float)
radii = np.arange(sizes.size)
slopes = np.diff(np.log(sizes[1:])) / np.diff(np.log(radii[1:]))
rates = np.log(sizes[1:]) / radii[1:]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.loglog(radii[1:], sizes[1:], 'o-', label='Grigorchuk group')
left.loglog(radii[1:], 1 + 2 * (3.0 ** radii[1:] - 1), '--', label='free group of rank 2')
left.loglog(radii[1:], 5.0 ** radii[1:], ':', label='$5^n$')
left.set_xlabel('radius $n$')
left.set_ylabel('ball size $|B(n)|$')
left.set_title('Ball sizes of the Grigorchuk group')
left.legend()
right.plot(radii[2:], slopes, 'o-', label='local log-log slope')
right.plot(radii[1:], rates, 's-', label='$\\log |B(n)| / n$')
right.set_xlabel('radius $n$')
right.set_title('Faster than polynomial, slower than exponential')
right.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must and runs the majority of `{1, a, b, c, d}` on a ball of 271
# sites with the known ball sizes, which the Cayley visual draws on rings by word length. The Grigorchuk group acts on
# the binary tree, its ball of radius 4 holds distinct elements as their actions on level 12 show, and its quotients of
# levels 1 to 4 hold 2, 8, 128, and 4096 sites.

GRIGORCHUK_BALLS = [1, 5, 11, 23, 40, 68, 108, 176, 271]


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


class Recording:
    """Recording stand-in that keeps what it receives."""

    def __init__(self):
        self.logged = []

    def log(self, path, archetype, static=False):
        """Keep a logged entity."""
        self.logged.append((static, archetype))


check_system(GrigorchukAutomatonSystem(radius=8, density=0.5, random_state=0))
composite, trajectory = _run(GrigorchukAutomatonSystem(random_state=0), 3)
space = composite.elements[0].space
alive = trajectory.get_values('cells.alive')
assert space.size_ == 271
assert space.ball_sizes_ == GRIGORCHUK_BALLS
assert _majority_holds(space, MemoryNeighborhood(('1', 'a', 'b', 'c', 'd')), alive[0], alive[1])

problem = trajectory.problem
recording = Recording()
visual = CayleyVisual(low=0, high=1, path=problem.elements[0].path, recording=recording).prepare(problem)
for index in (0, len(trajectory.times) - 1):
    frame = Frame(index, trajectory.times[index], trajectory.states[index], trajectory.parameters[-1], problem)
    visual.apply(frame)
nodes = [archetype for static, archetype in recording.logged if not static]
positions = np.asarray(nodes[0].positions.as_arrow_array().to_pylist())
assert positions.shape == (271, 2)
np.testing.assert_allclose(np.linalg.norm(positions, axis=1) / 40.0, space.lengths_)
first, last = (np.asarray(node.colors.as_arrow_array().to_pylist()) for node in nodes)
assert not np.array_equal(first, last)
assert sum(static for static, _ in recording.logged) == 1

libgap = load_extra('sage.all__sagemath_gap', 'algebra', 'The checks').libgap
group = grigorchuk_group()
assert libgap.IsTreeAutomorphismGroup(group)
assert int(libgap.DegreeOfTree(group)) == 2
assert CayleySpace(group, ball=1).prepare().generators_ == ('a', 'b', 'c', 'd')
ball = CayleySpace(group, ball=4).prepare()
assert ball.ball_sizes_ == GRIGORCHUK_BALLS[:5]
generators = libgap.GeneratorsOfGroup(group)
keys = set()
for word in ball.words_:
    element = libgap.One(group)
    for letter in ball._parse_word(word):
        element *= generators[abs(letter) - 1] ** (1 if letter > 0 else -1)
    keys.add(str(libgap.PermOnLevel(element, 12)))
assert len(keys) == ball.size_
sizes = []
for level in (1, 2, 3, 4):
    quotient = CayleySpace(grigorchuk_group().PermGroupOnLevel(level)).prepare()
    sizes.append(quotient.size_)
    assert (quotient._get_index_table(MemoryNeighborhood(('1', *quotient.generators_))) < quotient.size_).all()
assert sizes == [2, 8, 128, 4096]
