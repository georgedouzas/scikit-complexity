"""
# Life in a tree

The cells sit on a ball of radius 4 of the free group F4, a tree in which every cell has eight neighbours along `a`,
`b`, `c`, `d`, and their inverses. A cell is alive after a step when the sum over itself and its neighbours is 3, or
4 with the cell alive, Conway's rule on the Cayley graph of F4. On the tree the automaton is surjective but not
pre-injective.
"""

# %%
# The ball holds 3201 elements on rings by word length, colored by their state.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system
from shared.computer_science.automata import (
    BinaryCellElement,
    CayleySpace,
    GeneratorNeighborhood,
    LifeRuleInteraction,
    free_group,
)
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

TREE_RANK = 4


class LifeInATreeSystem(BaseSystem):
    """The Game of Life on the free group F4, surjective but not pre-injective.

    The free group F4 is a tree of degree 8. The memory set is the identity and the generators `a`, `b`, `c`, `d` with
    their inverses, and a cell is alive after a step when the sum over the memory set is 3, or 4 with the cell alive,
    Conway's rule on the Cayley graph of F4 (Ceccherini-Silberstein and Coornaert 2023, Exercise 5.14). On the tree the
    automaton is surjective but not pre-injective, unlike Life on the plane, which is neither. Cells on the boundary of
    the ball read 0 outside it. The system has the cells `cells.alive`.

    Args:
        radius:
            The radius of the ball of F4.

        density:
            The probability that a cell starts alive, when no initial cells are given.

        initial:
            The initial cells, one per site, or `None` for random ones.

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

    _topics = ('group', 'cellular automaton', 'life', 'free group', 'Garden of Eden')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        radius: int = 4,
        density: float = 0.3,
        initial: npt.ArrayLike | None = None,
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
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the cells on a ball of the free group of rank 4 and the rules of life."""
        space = CayleySpace(free_group(TREE_RANK), ball=self.radius)
        size = space.prepare().size_
        if self.initial is None:
            cells = np.asarray(check_random_state(self.random_state).random(size) < self.density, dtype=float)
        else:
            cells = np.asarray(self.initial, dtype=float)
        life = LifeRuleInteraction(
            'life',
            target='cells',
            born=(3,),
            survive=(2, 3),
            neighborhood=GeneratorNeighborhood(space.generators_, center=False),
        )
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=space)],
            interactions=[life],
        )


SYSTEM = 'life_in_a_tree'

system = LifeInATreeSystem(radius=4, density=0.3, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(21), observers=[observer])

# %%
# Density by word length and a collision
# --------------------------------------
# Most cells of the ball lie on its boundary, where only one neighbour is inside, so they die at once, and the dying
# front moves inward one ring per step until the truncated ball is empty. A single live cell dies and leaves its
# neighbours dead, so it has the same image as the empty configuration, two configurations that differ at one cell, the
# failure of pre-injectivity on the whole tree.

space = system.prepare().system_.elements[0].space.prepare()
alive = trajectory.get_values('cells.alive')
lone = np.zeros(space.size_)
lone[0] = 1.0
images = [
    LifeInATreeSystem(radius=4, initial=cells, random_state=0).prepare().simulate(horizon=1).get_values('cells.alive')
    for cells in (lone, np.zeros(space.size_))
]
fig, ax = plt.subplots(figsize=(7, 4))
for length in range(5):
    ax.plot(
        trajectory.times,
        alive[:, space.lengths_ == length].mean(axis=1),
        'o-',
        label=f'length {length}',
    )
ax.set_xlabel('step')
ax.set_ylabel('density of live cells')
ax.set_title(f'A lone live cell and the empty tree share their image: {np.array_equal(images[0][-1], images[1][-1])}')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a cell lives when the sum over itself and its eight
# neighbours is 3, or 4 with the cell alive, on the ball of radius 3 of the free group of rank 4.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(LifeInATreeSystem(radius=4, density=0.3, random_state=0))
system = LifeInATreeSystem(radius=3, density=0.4, random_state=0).prepare().system_
space = system.elements[0].space.prepare()
trajectory = _run(system, 1)
cells = np.append(trajectory.get_values('cells.alive')[0], 0)
table = np.where(space.generator_table_ >= 0, space.generator_table_, space.size_)
total = cells[:-1] + cells[table].sum(axis=1)
expected = (total == 3) | ((total == 4) & (cells[:-1] == 1))
np.testing.assert_array_equal(trajectory.get_values('cells.alive')[-1], expected)
assert space.size_ == 1 + 8 + 8 * 7 + 8 * 49
