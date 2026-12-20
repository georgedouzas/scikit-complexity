"""
# Majority automaton on the Baumslag-Solitar group

The cells sit on a ball of radius 6 of the Baumslag-Solitar group `BS(1, 2) = <a, t | t a t^-1 = a^2>`, built from a
confluent rewriting system that Knuth-Bendix completion in GAP finds. Each cell takes the majority value of itself and
its neighbours along `a`, `a^-1`, `t`, and `t^-1` inside the ball, so the random start freezes into clusters within a
few steps.
"""

# %%
# The ball's elements sit on rings by word length, colored by their state.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.computer_science.automata import (
    BinaryCellElement,
    CayleySpace,
    GeneratorNeighborhood,
    MajorityRuleInteraction,
)
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state


def baumslag_solitar(m: int = 1, n: int = 2) -> object:
    """Return the Baumslag-Solitar group `BS(m, n) = <a, t | t a^m t^-1 = a^n>`.

    Its balls are built from a confluent rewriting system, which Knuth-Bendix completion finds for `BS(1, n)`.

    Args:
        m:
            The exponent of `a` conjugated by `t`.

        n:
            The exponent it is conjugated to.

    Returns:
        group:
            The finitely presented GAP group.

    Raises:
        MissingExtraError:
            The extra `algebra` is not installed.
    """
    free = load_extra('sage.all__sagemath_gap', 'algebra', 'baumslag_solitar').libgap.FreeGroup(['a', 't'])
    a, t = free.GeneratorsOfGroup()
    return free / [t * a**m * t**-1 * a**-n]


class BaumslagSolitarAutomatonSystem(BaseSystem):
    """The majority automaton on a ball of the Baumslag-Solitar group `BS(m, n)`.

    The group has exponential growth. Every cell reads itself and the cells at `a`, `a^-1`, `t`, and `t^-1`, and takes
    the majority value. The ball is built from a confluent rewriting system of the presentation, which GAP finds for
    `BS(1, n)`. The system has the cells `cells.alive`.

    Args:
        m:
            The exponent of `a` conjugated by `t`.

        n:
            The exponent it is conjugated to.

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
        - Baumslag and Solitar 1962
    """

    _topics = ('group', 'cellular automaton', 'majority', 'solvable')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        m: int = 1,
        n: int = 2,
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
        self.m = m
        self.n = n
        self.radius = radius
        self.density = density

    def _get_cells(self, space: BaseSpace) -> Array:
        """Return cells that are 1 with the probability `density`, one per site of a prepared space."""
        size = space.prepare().size_
        return np.asarray(check_random_state(self.random_state).random(size) < self.density, dtype=float)

    def _build_system(self) -> System:
        """Return the system of random cells on a ball of the group and their majority rule."""
        space = CayleySpace(baumslag_solitar(self.m, self.n), ball=self.radius)
        neighborhood = GeneratorNeighborhood(space.prepare().generators_)
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=self._get_cells(space), space=space)],
            interactions=[MajorityRuleInteraction('majority', target='cells', neighborhood=neighborhood)],
        )


SYSTEM = 'baumslag_solitar_automaton'

system = BaumslagSolitarAutomatonSystem(radius=6, density=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(21), observers=[observer])

# %%
# Exponential growth and freezing
# -------------------------------
# `BS(1, 2)` is solvable but not virtually nilpotent, so its balls grow exponentially, slower than those of the free
# group of rank 2. The ratio of consecutive ball sizes should approach a constant below 3, and the density of ones
# should settle after a few steps.

space = system.prepare().system_.elements[0].space
sizes = np.asarray(space.ball_sizes_, dtype=float)
alive = trajectory.get_values('cells.alive')
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.plot(np.arange(1, sizes.size), sizes[1:] / sizes[:-1], 'o-')
left.set_xlabel('radius $n$')
left.set_ylabel('$|B(n)| / |B(n - 1)|$')
left.set_title('Exponential growth of BS(1, 2)')
right.plot(trajectory.times, alive.mean(axis=1), 'o-')
right.set_xlabel('step')
right.set_ylabel('density of ones')
right.set_title('The majority rule settles')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and on the Baumslag-Solitar ball of radius 2 every interior
# cell takes the majority of itself and its neighbours.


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


check_system(BaumslagSolitarAutomatonSystem(radius=6, density=0.5, random_state=0))
composite, trajectory = _run(BaumslagSolitarAutomatonSystem(radius=2), 1)
space = composite.elements[0].space
alive = trajectory.get_values('cells.alive')
assert space.size_ == 17
assert _majority_holds(space, GeneratorNeighborhood(space.generators_), alive[0], alive[1])
