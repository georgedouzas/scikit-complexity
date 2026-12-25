"""
# Cyclic cellular automaton

Every cell advances to the next of 14 levels when a neighbour already holds it. From random levels, small patches
first lock into local cycles, then spiral waves form around their defects and grow until they tile the whole grid.
"""

# %%
# The example builds `CyclicCellularAutomatonSystem` on a 128 by 128 grid with 14 levels and threshold 1, from random
# levels, and runs for 300 steps. The default blueprint shows the levels on the grid.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system, expect_error
from skcomplex.analysis import correlation
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

MIN_LEVELS = 2


VON_NEUMANN = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class CyclicCellElement(Element):
    """Cell of Griffeath's cyclic cellular automaton, with its level in a cycle of levels.

    The advance of `CyclicCellularAutomatonSystem` moves a cell to the following level when enough of its neighbours
    hold it, so every level eats its predecessor and random initial levels organize into spiral waves.

    Args:
        label:
            The label of the cell or the lattice group.

        level:
            The initial level, from 0 to the number of levels less one.

        space:
            The lattice of the cells, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[object, NN] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.level = level


class CyclicAdvanceInteraction(Interaction):
    """Advance of the cells of Griffeath's cyclic automaton around their cycle of levels.

    A cell moves from level `k` to level `k + 1` modulo `n_levels` when at least `threshold` of its von Neumann
    neighbours hold that level.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `level` the rule updates.

        n_levels:
            The number of levels.

        threshold:
            The number of neighbours at the following level that advance a cell.

    Raises:
        ValidationError:
            The number of levels or the threshold is not positive.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'cells',
        n_levels: float = 14.0,
        threshold: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.n_levels = n_levels
        self.threshold = threshold

    def _check(self) -> None:
        """Raise an error for a number of levels or a threshold that is not positive.

        Raises:
            ValidationError:
                The number of levels or the threshold is not positive, named in the message.
        """
        super()._check()
        for name, value in (('n_levels', self.n_levels), ('threshold', self.threshold)):
            if value <= 0:
                error_msg = f'The {name} of {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _advance_cyclically(
        level: Array,
        *around: Array,
        n_levels: float | Array,
        threshold: float | Array,
        **kwargs: object,
    ) -> Array:
        """Return the next levels, one step around the cycle.

        A cell steps where enough neighbours hold the following level.
        """
        following = np.mod(level + 1, n_levels)
        successors = sum((item == following).astype(float) for item in around)
        return np.where(successors >= threshold, following, level)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the advance of the levels as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        level = context.target.level
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=level,
                update=self._advance_cyclically,
                update_params={'neighborhood': VON_NEUMANN},
                label=self.label,
            ),
        ]


class CyclicCellularAutomatonSystem(BaseSystem):
    """Griffeath's cyclic cellular automaton.

    Its random levels organize into spiral waves.

    Every cell of a lattice holds one of `n_levels` levels, which follow each other in a cycle, and moves to the
    following level when at least `threshold` of its von Neumann neighbours hold it. The levels are `cells.level`.

    Args:
        shape:
            The number of rows and columns.

        n_levels:
            The number of levels.

        threshold:
            The number of von Neumann neighbours at the following level that advance a cell.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Griffeath 1988
        - Fisch, Gravner, and Griffeath 1991
        - Dilão 2023
    """

    _topics = ('lattice', 'excitable media', 'spirals', 'cellular automaton')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        n_levels: int = 14,
        threshold: int = 1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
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
        self.shape = shape
        self.n_levels = n_levels
        self.threshold = threshold

    def _check(self) -> None:
        """Raise an error for a shape, a number of levels, or a threshold the system cannot take.

        Raises:
            ValidationError:
                The shape is no positive sizes, there are fewer than two levels, or the threshold is not positive,
                named in the message.
        """
        super()._check()
        if not all(isinstance(size, int | np.integer) and size > 0 for size in self.shape):
            error_msg = f'The shape of the system {self.label!r} must be positive sizes, not {self.shape!r}.'
            raise ValidationError(error_msg)
        if not isinstance(self.n_levels, int | np.integer) or self.n_levels < MIN_LEVELS:
            error_msg = (
                f'The n_levels of the system {self.label!r} must be an integer of at least 2, not {self.n_levels!r}.'
            )
            raise ValidationError(error_msg)
        if self.threshold <= 0:
            error_msg = f'The threshold of the system {self.label!r} must be positive, not {self.threshold!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the lattice of cells with random levels and the rule that advances them."""
        shape = tuple(self.shape)
        levels = check_random_state(self.random_state).integers(0, self.n_levels, size=shape).astype(float)
        return System(
            self.label,
            elements=[
                CyclicCellElement('cells', level=levels, space=LatticeSpace(shape)),
            ],
            interactions=[
                CyclicAdvanceInteraction('advance', target='cells', n_levels=self.n_levels, threshold=self.threshold),
            ],
        )


SYSTEM = 'cyclic_cellular_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    CyclicCellularAutomatonSystem(shape=(128, 128), random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=300)
)

# %%
# Self-organization into spirals
# ------------------------------
# A cell advances when it changes level. In the random initial state few cells have a neighbour at the next level, and
# where cycles lock in every cell advances once per step until it is part of a wave, so the share of advancing cells
# should rise to a plateau as the spirals take over. The waves also correlate the levels over growing distances, so
# the spatial correlation function should decay more slowly at later steps.

levels = trajectory.get_lattice('cells.level')
advancing = np.mean(levels[1:] != levels[:-1], axis=(1, 2))
fig, (activity, reach) = plt.subplots(1, 2, figsize=(10, 4))
activity.plot(trajectory.times[1:], advancing)
activity.set_xlabel('step')
activity.set_ylabel('share of cells that advance')
activity.set_title('Activity rises as the spirals take over')
for step in (0, 20, 60, 300):
    phase = correlation(np.cos(2 * np.pi * levels[step] / 14), kind='function', kind_params={'max_distance': 40})
    reach.plot(phase.distances, phase.correlation, label=f'step {step}')
reach.axhline(0.0, color='gray', linewidth=0.8)
reach.set_xlabel('distance (cells)')
reach.set_ylabel('correlation of the phase')
reach.set_title('Correlations reach farther over time')
reach.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, every cell stays or moves to the following level, and a
# bad shape, number of levels, or threshold fails at prepare.


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt, *, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(CyclicCellularAutomatonSystem(shape=(128, 128), random_state=0))

small = _run(CyclicCellularAutomatonSystem(shape=(20, 20), n_levels=8, random_state=0), until=30, dt=1)
steps = np.mod(small.get_lattice('cells.level')[1:] - small.get_lattice('cells.level')[:-1], 8)
assert set(np.unique(steps)) <= {0.0, 1.0}
assert steps[-1].sum() > 0

for name, value in [('shape', (0, 4)), ('n_levels', 1), ('threshold', 0)]:
    system = CyclicCellularAutomatonSystem(label='spirals', random_state=0).set_params(**{name: value})
    with expect_error(ValidationError, f"{name}.*'spirals'"):
        system.prepare()
