"""
# Langton's ant

The ant turns right on white cells and left on black ones, and flips the colour of every cell it leaves. For about
10,000 steps it builds an irregular blob, then it suddenly settles into a cycle of 104 steps that moves it two cells
along a diagonal: the highway, which it builds forever.
"""

# %%
# The torus has 120 by 120 cells, large enough for the highway to grow away from the blob for the 12,000 steps of the
# run, and the observer saves a frame every 100 steps. The run records the cell and the heading of the ant and the
# colours of the torus at every frame.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, Observable, Role

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))


class AntView(AgentViewProtocol, Protocol):
    """View of Langton's ant, with its states as attributes."""

    row: int
    column: int
    heading: int
    colors: npt.NDArray[np.uint8] | frozenset[tuple[int, int]]


class AntElement(Element):
    """Langton's ant: its cell, its heading, and the colours of the cells it walks on.

    A `LangtonsAntInteraction` turns the ant right on a white cell and left on a black one, flips the colour of that
    cell, and moves the ant one cell forward. The element is one agent, so a run records its states at every frame.

    Args:
        label:
            The label of the ant.

        row:
            The row of the cell of the ant.

        column:
            The column of the cell of the ant.

        heading:
            The heading of the ant, 0 to 3 for north, east, south, and west.

        colors:
            An object array that holds the colours of the cells, either one integer array with 0 for white and 1 for
            black on a torus or one frozenset of the row and column of every black cell on the plane, or `None` for
            none.
    """

    def __init__(
        self,
        label: str,
        *,
        row: Annotated[int, ZZ] = 0,
        column: Annotated[int, ZZ] = 0,
        heading: Annotated[int, {0, 1, 2, 3}] = 0,
        colors: AnyArray | None = None,
    ) -> None:
        super().__init__(label, n_members=1)
        self.row = row
        self.column = column
        self.heading = heading
        self.colors = colors


class LangtonsAntInteraction(Interaction):
    """Move of Langton's ant over the coloured cells of a torus or of the plane.

    The ant turns right on a white cell and left on a black one, flips the colour of that cell, and moves one cell
    forward. On a torus, whose colours are an array, it crosses the edges. On the plane, whose colours are the set of
    black cells, it never wraps. A step reads and changes the cell of the ant alone.

    Args:
        label:
            The label of the interaction.

        target:
            The ant whose states `row`, `column`, `heading`, and `colors` the move changes.
    """

    def __init__(self, label: str, *, target: Role = 'ant') -> None:
        super().__init__(label)
        self.target = target

    def _move(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Turn the ant on its cell, flip the colour of the cell, and step forward.

        The colours are copied before the flip, so the colours a run recorded at earlier frames stay as they were.
        """
        del system
        ant = cast('AntView', agent)
        if isinstance(ant.colors, frozenset):
            self._move_on_plane(ant, ant.colors)
        else:
            self._move_on_torus(ant, ant.colors.copy())

    @staticmethod
    def _move_on_plane(ant: AntView, black: frozenset[tuple[int, int]]) -> None:
        """Turn the ant on its cell of the plane, flip the cell, and step forward."""
        cell = (ant.row, ant.column)
        heading = (ant.heading + (3 if cell in black else 1)) % 4
        ant.row += MOVES[heading][0]
        ant.column += MOVES[heading][1]
        ant.heading = heading
        ant.colors = black ^ {cell}

    @staticmethod
    def _move_on_torus(ant: AntView, colors: npt.NDArray[np.uint8]) -> None:
        """Turn the ant on its cell of the torus, flip the cell, and step across edges."""
        cell = (ant.row, ant.column)
        heading = (ant.heading + (3 if colors[cell] else 1)) % 4
        colors[cell] = 1 - colors[cell]
        rows, columns = colors.shape
        ant.row = (ant.row + MOVES[heading][0]) % rows
        ant.column = (ant.column + MOVES[heading][1]) % columns
        ant.heading = heading
        ant.colors = colors

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the move of the ant as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._move, label=self.label)]


class LangtonsAntSystem(BaseSystem):
    """Langton's ant, which builds a periodic highway after a chaotic transient.

    From a blank start it wanders chaotically for about 10,000 steps before it builds the highway, a cycle of 104 steps
    that moves it two cells along a diagonal. The system has the ant `ant`, with its cell `ant.row` and `ant.column`,
    its heading `ant.heading`, and the colours `ant.colors`, which a run records at every frame. On a torus the frames
    hold arrays of the colours. On the unbounded plane, which `shape=None` gives, the ant never wraps and the frames
    hold frozensets of the row and column of every black cell, so memory grows with the black cells and not with a
    lattice. A step changes the cell of the ant alone, so long runs stay fast.

    Args:
        shape:
            The number of rows and columns of the torus, or `None` for the unbounded plane.

        colors:
            The initial colours of the cells, or `None` for a blank start. On a torus they are an array of the shape
            with 0 for white and 1 for black. On the plane they are a sequence of the row and column of every black
            cell.

        start:
            The row and column of the initial cell of the ant, or `None` for the middle of the torus or the cell
            `(0, 0)` of the plane.

        heading:
            The initial heading of the ant, 0 to 3 for north, east, south, and west.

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

    Raises:
        ValidationError:
            The colours are not 0 or 1 with the shape of the torus, the black cells of the plane are not pairs of
            integers, or the start lies outside the torus.

    References:
        - Langton 1986
    """

    _topics = ('lattice', 'ant', 'emergence')

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = (80, 80),
        colors: npt.ArrayLike | None = None,
        start: Sequence[int] | None = None,
        heading: int = 0,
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
        self.colors = colors
        self.start = start
        self.heading = heading

    def _get_colors(self) -> AnyArray:
        """Return an object array that holds the initial colours of the torus or plane.

        Returns:
            colors:
                One array of colours on a torus, or one set of black cells on the plane.

        Raises:
            ValidationError:
                The colours are not 0 or 1 with the shape of the torus, or the black cells are not pairs of integers.
        """
        holder = np.empty(1, dtype=object)
        if self.shape is None:
            holder[0] = self._get_black_cells()
            return holder
        shape = tuple(self.shape)
        colors = np.zeros(shape) if self.colors is None else np.asarray(self.colors)
        if colors.shape != shape or not np.isin(colors, (0, 1)).all():
            error_msg = (
                f'The colors must be 0 or 1 with the shape {shape} of the torus, but they have the shape '
                f'{colors.shape} and the values {np.unique(colors).tolist()}.'
            )
            raise ValidationError(error_msg)
        holder[0] = colors.astype(np.uint8)
        return holder

    def _get_black_cells(self) -> frozenset[tuple[int, int]]:
        """Return the row and column of every initial black cell of the plane.

        Returns:
            cells:
                The black cells, as pairs of a row and a column.

        Raises:
            ValidationError:
                The black cells are not pairs of integers.
        """
        cells = np.empty((0, 2), dtype=int) if self.colors is None else np.asarray(self.colors)
        if cells.size == 0:
            return frozenset()
        if cells.shape != (len(cells), 2) or not np.issubdtype(cells.dtype, np.integer):
            error_msg = (
                'On the plane the colors must be the row and column of every black cell, pairs of integers, but they '
                f'have the shape {cells.shape} and the type {cells.dtype}.'
            )
            raise ValidationError(error_msg)
        return frozenset((row, column) for row, column in cells.tolist())

    def _get_start_cell(self) -> tuple[int, int]:
        """Return the row and column of the initial cell of the ant.

        Returns:
            start:
                The row and the column of the ant at the start.

        Raises:
            ValidationError:
                The start lies outside the torus.
        """
        if self.shape is None:
            row, column = (0, 0) if self.start is None else self.start
            return int(row), int(column)
        rows, columns = self.shape
        row, column = (rows // 2, columns // 2) if self.start is None else self.start
        if not (0 <= row < rows and 0 <= column < columns):
            error_msg = f'The start {(row, column)} lies outside the torus of the shape {(rows, columns)}.'
            raise ValidationError(error_msg)
        return int(row), int(column)

    def _build_system(self) -> System:
        """Return the system of the ant on the coloured cells of a torus or of the plane."""
        row, column = self._get_start_cell()
        ant = AntElement('ant', row=row, column=column, heading=int(self.heading), colors=self._get_colors())
        return System(
            self.label,
            elements=[ant],
            interactions=[LangtonsAntInteraction('move', target='ant')],
        )


SYSTEM = 'langtons_ant'
CENTER = 60

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = LangtonsAntSystem(shape=(120, 120)).prepare().simulate(observers=[observer], horizon=np.arange(121) * 100)

# %%
# From the blob to the highway
# ----------------------------
# During the chaotic phase the ant should stay within a few tens of cells of its start, like a confined random walk.
# Once on the highway its distance should grow linearly, by `2√2` cells every 104 steps, and the number of black cells
# by 12 every 104 steps.

rows, columns = trajectory.get_values('ant.row').ravel(), trajectory.get_values('ant.column').ravel()
distance = np.hypot(rows - CENTER, columns - CENTER)
steps = trajectory.times
fig, (away, black) = plt.subplots(1, 2, figsize=(11, 4))
away.plot(steps, distance, label='simulated')
highway = steps >= 10400
slope = 2 * np.sqrt(2) / 104
away.plot(
    steps[highway],
    distance[highway][0] + slope * (steps[highway] - steps[highway][0]),
    'k--',
    label='2√2 per 104',
)
away.set_xlabel('step')
away.set_ylabel('distance from the start')
away.set_title('Confined, then escaping on the highway')
away.legend()
counts = np.array([colors.sum() for colors in trajectory.get_values('ant.colors')[:, 0]])
black.plot(steps, counts, label='simulated')
black.plot(
    steps[highway],
    counts[highway][0] + 12 / 104 * (steps[highway] - steps[highway][0]),
    'k--',
    label='12 per 104',
)
black.set_xlabel('step')
black.set_ylabel('black cells')
black.set_title('The highway adds black cells at a constant rate')
black.legend()
fig.tight_layout()
plt.show()

# %%
# The pattern at the end
# ----------------------
# The last frame should show the irregular blob around the start and the highway leaving it along a diagonal, with the
# ant at its tip.

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(trajectory.get_values('ant.colors')[-1, 0], cmap='binary')
ax.plot(columns[-1], rows[-1], 'r.', markersize=10)
ax.set_title('Black cells and the ant after 12,000 steps')
ax.set_axis_off()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. On a torus and on the plane the ant builds the highway, two
# cells along a diagonal and 12 more black cells every 104 steps, every step flips the cell the ant leaves and no
# other, the ant turns left on black and right on white and wraps around the torus, the plane follows a torus too large
# to wrap, and bad colours and starts are rejected.

PERIOD = 104

HIGHWAY = np.arange(0.0, 116 * PERIOD + PERIOD / 2, PERIOD)

check_system(LangtonsAntSystem(shape=(120, 120)))

highway = LangtonsAntSystem(shape=(120, 120)).prepare().simulate(horizon=HIGHWAY)
rows = highway.get_values('ant.row').ravel()
columns = highway.get_values('ant.column').ravel()
black = np.array([colors.sum() for colors in highway.get_values('ant.colors')[:, 0]])
steps = np.column_stack([np.diff(rows[-4:]), np.diff(columns[-4:])])
assert np.all(np.abs(steps) == 2)
assert np.all(steps == steps[0])
assert np.all(np.diff(black[-4:]) == 12)

flips = LangtonsAntSystem(shape=(15, 15)).prepare().simulate(horizon=np.arange(201.0))
colors = np.stack(flips.get_values('ant.colors')[:, 0])
rows = flips.get_values('ant.row').ravel()
columns = flips.get_values('ant.column').ravel()
changed = np.argwhere(np.diff(colors.astype(int), axis=0) != 0)
assert changed.tolist() == [[step, rows[step], columns[step]] for step in range(200)]

colors = np.zeros((10, 10))
colors[2, 3] = 1
left = LangtonsAntSystem(shape=(10, 10), colors=colors, start=(2, 3), heading=1).prepare()
left = left.simulate(horizon=np.arange(2.0))
right = LangtonsAntSystem(shape=(10, 10), start=(2, 3), heading=1).prepare().simulate(horizon=np.arange(2.0))
assert left.get_values('ant.heading').ravel().tolist() == [1, 0]
assert (left.get_values('ant.row')[-1, 0], left.get_values('ant.column')[-1, 0]) == (1, 3)
assert right.get_values('ant.heading').ravel().tolist() == [1, 2]
assert (right.get_values('ant.row')[-1, 0], right.get_values('ant.column')[-1, 0]) == (3, 3)

wrapped = LangtonsAntSystem(shape=(5, 5), colors=np.ones((5, 5)), start=(0, 0), heading=1).prepare()
assert wrapped.simulate(horizon=np.arange(2.0)).get_values('ant.row')[-1, 0] == 4

for arguments in ({'colors': np.zeros((4, 5))}, {'colors': np.full((5, 5), 2)}, {'start': (5, 0)}):
    with expect_error(ValidationError):
        LangtonsAntSystem(shape=(5, 5), **arguments).prepare()

until, middle = 5000, 100
plane = LangtonsAntSystem(shape=None).prepare().simulate(horizon=np.arange(0.0, until + 1 / 2, 1))
torus = LangtonsAntSystem(shape=(200, 200), start=(middle, middle)).prepare()
torus = torus.simulate(horizon=np.arange(0.0, until + 1 / 2, 1))
for state in ('ant.row', 'ant.column'):
    assert np.array_equal(plane.get_values(state).ravel(), torus.get_values(state).ravel() - middle)
black = sorted((row - middle, column - middle) for row, column in np.argwhere(torus.get_values('ant.colors')[-1, 0]))
assert sorted(plane.get_values('ant.colors')[-1, 0]) == black

highway = LangtonsAntSystem(shape=None).prepare().simulate(horizon=HIGHWAY)
rows = highway.get_values('ant.row').ravel()
columns = highway.get_values('ant.column').ravel()
steps = np.column_stack([np.diff(rows[-4:]), np.diff(columns[-4:])])
assert np.all(np.abs(steps) == 2)
assert np.all(steps == steps[0])

start = LangtonsAntSystem(shape=None, colors=[(0, 0), (5, -3)]).prepare().simulate(horizon=np.arange(2.0))
assert start.get_values('ant.heading').ravel().tolist() == [0, 3]
assert start.get_values('ant.colors')[-1, 0] == frozenset({(5, -3)})

with expect_error(ValidationError):
    LangtonsAntSystem(shape=None, colors=np.zeros((5, 5))).prepare()
