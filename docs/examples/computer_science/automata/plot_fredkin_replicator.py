"""
# Fredkin's replicator

Every cell of this planar automaton takes the parity of its four nearest neighbours. The rule is so simple that it is
linear modulo 2, and that makes it copy any pattern: at the times 2, 4, 8, 16, and so on, the initial pattern reappears
as four translated copies, and in between the copies multiply into more intricate arrangements.
"""

# %%
# The torus has 128 by 128 cells and starts from a circumference of radius 4, as in Dilão's example. The run lasts 32
# steps and the image shows live cells in yellow.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system
from shared.computer_science.automata import BinaryCellElement, LifeRuleInteraction
from skcomplex.core.components.spaces import LatticeSpace, Neighborhood
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

HALF_CELL = 0.5


class FredkinReplicatorSystem(BaseSystem):
    """Fredkin's parity automaton.

    Its local law copies any initial pattern into translated replicas.

    Every cell takes the sum modulo 2 of its four nearest neighbours, `x(i, j, n + 1) = x(i - 1, j, n) + x(i + 1, j, n)
    + x(i, j - 1, n) + x(i, j + 1, n) (mod 2)`. The law is linear over the integers modulo 2, and raising it to the
    power `2^k` gives the sum of the pattern translated by `2^k` cells in each of the four directions, so at the times
    `2^k` the initial pattern reappears four times, far enough apart not to overlap once `2^k` exceeds its width, and at
    other times the copies multiply in more complex arrangements. By default the pattern is a circumference, as in
    Dilão's example. The system has the cells `cells.alive`.

    Args:
        shape:
            The number of rows and columns of the torus.

        initial:
            The initial cells, an array of the shape, or `None` for a circumference of the radius in the middle.

        radius:
            The radius of the default circumference.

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
        - Fredkin 1990
        - Dilão 1993
        - Dilão 2023
    """

    _topics = ('lattice', 'replicator', 'linear', 'parity')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (128, 128),
        initial: npt.ArrayLike | None = None,
        radius: float = 4.0,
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
        self.initial = initial
        self.radius = radius

    def _build_system(self) -> System:
        """Return the system of the cells, a circumference by default, and their parity rule."""
        if self.initial is None:
            rows, columns = np.indices(tuple(self.shape))
            distance = np.hypot(rows - self.shape[0] // 2, columns - self.shape[1] // 2)
            values = (np.abs(distance - self.radius) < HALF_CELL).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        parity = LifeRuleInteraction(
            'rule',
            target='cells',
            born=(1, 3),
            survive=(1, 3),
            neighborhood=Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}),
        )
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=values.ravel(), space=LatticeSpace(tuple(self.shape)))],
            interactions=[parity],
        )


SYSTEM = 'fredkin_replicator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    FredkinReplicatorSystem().set_params(random_state=0).prepare().simulate(horizon=np.arange(33), observers=[observer])
)

# %%
# Copies at the powers of two
# ---------------------------
# The snapshots should show the circle at step 0, a crowded pattern at steps 13 and 26, and exactly four circles at
# steps 16 and 32, each shifted by that many cells in one of the four directions.

cells = trajectory.get_lattice('cells.alive')
fig, axes = plt.subplots(1, 5, figsize=(14, 3))
for ax, step in zip(axes, (0, 13, 16, 26, 32), strict=True):
    ax.imshow(np.asarray(cells[step]), cmap='viridis')
    ax.set_title(f'n = {step}')
    ax.set_axis_off()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and at the times 16 and 32 the state is the sum modulo 2 of
# the pattern shifted by that many cells, four copies of it.

check_system(FredkinReplicatorSystem().set_params(random_state=0))

copies = FredkinReplicatorSystem().set_params(random_state=0).prepare().simulate(horizon=np.arange(33))
cells = copies.get_lattice('cells.alive')
for step in (16, 32):
    shifted = [np.roll(cells[0], shift, axis) for shift in (step, -step) for axis in (0, 1)]
    assert np.array_equal(cells[step], sum(shifted) % 2)
    assert cells[step].sum() == 4 * cells[0].sum()
