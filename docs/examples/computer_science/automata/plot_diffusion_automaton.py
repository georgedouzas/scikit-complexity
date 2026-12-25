"""
# Diffusion automaton

Every cell passes a fixed share of its difference with each of its four neighbours, so a square of ones loses its
corners, rounds off, and spreads into a Gaussian bump whose width grows as the square root of time, while the total
content stays exactly the same.
"""

# %%
# The torus has 80 by 80 cells and starts with a 10 by 10 square of ones in its middle, and the exchange share is
# `r = 0.1` for 200 steps. The image shows the content of every cell.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role

VON_NEUMANN = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class DiffusionCellElement(Element):
    """Cell of a lattice with a nonnegative content.

    A `DiscreteDiffusionInteraction` exchanges a share of the difference of contents with every neighbour. With `space`,
    the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        level:
            The initial content, or one content per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        level: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.level = level


class DiscreteDiffusionInteraction(Interaction):
    """Discrete diffusion of the contents of cells, `c' = c + r Σ (c_neighbour - c)`.

    Every cell exchanges the share `r` of the difference of contents with each of its four nearest neighbours, so the
    total content is conserved on a torus.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `level` diffuses.

        r:
            The share of the difference with a neighbour exchanged in a step, below `1 / (2 d)` in `d` dimensions.
    """

    def __init__(self, label: str, *, target: Role = 'cells', r: float = 0.1) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _get_function(self) -> Callable[..., Array]:
        """Return the content after the exchange of a share of the difference with every neighbour."""
        r = self.r

        def diffuse(level: Array, *around: Array, **kwargs: object) -> Array:
            return level + r * (sum(around) - len(around) * level)

        return diffuse

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the exchange of contents as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        level = context.target.level
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=level,
                update=self._get_function(),
                update_params={'neighborhood': VON_NEUMANN},
                label=self.label,
            ),
        ]


class DiffusionAutomatonSystem(BaseSystem):
    """A cellular automaton of diffusion, `c' = c + r Σ (c_neighbour - c)`.

    It starts from a square of ones. The total content is conserved on the torus, and the square spreads into a Gaussian
    bump. The system has the contents `cells.level`.

    Args:
        shape:
            The number of rows and columns of the torus.

        r:
            The share of the difference with a neighbour exchanged in a step.

        width:
            The side of the central square of cells that start with content 1.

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
        - Downey 2018
    """

    _topics = ('lattice', 'diffusion', 'conservation')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        r: float = 0.1,
        width: int = 10,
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
        self.r = r
        self.width = width

    def _build_system(self) -> System:
        """Return the system of the cells, a central square of ones, and their diffusion."""
        level = np.zeros(tuple(self.shape))
        rows, columns = (self.shape[0] - self.width) // 2, (self.shape[1] - self.width) // 2
        level[rows : rows + self.width, columns : columns + self.width] = 1.0
        return System(
            self.label,
            elements=[DiffusionCellElement('cells', level=level.ravel(), space=LatticeSpace(tuple(self.shape)))],
            interactions=[DiscreteDiffusionInteraction('diffusion', target='cells', r=self.r)],
        )


SYSTEM = 'diffusion_automaton'
R = 0.1

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    DiffusionAutomatonSystem(shape=(80, 80), r=R, width=10).prepare().simulate(observers=[observer], horizon=200)
)

# %%
# Spreading and conservation
# --------------------------
# On the lattice each step adds `2r` to the variance of the content along each axis, so the variance should grow as
# `(10² - 1) / 12 + 2 r t` from the square's start, the profile through the centre should approach a Gaussian of that
# variance, and the total content should stay 100 to rounding error.

levels = trajectory.get_lattice('cells.level')
times = trajectory.times
coordinates = np.arange(80) - 39.5
total = levels.sum(axis=(1, 2))
variance = (levels.sum(axis=2) * coordinates**2).sum(axis=1) / total
fig, (spread, profile) = plt.subplots(1, 2, figsize=(11, 4))
spread.plot(times, variance, label='simulated')
spread.plot(times, 99 / 12 + 2 * R * times, 'k--', label='$99/12 + 2rt$')
spread.set_xlabel('step')
spread.set_ylabel('variance along x')
spread.set_title(f'Linear spreading; total drift {np.ptp(total):.1e}')
spread.legend()
final = 99 / 12 + 2 * R * times[-1]
profile.plot(coordinates, levels[-1, 40], 'o', markersize=3, label='simulated, step 200')
profile.plot(coordinates, 100 / (2 * np.pi * final) * np.exp(-(coordinates**2) / (2 * final)), 'k', label='Gaussian')
profile.set_xlabel('cell')
profile.set_ylabel('content')
profile.set_title('The square becomes a Gaussian')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and discrete diffusion conserves the total content of the
# torus while it flattens the square.


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a system run with a frame duration, seeding it when it holds no seed."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(DiffusionAutomatonSystem(shape=(80, 80), r=R, width=10))

levels = _run(DiffusionAutomatonSystem(shape=(30, 30), width=6), 50).get_values('cells.level')
np.testing.assert_allclose(levels.sum(axis=1), 36.0)
assert levels[-1].max() < 0.5 * levels[0].max()
