"""
# Real quadratic automaton

The cells sit on a ring of 64 cells over the reals, and every cell becomes `x(n + 1) - x(n)^2`. The automaton is
pre-injective, so two configurations that differ on finitely many cells have different images, but it is not
injective: the constant configurations 0 and 1 both map to 0. Its image is dense without being closed or everything.
"""

# %%
# The run starts from small random values, which the square pulls down at every step.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import RR

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})


class RealCellElement(Element):
    """Cell of an automaton over the real numbers.

    With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        value:
            The initial value, or one value per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        value: Annotated[float | Array, RR] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.value = value


class QuadraticRuleInteraction(Interaction):
    """Rule `τ(x)(n) = x(n + 1) - x(n)^2` of cells holding real numbers.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the rule changes.
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _get_quadratic(here: Array, right: Array, **kwargs: object) -> Array:
        """Return `x(n + 1) - x(n)^2`."""
        return right - here**2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule on a cell and the cell to its right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=value,
                update=self._get_quadratic,
                update_params={'neighborhood': FORWARD},
                label=self.label,
            ),
        ]


class RealQuadraticAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = x(n + 1) - x(n)^2` over the reals on a ring.

    It is pre-injective but not injective, since the constant configurations 0 and 1 both map to 0, and its image is
    dense but neither closed nor everything (Ceccherini-Silberstein and Coornaert 2023, Exercise 5.64). The square pulls
    the cells down at every step, and cells far from the origin run off to minus infinity. The system has the cells
    `cells.value`.

    Args:
        n_cells:
            The number of cells of the ring.

        amplitude:
            The half width of the uniform initial values.

        initial:
            The initial values, or `None` for random ones.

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

    _topics = ('lattice', 'infinite alphabet', 'reals', 'pre-injective')

    def __init__(
        self,
        *,
        n_cells: int = 64,
        amplitude: float = 0.25,
        initial: npt.ArrayLike | None = None,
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
        self.n_cells = n_cells
        self.amplitude = amplitude
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of a ring of real cells and the quadratic rule."""
        if self.initial is None:
            values = check_random_state(self.random_state).uniform(-self.amplitude, self.amplitude, self.n_cells)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[RealCellElement('cells', value=values, space=LatticeSpace(self.n_cells))],
            interactions=[QuadraticRuleInteraction('quadratic', target='cells')],
        )


SYSTEM = 'real_quadratic_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    RealQuadraticAutomatonSystem(n_cells=64, amplitude=0.25, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(7), observers=[observer])
)

# %%
# Collisions and the drift
# ------------------------
# The constant configurations 0 and 1 should have the same image 0, the failure of injectivity. Changing one cell of a
# configuration should change its image at that cell and the cell before it, so finitely supported changes never
# vanish, the pre-injectivity. The mean of the cells drifts down by the mean square at every step.


def step(values):
    return (
        RealQuadraticAutomatonSystem(n_cells=values.size, initial=values, random_state=0).prepare().simulate(horizon=1)
    )


zero = step(np.zeros(8)).get_values('cells.value')[-1]
one = step(np.ones(8)).get_values('cells.value')[-1]
start = trajectory.get_values('cells.value')[0]
changed = start.copy()
changed[20] += 0.1
moved = np.flatnonzero(step(changed).get_values('cells.value')[-1] != step(start).get_values('cells.value')[-1])
values = trajectory.get_values('cells.value')
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trajectory.times, values.mean(axis=1), 'o-', label='mean of the cells')
ax.plot(trajectory.times, np.median(values, axis=1), 's-', label='median of the cells')
ax.set_xlabel('step')
ax.set_title(f'tau(0) = tau(1): {np.array_equal(zero, one)}, a change at cell 20 moves cells {moved.tolist()}')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the constant configurations 0 and 1 have the same image, and
# every cell steps to `x(n + 1) - x(n)^2`.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(RealQuadraticAutomatonSystem(n_cells=64, amplitude=0.25, random_state=0))
zero = _run(RealQuadraticAutomatonSystem(n_cells=8, initial=np.zeros(8), random_state=0), 1)
one = _run(RealQuadraticAutomatonSystem(n_cells=8, initial=np.ones(8), random_state=0), 1)
np.testing.assert_array_equal(zero.get_values('cells.value')[-1], one.get_values('cells.value')[-1])
values = _run(RealQuadraticAutomatonSystem(n_cells=16, random_state=0), 1).get_values('cells.value')
np.testing.assert_allclose(values[1], np.roll(values[0], -1) - values[0] ** 2)
