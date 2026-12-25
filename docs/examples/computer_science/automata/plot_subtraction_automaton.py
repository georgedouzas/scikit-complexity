"""
# Subtraction automaton over the naturals

The cells sit on a segment of 41 cells over the natural numbers, and every cell becomes `max(0, x(n) - x(n + 1))`.
The staircase `x_M`, equal to `M` before the origin and descending by one from it, maps to a block of `M` ones from the
origin. As `M` grows these blocks converge to the ones on the whole half line, a configuration that is no image, so
the image of the automaton over the infinite alphabet `N` is not closed.
"""

# %%
# The run starts from the staircase of height 10 and shows the cells at every step.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from shared.computer_science.automata import PascalCellElement
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role

FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})


class SubtractionRuleInteraction(Interaction):
    """Truncated difference `τ(x)(n) = max(0, x(n) - x(n + 1))` of cells holding natural numbers.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the difference changes.
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _subtract(here: Array, right: Array, **kwargs: object) -> Array:
        """Return the truncated difference `max(0, x(n) - x(n + 1))` of the naturals."""
        return np.maximum(0.0, here - right)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the truncated difference with the cell to the right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=value, update=self._subtract, update_params={'neighborhood': FORWARD}, label=self.label),
        ]


class SubtractionAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = max(0, x(n) - x(n + 1))` over the naturals.

    Its image is not closed. The image of the configurations `x_M`, equal to `M` left of the origin and to
    `max(0, M - n)` from it, is the block of `M` ones from the origin. These blocks converge to the configuration of
    ones on the half line, which is no image, so the image of the automaton over the infinite alphabet `N` is not closed
    (Ceccherini-Silberstein and Coornaert 2023, Example 3.3.3). The cells sit on a segment with fixed ends that read 0,
    and start at `x_M` with `M = height`, its origin a quarter of the way along. The system has the cells `cells.value`.

    Args:
        n_cells:
            The number of cells.

        height:
            The value `M` of the staircase.

        initial:
            The initial values, or `None` for the staircase.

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
        ParameterError:
            The height is negative.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('lattice', 'infinite alphabet', 'naturals', 'non-closed image')

    def __init__(
        self,
        *,
        n_cells: int = 41,
        height: int = 10,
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
        self.height = height
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the staircase on a segment and the truncated difference."""
        if self.height < 0:
            error_msg = f'The height of the staircase is a natural number, but it is {self.height}.'
            raise ParameterError(error_msg)
        if self.initial is None:
            origin = self.n_cells // 4
            steps = np.arange(self.n_cells) - origin
            values = np.where(steps < 0, self.height, np.maximum(0, self.height - steps)).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[PascalCellElement('cells', value=values, space=LatticeSpace(self.n_cells, boundary='fixed'))],
            interactions=[SubtractionRuleInteraction('subtraction', target='cells')],
        )


SYSTEM = 'subtraction_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    SubtractionAutomatonSystem(n_cells=41, height=10).prepare().simulate(horizon=np.arange(11), observers=[observer])
)

# %%
# Images of the staircases
# ------------------------
# The image of every staircase `x_M` should be the block of `M` ones from the origin, so the images agree with the
# half line of ones on longer and longer windows. A preimage of the half line itself would need a cell `x(n)` larger
# than `x(n + 1)` by one for ever, a strictly decreasing sequence of naturals, which does not exist.

heights = [2, 5, 10, 20]
fig, ax = plt.subplots(figsize=(7, 4))
for offset, height in enumerate(heights):
    staircase = SubtractionAutomatonSystem(n_cells=41, height=height)
    image = staircase.prepare().simulate(horizon=1).get_values('cells.value')[-1]
    ax.step(np.arange(41) - 10, image + 1.5 * offset, where='mid', label=f'image of $x_{{{height}}}$')
ax.set_xlabel('cell n')
ax.set_yticks([])
ax.set_title('Blocks of ones grow towards the half line, which is no image')
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the staircase of height `M` maps to the block of `M` ones
# from the origin, and a negative height is rejected.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(SubtractionAutomatonSystem(n_cells=41, height=10))
for height in (3, 6, 9):
    values = _run(SubtractionAutomatonSystem(n_cells=40, height=height), 1).get_values('cells.value')[-1]
    expected = np.zeros(40)
    expected[10 : 10 + height] = 1
    np.testing.assert_array_equal(values, expected)
with expect_error(ParameterError, 'natural number'):
    SubtractionAutomatonSystem(height=-1).prepare()
