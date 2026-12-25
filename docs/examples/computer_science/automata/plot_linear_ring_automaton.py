"""
# Discrete Laplacian as a linear automaton

The cells sit on a ring, the cyclic group of order 101, and each becomes `x(g - 1) + x(g + 1) - 2 x(g)` modulo 3, the
element `a^-1 + a - 2` of the group ring over the field of three elements. From a single 1 the values spread at one
cell per step on each side, as the coefficients of `(x + 1/x - 2)^t` reduced modulo 3, a self-similar triangle.
"""

# %%
# The space-time image shows the ring at every step, the oldest at the top, colored by value.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import ZZ

from shared.checks import check_system
from skcomplex.analysis import automaton
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role

THREE_CELLS = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


class LaplacianCellElement(Element):
    """Cell of an automaton over the field of a prime number of elements.

    An example is the discrete Laplacian on a ring. With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        value:
            The initial value, an integer from 0 to the size of the field minus 1, or one value per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        value: Annotated[float | Array, ZZ] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.value = value


class LaplacianRuleInteraction(Interaction):
    """Discrete Laplacian `x(g - 1) + x(g + 1) - 2 x(g)` of cells on a ring, modulo the size of a field.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the rule updates.

        modulus:
            The prime size of the field.
    """

    def __init__(self, label: str, *, target: Role = 'cells', modulus: int = 3) -> None:
        super().__init__(label)
        self.target = target
        self.modulus = modulus

    def _get_function(self) -> Callable[[Array, Array, Array], Array]:
        """Return the discrete Laplacian taken modulo the field size."""
        modulus = self.modulus

        def laplacian(left: Array, center: Array, right: Array, **kwargs: object) -> Array:
            return (left + right - 2 * center) % modulus

        return laplacian

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the Laplacian of every cell and its two neighbours as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=value,
                update=self._get_function(),
                update_params={'neighborhood': THREE_CELLS},
                label=self.label,
            ),
        ]


class LinearRingAutomatonSystem(BaseSystem):
    """The discrete Laplacian as a linear automaton on a ring.

    It runs over the field of `modulus` elements.

    The ring is the cyclic group of order `n_cells`, a periodic lattice, and every cell becomes `x(g - 1) + x(g + 1) - 2
    x(g)` modulo the field size, the element `a^-1 + a - 2` of the group ring. From a single 1 in the middle the values
    spread as binomial coefficients reduced modulo the field size, a self-similar triangle. The system has the cells
    `cells.value`.

    Args:
        n_cells:
            The order of the cyclic group, the number of cells of the ring.

        modulus:
            The prime size of the field.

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

    _topics = ('group', 'cellular automaton', 'linear', 'Laplacian')

    def __init__(
        self,
        *,
        n_cells: int = 101,
        modulus: int = 3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('mean', group='cells', variable='value'),),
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
        self.modulus = modulus

    def _build_system(self) -> System:
        """Return the system of a ring with a single 1 in the middle and the Laplacian."""
        values = np.zeros(self.n_cells)
        values[self.n_cells // 2] = 1.0
        return System(
            self.label,
            elements=[LaplacianCellElement('cells', value=values, space=LatticeSpace(self.n_cells))],
            interactions=[LaplacianRuleInteraction('laplacian', target='cells', modulus=self.modulus)],
        )


SYSTEM = 'linear_ring_automaton'

system = LinearRingAutomatonSystem(n_cells=101, modulus=3)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(41), observers=[observer])

# %%
# Nonzero cells and invertibility
# -------------------------------
# The values are the coefficients of `(x + 1/x - 2)^t` modulo 3, so the number of nonzero cells jumps up and down
# as Lucas' theorem predicts, and it stays below the width `2 t + 1` of the light cone. The automaton is the circulant
# matrix of `a^-1 + a - 2`, whose rank over GF(3) decides whether a configuration can be recovered from its image, and
# on the integers its Laurent polynomial is surjective, not being zero, but not invertible, not being a monomial.


values = trajectory.get_values('cells.value')
steps = np.arange(values.shape[0])
ring = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
laplacian = System(
    elements=[Element('cells', values={'value': 0}, space=LatticeSpace(101))],
    interactions=[
        Interaction(
            'laplacian',
            roles={'target': 'cells'},
            laws=lambda s: [
                DynamicLaw(
                    target=s.target.value,
                    update=(1, -2, 1),
                    update_params={'neighborhood': ring, 'rule': 'linear', 'rule_params': {'field': 'GF(3)'}},
                ),
            ],
        ),
    ],
)
invertible = automaton(laplacian, kind='injective').injective
surjective = automaton(laplacian, kind='surjective', kind_params={'infinite': True}).surjective
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(steps, (values != 0).sum(axis=1), 'o-', label='nonzero cells')
ax.plot(steps, 2 * steps + 1, '--', label='light cone $2t + 1$')
ax.set_xlabel('step $t$')
ax.set_ylabel('cells')
ax.set_title(
    f'Invertible on the ring: {invertible}, surjective on Z: {surjective}',
)
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Laplacian over GF(3) from one cell gives the
# coefficients of `(x + 1/x - 2)^t` modulo 3.


def _run(system, until):
    """Return the system of the components of a ready-made system and its trajectory, seeded with 0 when unset."""
    prepared = system.prepare()
    if prepared.get_params(deep=False).get('random_state', 0) is None:
        prepared = prepared.set_params(random_state=0)
    return prepared.system_, prepared.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(LinearRingAutomatonSystem(n_cells=101, modulus=3))
_, trajectory = _run(LinearRingAutomatonSystem(n_cells=11, modulus=3), 2)
values = trajectory.get_values('cells.value')[-1]
np.testing.assert_array_equal(values, [0, 0, 0, 1, 2, 0, 2, 1, 0, 0, 0])
