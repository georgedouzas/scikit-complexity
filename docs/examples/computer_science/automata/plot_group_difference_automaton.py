"""
# Group-valued difference automaton

The cells sit on a ring of 60 cells and hold elements of the symmetric group of degree 3, and every cell becomes
`x(n)^-1 x(n + 1)`, the difference of a cell and its right neighbour in the group. Over the integers the automaton is
surjective but not injective, since every constant configuration maps to the identity. On the ring the product of the
image around the ring is the identity.
"""

# %%
# The run starts from random elements, numbered by Sage's Cayley table with the identity 0.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_gap import SymmetricGroup

from shared.checks import check_system
from shared.computer_science.automata import GroupCellElement
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.extras import load_extra
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})


class GroupDifferenceInteraction(Interaction):
    """Difference `τ(x)(n) = x(n)^-1 x(n + 1)` of cells holding elements of a finite group.

    Cells hold group elements by their number in the Cayley table of Sage, the identity first.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the difference changes.

        group:
            The finite group, a Sage permutation group, or `None` for the symmetric group of degree 3.
    """

    def __init__(self, label: str, *, target: Role = 'cells', group: object | None = None) -> None:
        super().__init__(label)
        self.target = target
        self.group = group

    def _get_function(self) -> Callable[[Array, Array], Array]:
        """Return the number of `x(n)^-1 x(n + 1)`, read from the Cayley table and the inverses."""
        gap = load_extra('sage.all__sagemath_gap', 'algebra', 'GroupDifferenceInteraction')
        alphabet: Any = gap.SymmetricGroup(3) if self.group is None else self.group
        product = np.asarray(alphabet.cayley_table().table(), dtype=np.intp)
        inverse = np.argmin(product, axis=1).astype(np.intp)

        def difference(here: Array, right: Array, **kwargs: object) -> Array:
            return product[inverse[here.astype(np.intp)], right.astype(np.intp)].astype(float)

        return difference

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the difference with the cell to the right as the law.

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
                update_params={'neighborhood': FORWARD},
                label=self.label,
            ),
        ]


class GroupDifferenceAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = x(n)^-1 x(n + 1)` whose alphabet is a finite group.

    It runs on a ring. Over the integers, with the generator `s0 = 1` of infinite order and a nontrivial group alphabet,
    the automaton is surjective but not injective (Ceccherini-Silberstein and Coornaert 2023, Exercise 3.24): every
    constant configuration maps to the identity. The ring is the finite quotient of order `n_cells`, where the product
    of the image around the ring is the identity. Cells hold group elements by their number in the Cayley table of Sage,
    the identity first. The system has the group elements `cells.value`.

    Args:
        n_cells:
            The number of cells of the ring.

        group:
            The finite group, a Sage permutation group, or `None` for the symmetric group of degree 3.

        initial:
            The initial numbers of the elements, or `None` for random ones.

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

    _topics = ('lattice', 'group alphabet', 'surjective', 'symmetric group')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        n_cells: int = 60,
        group: object | None = None,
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
        self.group = group
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of a ring of group elements and their difference."""
        gap = load_extra('sage.all__sagemath_gap', 'algebra', f'The system {'GroupDifferenceAutomatonSystem'}')
        alphabet: Any = gap.SymmetricGroup(3) if self.group is None else self.group
        order = int(alphabet.order())
        if self.initial is None:
            values = check_random_state(self.random_state).integers(0, order, self.n_cells).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[GroupCellElement('cells', value=values, space=LatticeSpace(self.n_cells))],
            interactions=[GroupDifferenceInteraction('difference', target='cells', group=self.group)],
        )


SYSTEM = 'group_difference_automaton'

system = GroupDifferenceAutomatonSystem(n_cells=60, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(31), observers=[observer])

# %%
# Constants and the product around the ring
# -----------------------------------------
# Every constant configuration should map to the identity, so the six constants share one image. The ordered product
# of the image around the ring telescopes to `x(0)^-1 x(0)`, the identity, at every step.

product = np.asarray(SymmetricGroup(3).cayley_table().table(), dtype=np.intp)
values = trajectory.get_values('cells.value').astype(int)
loops = []
for row in values[1:]:
    total = 0
    for element in row:
        total = product[total, element]
    loops.append(total)
constants = [
    GroupDifferenceAutomatonSystem(n_cells=10, initial=np.full(10, element), random_state=0)
    .prepare()
    .simulate(horizon=1)
    for element in range(6)
]
fig, (image, check) = plt.subplots(1, 2, figsize=(10, 4))
image.imshow(values, aspect='auto', cmap='tab10', interpolation='nearest')
image.set_xlabel('cell n')
image.set_ylabel('step')
image.set_title('Elements of S3 along the ring')
check.plot(np.arange(1, values.shape[0]), loops, 'o')
check.set_xlabel('step')
check.set_ylabel('product of the image around the ring')
identity = all(not trajectory.get_values('cells.value')[-1].any() for trajectory in constants)
check.set_title(f'Every constant maps to the identity: {identity}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, every constant configuration maps to the identity, and every
# cell steps to `x(n)^-1 x(n + 1)` in the symmetric group of degree 3.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(GroupDifferenceAutomatonSystem(n_cells=60, random_state=0))
gap = load_extra('sage.all__sagemath_gap', 'algebra', 'The checks')
for element in range(6):
    values = _run(
        GroupDifferenceAutomatonSystem(n_cells=7, initial=np.full(7, element), random_state=0),
        1,
    ).get_values('cells.value')[-1]
    np.testing.assert_array_equal(values, 0)
values = _run(GroupDifferenceAutomatonSystem(n_cells=30, random_state=1), 1).get_values('cells.value').astype(int)
product = np.asarray(gap.SymmetricGroup(3).cayley_table().table(), dtype=np.intp)
inverse = np.argmin(product, axis=1)
np.testing.assert_array_equal(values[1], product[inverse[values[0]], np.roll(values[0], -1)])
ordered = product[np.arange(6), inverse]
np.testing.assert_array_equal(ordered, 0)
