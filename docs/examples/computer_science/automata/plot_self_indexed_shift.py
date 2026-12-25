"""
# Self-indexed shift over a group alphabet

Every cell holds an element of the group and takes the value of the cell at the product of its site and that value,
`τ(x)(g) = x(g · x(g))`. The cell it reads moves with the configuration, so on an infinite group no finite memory set
describes the map, which is continuous and equivariant but no cellular automaton. The run truncates the free group of
rank 2 to a ball of radius 4, where a product outside the ball reads `-1`, an element that is no element.
"""

# %%
# The ball holds 161 elements on rings by word length, colored by the number of the element each cell holds.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_gap import SymmetricGroup

from shared.checks import check_system
from shared.computer_science.automata import CayleySpace, GroupCellElement, StateTranslationNeighborhood, free_group
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.extras import load_extra
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

NO_ELEMENT = -1


class SelfIndexedShiftInteraction(Interaction):
    """Map `τ(x)(g) = x(g · x(g))` of cells whose values are elements of the group of their sites.

    Every cell takes the value of the cell at the product of its site and its own value, so the cell it reads moves
    with the configuration.

    Args:
        label:
            The label of the interaction.

        target:
            The cells on a group space, whose state `value` the map changes.
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _translate(value: Array, **kwargs: object) -> Array:
        """Return the value read at the product of a site and its own value, `x(g · x(g))`."""
        return value

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the read at the product of every site and its value as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=value,
                update=self._translate,
                update_params={'neighborhood': StateTranslationNeighborhood()},
                label=self.label,
            ),
        ]


class SelfIndexedShiftSystem(BaseSystem):
    """The map `τ(x)(g) = x(g · x(g))` over the group as alphabet.

    It is continuous and equivariant but no automaton. Every cell holds a group element, the number of its site, and
    takes the value of the cell at the product of its site and its value, so the cell it reads moves with the
    configuration. On an infinite group no finite memory set describes the map, which is continuous and commutes with
    the shifts but is no cellular automaton (Ceccherini-Silberstein and Coornaert 2023, Example 1.8.2). The simulation
    truncates the group: on a ball, a product outside it reads `-1`, a value that names no element and stays, and a
    finite group, without a radius, keeps every product. The system has the group elements `cells.value`.

    Args:
        group:
            The group, a Sage or GAP group, or `None` for the free group of rank 2.

        radius:
            The radius of the ball, or `None` for a finite group.

        initial:
            The numbers of the initial elements, one per site, or `None` for random ones.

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

    _topics = ('group', 'infinite alphabet', 'equivariant', 'free group')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        group: object | None = None,
        radius: int | None = 4,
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
        self.group = group
        self.radius = radius
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the cells on a ball of the group and the self-indexed shift."""
        space = CayleySpace(free_group(2) if self.group is None else self.group, ball=self.radius, fill=NO_ELEMENT)
        size = space.prepare().size_
        if self.initial is None:
            values = check_random_state(self.random_state).integers(0, size, size).astype(float)
        else:
            values = np.asarray(self.initial, dtype=float)
        return System(
            self.label,
            elements=[GroupCellElement('cells', value=values, space=space)],
            interactions=[SelfIndexedShiftInteraction('translation', target='cells')],
        )


SYSTEM = 'self_indexed_shift'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    SelfIndexedShiftSystem(radius=4, random_state=0).prepare().simulate(horizon=np.arange(7), observers=[observer])
)

# %%
# Truncation and equivariance
# ---------------------------
# On the ball, a cell whose product leaves the ball loses its element and keeps losing it, so the fraction of cells
# without an element should only grow, the price of the truncation. On a finite group, the symmetric group of degree
# 4 with every product a site, translating a configuration by an element `h` should translate its image by `h`, the
# equivariance `τ(h x) = h τ(x)` that holds on every group. The table of products `g h` is filled site by site, since
# every site `h` is an earlier site times one generator or its inverse.

values = trajectory.get_values('cells.value')
lost = (values == -1).mean(axis=1)
finite = SelfIndexedShiftSystem(group=SymmetricGroup(4), radius=None, random_state=1)
space = finite.prepare().system_.elements[0].space.prepare()
products = np.zeros((space.size_, space.size_), dtype=int)
products[:, 0] = np.arange(space.size_)
for site in range(1, space.size_):
    parent, letter = np.argwhere(space.generator_table_[:site] == site)[0]
    products[:, site] = space.generator_table_[products[:, parent], letter]
start = finite.prepare().system_.elements[0].value
image = finite.prepare().simulate(horizon=1).get_values('cells.value')[-1]
gaps = []
for element in range(space.size_):
    inverse = int(np.flatnonzero(products[element] == 0)[0])
    moved = SelfIndexedShiftSystem(
        group=SymmetricGroup(4),
        radius=None,
        initial=start[products[inverse]],
        random_state=0,
    )
    moved_image = moved.prepare().simulate(horizon=1).get_values('cells.value')[-1]
    gaps.append(int((moved_image != image[products[inverse]]).sum()))
fig, (truncation, equivariance) = plt.subplots(1, 2, figsize=(10, 4))
truncation.plot(trajectory.times, lost, 'o-')
truncation.set_xlabel('step')
truncation.set_ylabel('fraction of cells without an element')
truncation.set_title('Products leave the ball of F2')
equivariance.plot(np.arange(space.size_), gaps, 'o')
equivariance.set_xlabel('translating element h of S4')
equivariance.set_ylabel(r'cells where $\tau(hx) \neq h\tau(x)$')
equivariance.set_ylim(-0.5, 1)
equivariance.set_title('Equivariant on a finite group')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, every cell takes the value at the product of its site and its
# value on a finite group, and on a ball of the free group the cells whose product leaves the ball lose their element.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(SelfIndexedShiftSystem(radius=4, random_state=0))
gap = load_extra('sage.all__sagemath_gap', 'algebra', 'The checks')
system = (
    SelfIndexedShiftSystem(group=gap.PermutationGroup([[(1, 2)], [(1, 2, 3, 4)]]), radius=None, random_state=3)
    .prepare()
    .system_
)
space = system.elements[0].space.prepare()
products = space._get_translation_table(StateTranslationNeighborhood())[:, :, 0]
values = _run(system, 2).get_values('cells.value').astype(int)
sites = np.arange(space.size_)
np.testing.assert_array_equal(values[1], values[0][products[sites, values[0]]])
np.testing.assert_array_equal(values[2], values[1][products[sites, values[1]]])

values = _run(SelfIndexedShiftSystem(radius=3, random_state=0), 4).get_values('cells.value')
lost = (values == -1).mean(axis=1)
assert lost[0] == 0
assert np.all(np.diff(lost) >= 0)
assert lost[-1] > 0.5
