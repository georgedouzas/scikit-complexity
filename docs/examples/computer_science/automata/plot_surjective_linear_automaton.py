"""
# Surjective linear automaton on the free group

The cells sit on a ball of radius 5 of the free group F2 and hold vectors of `K^2` over the field of two elements.
Every cell becomes `q1(x(ga)) + q1(x(ga^-1)) + q2(x(gb)) + q2(x(gb^-1))`, with `q1(h, k) = (h, 0)` and
`q2(h, k) = (0, h)`. The automaton is surjective but not pre-injective, the other half of the failure of the Garden of
Eden theorem on the free group.
"""

# %%
# The run starts from random vectors and logs both coordinates of the cells.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from shared.computer_science.automata import CayleySpace, GeneratorNeighborhood, PairCellElement, free_group
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

FREE_GENERATORS = GeneratorNeighborhood(('a', 'b'), center=False)
MIN_MODULUS = 2


class SurjectiveLinearRuleInteraction(Interaction):
    """Linear rule on pairs, `q1(x(ga)) + q1(x(ga^-1)) + q2(x(gb)) + q2(x(gb^-1))`.

    The maps are `q1(h, k) = (h, 0)` and `q2(h, k) = (0, h)`, over the field of a prime number of elements.

    Args:
        label:
            The label of the interaction.

        target:
            The cells on the free group, whose states `first` and `second` the rule updates.

        modulus:
            The prime size of the field `K`.
    """

    def __init__(self, label: str, *, target: Role = 'cells', modulus: int = 2) -> None:
        super().__init__(label)
        self.target = target
        self.modulus = modulus

    def _get_function(self) -> Callable[..., tuple[Array, Array]]:
        """Return the rule on the pairs at `a`, `a^-1`, `b`, and `b^-1`."""
        modulus = self.modulus

        def linear(*values: Array, **kwargs: object) -> tuple[Array, Array]:
            first = values[:4]
            return (first[0] + first[1]) % modulus, (first[2] + first[3]) % modulus

        return linear

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the pairs as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        states = (context.target.first, context.target.second)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=states,
                update=self._get_function(),
                update_params={'neighborhood': FREE_GENERATORS},
                label=self.label,
            ),
        ]


class SurjectiveLinearAutomatonSystem(BaseSystem):
    """A linear automaton over `K^2` on the free group F2.

    It is surjective but not pre-injective. Every cell becomes `q1(x(ga)) + q1(x(ga^-1)) + q2(x(gb)) + q2(x(gb^-1))`,
    where `q1(h, k) = (h, 0)` and `q2(h, k) = (0, h)`, over the field of a prime number `modulus` of elements
    (Ceccherini-Silberstein and Coornaert 2023, Section 8.11). The configuration `(0, 1)` at the identity and 0
    elsewhere maps to 0, so the automaton is not pre-injective, while a preimage of every configuration is built by
    induction on the word length, so it is surjective, which the Garden of Eden theorem forbids on amenable groups.
    Cells on the boundary of the ball read 0 outside it. The system has the coordinates `cells.first` and
    `cells.second`.

    Args:
        radius:
            The radius of the ball of F2.

        modulus:
            The prime size of the field `K`.

        initial:
            The initial pairs, an array of shape `(sites, 2)`, or `None` for random ones.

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
            The modulus is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('group', 'cellular automaton', 'free group', 'linear', 'Garden of Eden')
    _extras = ('algebra',)

    def __init__(
        self,
        *,
        radius: int = 5,
        modulus: int = 2,
        initial: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('first_mean', group='cells', variable='first'),
            Observable('second_mean', group='cells', variable='second'),
        ),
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
        self.radius = radius
        self.modulus = modulus
        self.initial = initial

    def _get_pairs(self, space: BaseSpace) -> Array:
        """Return the initial pairs, one row of two coordinates per site, random modulo the modulus by default."""
        if self.modulus < MIN_MODULUS:
            error_msg = f'The order of the cyclic group H is at least 2, but it is {self.modulus}.'
            raise ParameterError(error_msg)
        size = space.prepare().size_
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float).reshape(size, 2)
        return check_random_state(self.random_state).integers(0, self.modulus, (size, 2)).astype(float)

    def _build_system(self) -> System:
        """Return the system of pairs on a ball of the free group of rank 2 and the linear rule."""
        space = CayleySpace(free_group(2), ball=self.radius)
        pairs = self._get_pairs(space)
        return System(
            self.label,
            elements=[PairCellElement('cells', first=pairs[:, 0], second=pairs[:, 1], space=space)],
            interactions=[SurjectiveLinearRuleInteraction('rule', target='cells', modulus=self.modulus)],
        )


SYSTEM = 'surjective_linear_automaton'

system = SurjectiveLinearAutomatonSystem(radius=5, modulus=2, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(11), observers=[observer])

# %%
# A vanishing vector and a preimage
# ---------------------------------
# The vector `(0, 1)` at the identity and 0 elsewhere should map to 0, so two configurations that differ at one cell
# share their image. A preimage of a random target on the ball of radius 3 is built cell by cell from the identity
# outwards, as in the proof, and its image should equal the target there.

space = system.prepare().system_.elements[0].space.prepare()
table = space.generator_table_
kernel = np.zeros((space.size_, 2))
kernel[0, 1] = 1
vanishing = SurjectiveLinearAutomatonSystem(radius=5, initial=kernel, random_state=0).prepare().simulate(horizon=1)
rng = np.random.default_rng(1)
target = rng.integers(0, 2, (space.size_, 2))
preimage = np.zeros((space.size_, 2))
assigned = np.zeros(space.size_, dtype=bool)
assigned[0] = True
for site in np.argsort(space.lengths_, kind='stable'):
    if space.lengths_[site] > 3:
        break
    for axis in (0, 1):
        neighbours = table[site, 2 * axis : 2 * axis + 2]
        fresh = neighbours[~assigned[neighbours]]
        known = preimage[neighbours[assigned[neighbours]], 0].sum()
        if fresh.size:
            preimage[fresh[0], 0] = (target[site, axis] - known) % 2
            assigned[fresh] = True
image = SurjectiveLinearAutomatonSystem(radius=5, initial=preimage, random_state=0).prepare().simulate(horizon=1)
inner = space.lengths_ <= 3
hits = (image.get_values('cells.first')[-1][inner] == target[inner, 0]) & (
    image.get_values('cells.second')[-1][inner] == target[inner, 1]
)
fig, ax = plt.subplots(figsize=(7, 4))
lengths = space.lengths_[inner]
ax.plot(np.unique(lengths), [hits[lengths == length].mean() for length in np.unique(lengths)], 'o-')
ax.set_xlabel('word length')
ax.set_ylabel('fraction of cells where the image hits the target')
ax.set_ylim(0, 1.05)
zero = not (vanishing.get_values('cells.first')[-1].any() or vanishing.get_values('cells.second')[-1].any())
ax.set_title(f'(0, 1) at the identity maps to 0: {zero}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, `(0, 1)` at the identity maps to 0, the image sums the first
# coordinates at the generators, and a trivial group is rejected.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


def _pairs(system):
    """Return the first and second coordinates after one step."""
    trajectory = _run(system, 1)
    return trajectory.get_values('cells.first')[-1], trajectory.get_values('cells.second')[-1]


check_system(SurjectiveLinearAutomatonSystem(radius=5, modulus=2, random_state=0))
pairs = np.zeros((161, 2))
pairs[0, 1] = 1
first, second = _pairs(SurjectiveLinearAutomatonSystem(radius=4, initial=pairs, random_state=0))
assert not first.any()
assert not second.any()

system = SurjectiveLinearAutomatonSystem(radius=3, modulus=3, random_state=0).prepare().system_
space = system.elements[0].space.prepare()
trajectory = _run(system, 1)
first = np.append(trajectory.get_values('cells.first')[0], 0)
table = np.where(space.generator_table_ >= 0, space.generator_table_, space.size_)
np.testing.assert_array_equal(trajectory.get_values('cells.first')[-1], (first[table[:, 0]] + first[table[:, 1]]) % 3)
np.testing.assert_array_equal(trajectory.get_values('cells.second')[-1], (first[table[:, 2]] + first[table[:, 3]]) % 3)

with expect_error(ParameterError, 'at least 2'):
    SurjectiveLinearAutomatonSystem(modulus=1, random_state=0).prepare()
