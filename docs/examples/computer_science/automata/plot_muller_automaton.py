"""
# Muller's automaton on the free group

The cells sit on a ball of radius 5 of the free group F2 and hold pairs `(h, k)` of integers modulo 2. Every cell
becomes `p1(x(ga)) + p2(x(gb)) + p1(x(ga^-1)) + p2(x(gb^-1))`, with `p1(h, k) = (h, 0)` and `p2(h, k) = (k, 0)`. The
image lies in `H x {0}`, so the automaton is not surjective, yet it is pre-injective, which the Garden of Eden theorem
forbids on amenable groups such as the integers.
"""

# %%
# The ball holds 485 elements on rings by word length, and the run logs both coordinates of the cells.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from shared.computer_science.automata import CayleySpace, GeneratorNeighborhood, PairCellElement, free_group
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParamError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state

FREE_GENERATORS = GeneratorNeighborhood(('a', 'b'), center=False)
MIN_MODULUS = 2


class MullerRuleInteraction(Interaction):
    """Muller's rule on pairs, `p1(x(ga)) + p2(x(gb)) + p1(x(ga^-1)) + p2(x(gb^-1))`.

    The projections are `p1(h, k) = (h, 0)` and `p2(h, k) = (k, 0)`, and the sum is taken modulo the order of the
    cyclic group, so every image lies in `H x {0}`.

    Args:
        label:
            The label of the interaction.

        target:
            The cells on the free group, whose states `first` and `second` the rule updates.

        modulus:
            The order `n` of the cyclic group `H`.
    """

    def __init__(self, label: str, *, target: Role = 'cells', modulus: int = 2) -> None:
        super().__init__(label)
        self.target = target
        self.modulus = modulus

    def _get_function(self) -> Callable[..., tuple[Array, Array]]:
        """Return the rule on the pairs at `a`, `a^-1`, `b`, and `b^-1`."""
        modulus = self.modulus

        def muller(*values: Array, **kwargs: object) -> tuple[Array, Array]:
            first, second = values[:4], values[4:]
            total = first[0] + first[1] + second[2] + second[3]
            return total % modulus, np.zeros_like(total)

        return muller

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the pairs as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        states = (context.get_value(f'{self.target}.first'), context.get_value(f'{self.target}.second'))
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=states,
                update=self._get_function(),
                update_params={'neighborhood': FREE_GENERATORS},
                label=self.label,
            ),
        ]


class MullerAutomatonSystem(BaseSystem):
    """Muller's automaton on the free group F2, pre-injective but not surjective.

    The alphabet is `A = H x H` for the cyclic group `H` of order `modulus`, and every cell becomes `p1(x(ga)) +
    p2(x(gb)) + p1(x(ga^-1)) + p2(x(gb^-1))`, where `p1(h, k) = (h, 0)` and `p2(h, k) = (k, 0)` (Ceccherini-Silberstein
    and Coornaert 2023, Section 5.11). The image lies in `H x {0}`, so the automaton is not surjective, yet two
    configurations that differ on a finite set have different images, so it is pre-injective, which the Garden of Eden
    theorem forbids on amenable groups. For a prime modulus it is the linear automaton over `K^2` of Section 8.10. Cells
    on the boundary of the ball read 0 outside it. The system has the coordinates `cells.first` and `cells.second`.

    Args:
        radius:
            The radius of the ball of F2.

        modulus:
            The order of `H`, at least 2.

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
        ParamError:
            The modulus is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('group', 'cellular automaton', 'free group', 'Garden of Eden')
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
            raise ParamError(error_msg)
        size = space.prepare().size_
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float).reshape(size, 2)
        return check_random_state(self.random_state).integers(0, self.modulus, (size, 2)).astype(float)

    def _build_system(self) -> System:
        """Return the system of pairs on a ball of the free group of rank 2 and Muller's rule."""
        space = CayleySpace(free_group(2), ball=self.radius)
        pairs = self._get_pairs(space)
        return System(
            self.label,
            components=[
                PairCellElement('cells', first=pairs[:, 0], second=pairs[:, 1], space=space),
                MullerRuleInteraction('rule', target='cells', modulus=self.modulus),
            ],
        )


SYSTEM = 'muller_automaton'

system = MullerAutomatonSystem(radius=5, modulus=2, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(11), observers=[observer])

# %%
# Image and pre-injectivity
# -------------------------
# After one step the second coordinate should be 0 everywhere, so no configuration with a nonzero second coordinate is
# an image. A nonzero configuration supported inside the ball of radius 3 should never map to 0: its element of
# largest length leaves a nonzero value one step further out, which the proof of the theorem reads.

second = trajectory.get_values('cells.second')
space = system.prepare().system_.components[0].space.prepare()
interior = np.flatnonzero(space.lengths_ <= 3)
rng = np.random.default_rng(1)
supports, images = [], []
for _ in range(40):
    pairs = np.zeros((space.size_, 2))
    chosen = rng.choice(interior, size=rng.integers(1, 6), replace=False)
    pairs[chosen] = rng.integers(0, 2, (chosen.size, 2))
    pairs[chosen[0], 0] = 1
    image = MullerAutomatonSystem(radius=5, initial=pairs, random_state=0).prepare().simulate(horizon=1)
    supports.append(int(pairs.any(axis=1).sum()))
    images.append(int(image.get_values('cells.first')[-1].astype(bool).sum()))
fig, (coordinates, check) = plt.subplots(1, 2, figsize=(10, 4))
coordinates.plot(trajectory.times, (second != 0).mean(axis=1), 'o-', label='second coordinate')
coordinates.plot(
    trajectory.times,
    (trajectory.get_values('cells.first') != 0).mean(axis=1),
    's-',
    label='first coordinate',
)
coordinates.set_xlabel('step')
coordinates.set_ylabel('fraction of nonzero cells')
coordinates.set_title('The image lies in H x {0}')
coordinates.legend()
check.plot(supports, images, 'o')
check.set_xlabel('cells of a finite nonzero configuration')
check.set_ylabel('nonzero cells of its image')
check.set_ylim(bottom=0)
check.set_title('Finite nonzero configurations never vanish')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its images lie in the first factor, a cell reads the
# projections at the generators, nonzero configurations well inside the ball have nonzero images, and a trivial group
# is rejected.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


def _pairs(system):
    """Return the first and second coordinates after one step."""
    trajectory = _run(system, 1)
    return trajectory.get_values('cells.first')[-1], trajectory.get_values('cells.second')[-1]


check_system(MullerAutomatonSystem(radius=5, modulus=2, random_state=0))
_, second = _pairs(MullerAutomatonSystem(radius=3, modulus=3, random_state=0))
np.testing.assert_array_equal(second, 0)

system = MullerAutomatonSystem(radius=3, modulus=5, random_state=0).prepare().system_
space = system.components[0].space.prepare()
trajectory = _run(system, 1)
first, second = trajectory.get_values('cells.first')[0], trajectory.get_values('cells.second')[0]
padded_first, padded_second = np.append(first, 0), np.append(second, 0)
table = np.where(space.generator_table_ >= 0, space.generator_table_, space.size_)
expected = padded_first[table[:, 0]] + padded_first[table[:, 1]] + padded_second[table[:, 2]]
expected = (expected + padded_second[table[:, 3]]) % 5
np.testing.assert_array_equal(trajectory.get_values('cells.first')[-1], expected)

system = MullerAutomatonSystem(radius=4, random_state=0).prepare().system_
space = system.components[0].space.prepare()
interior = np.flatnonzero(space.lengths_ <= 2)
rng = np.random.default_rng(0)
for _ in range(20):
    pairs = np.zeros((space.size_, 2))
    pairs[interior] = rng.integers(0, 2, (interior.size, 2))
    if not pairs.any():
        continue
    first, _ = _pairs(MullerAutomatonSystem(radius=4, initial=pairs, random_state=0))
    assert first.any()

with expect_error(ParamError, 'at least 2'):
    MullerAutomatonSystem(modulus=1, random_state=0).prepare()
