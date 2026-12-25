"""
# Adding machine

The cells hold the six lowest binary digits of a 2-adic integer `r`, the lowest first, the first letters of its
infinite word, a vertex of the binary tree. Every step adds 1: the lowest digit turns, and a digit turns when every
lower digit is 1, the carry. The odometer is an automorphism of the tree of infinite order whose orbits are dense, and
on the first six levels it visits all 64 vertices in turn.
"""

# %%
# The image shows the digits at every step, the lowest on the left, counting from 0.

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role

MIN_BASE = 2


class DigitCellElement(Element):
    """Cell holding a digit of a q-adic integer, from 0 to `base - 1`.

    The digit is the label of a vertex of the q-ary tree. With `space`, the element holds one cell on every site.

    Args:
        label:
            The label of the cells.

        digit:
            The initial digit, or one digit per cell.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        digit: Annotated[float | Array, ZZ] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.digit = digit


class CarryInteraction(Interaction):
    """Addition of 1 to the digits of a q-adic integer, the lowest first.

    A digit turns by the cycle `0 → 1 → ... → q - 1 → 0` when every lower digit is `q - 1`, the carry, and keeps its
    value otherwise. The lowest digit reads `q - 1` beyond the digits, so it turns at every step.

    Args:
        label:
            The label of the interaction.

        target:
            The cells of the digits, whose state `digit` the addition changes.

        base:
            The base `q`.

        n_digits:
            The number of digits.
    """

    def __init__(self, label: str, *, target: Role = 'cells', base: int = 2, n_digits: int = 6) -> None:
        super().__init__(label)
        self.target = target
        self.base = base
        self.n_digits = n_digits

    def _get_function(self) -> Callable[..., Array]:
        """Return the digit plus 1 modulo the base when every lower digit is `base - 1`, and the digit otherwise."""
        base = self.base

        def carry(*digits: Array, **kwargs: object) -> Array:
            window = np.stack(digits)
            carried = np.all(window[:-1] == base - 1, axis=0)
            return np.where(carried, (window[-1] + 1) % base, window[-1])

        return carry

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the carry, which reads every lower digit, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        lower = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(1 - self.n_digits, 1))})
        digit = context.target.digit
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=digit,
                update=self._get_function(),
                update_params={'neighborhood': lower},
                label=self.label,
            ),
        ]


class AddingMachineSystem(BaseSystem):
    """The adding machine `r → r + 1` on the q-adic integers.

    It is the odometer acting on the q-ary tree.

    The cells hold the digits of `r`, the lowest first, the first `n_digits` letters of its infinite word, a vertex of
    the q-ary tree. Every step adds 1: the lowest digit turns by the cycle `0 → 1 → ... → q - 1 → 0`, and a digit turns
    when every lower digit is `q - 1`, the carry (Ceccherini-Silberstein and Coornaert 2023, Exercise 6.59). The
    machine is an automorphism of the tree of infinite order whose orbits are dense, and on the first `n_digits` levels
    it visits all `q^n_digits` vertices in turn. The lowest digit reads `q - 1` beyond the segment, the carry of `+1`.
    The system has the digits `cells.digit`.

    Args:
        n_digits:
            The number of digits kept, the depth of the tree.

        base:
            The base `q`, at least 2.

        initial:
            The initial digits, the lowest first, or `None` for 0.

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
            The base is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('odometer', 'q-adic integers', 'self-similar group', 'tree automorphism')

    def __init__(
        self,
        *,
        n_digits: int = 6,
        base: int = 2,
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
        self.n_digits = n_digits
        self.base = base
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the digits and the addition of 1."""
        if self.base < MIN_BASE:
            error_msg = f'The base of the adding machine is at least 2, but it is {self.base}.'
            raise ParameterError(error_msg)
        values = np.zeros(self.n_digits) if self.initial is None else np.asarray(self.initial, dtype=float)
        space = LatticeSpace(self.n_digits, boundary='fixed', fill=self.base - 1)
        return System(
            self.label,
            elements=[DigitCellElement('cells', digit=values, space=space)],
            interactions=[CarryInteraction('carry', target='cells', base=self.base, n_digits=self.n_digits)],
        )


SYSTEM = 'adding_machine'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = AddingMachineSystem(n_digits=6, base=2).prepare().simulate(horizon=np.arange(65), observers=[observer])

# %%
# Counting and the portrait
# -------------------------
# The digits should read `t mod 64` at step `t`, so the orbit of 0 visits every vertex of level 6 once before it comes
# back. In base 3 the digit at level `k` turns once every `3^k` steps, the self-similar portrait of the odometer, whose
# restriction to a subtree below the digit `q - 1` is the odometer again.

digits = trajectory.get_values('cells.digit')
numbers = digits @ 2 ** np.arange(6)
ternary = AddingMachineSystem(n_digits=4, base=3).prepare().simulate(horizon=81).get_values('cells.digit')
turns = (np.diff(ternary, axis=0) != 0).sum(axis=0)
fig, (count, portrait) = plt.subplots(1, 2, figsize=(10, 4))
count.plot(trajectory.times, numbers, 'o', markersize=3, label='digits read in base 2')
count.plot(trajectory.times, trajectory.times % 64, '--', color='black', label='t mod 64')
count.set_xlabel('step t')
count.legend()
count.set_title('The odometer counts through level 6')
portrait.semilogy(np.arange(4), turns, 'o', label='turns of the digit in 81 steps')
portrait.semilogy(np.arange(4), 81 / 3 ** np.arange(4), '--', color='black', label='81 / 3^k')
portrait.set_xlabel('level k')
portrait.legend()
portrait.set_title('Base 3: level k turns every 3^k steps')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the digits read `t mod q^L` at step `t`, so the orbit
# visits every vertex of a level in turn, for a binary and a ternary odometer.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(AddingMachineSystem(n_digits=6, base=2))
for base, digits in ((2, 5), (3, 3)):
    values = _run(AddingMachineSystem(n_digits=digits, base=base), base**digits).get_values('cells.digit')
    numbers = values @ base ** np.arange(digits)
    np.testing.assert_array_equal(numbers, np.arange(base**digits + 1) % base**digits)
with expect_error(ParameterError, 'at least 2'):
    AddingMachineSystem(base=1).prepare()
