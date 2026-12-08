"""Binary automata on the integers with long memory sets.

They are a nilpotent automaton and an involution.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt

from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ParameterError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ._binary_cell import BinaryCellElement

MIN_NILPOTENT_CLASS = 2
MIN_INVOLUTION_RUN = 3


class NilpotentRuleInteraction(Interaction):
    """Rule of a binary line that reaches 0 from every configuration in `n` steps.

    Every cell reads the window of offsets `-1, 0, ..., n - 1`. It becomes 0 when the whole window holds ones or when
    it is the left end of a run of ones, and keeps its value otherwise.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        n:
            The nilpotency class.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import NilpotentRuleInteraction
        >>> NilpotentRuleInteraction('rule', target='cells', n=3).n
        3
    """

    def __init__(self, label: str, *, target: Role = 'cells', n: int = 4) -> None:
        super().__init__(label)
        self.target = target
        self.n = n

    @staticmethod
    def _get_next(*values: Array, **kwargs: object) -> Array:
        """Return 0 on a window of ones or at the left end of a run of ones, and the cell otherwise.

        The values are those of the offsets `-1, 0, ..., n - 1`, so the cell itself is the second.
        """
        window = np.stack(values)
        left, center = window[0], window[1]
        killed = np.all(window == 1, axis=0) | ((left == 0) & (center == 1))
        return np.where(killed, 0.0, center)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule on the window of offsets `-1, 0, ..., n - 1` as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        window = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(-1, self.n))})
        alive = context.target.alive
        self.laws_: list[BaseLaw] = [UpdateLaw(alive, self._get_next, neighborhood=window, label=self.label)]


class InvolutiveRuleInteraction(Interaction):
    """Rule of a binary line that is its own inverse.

    Every cell reads the window of offsets `-1, 0, ..., n`. The window `alpha = 0 1^n 0` sends the cell to 0, the
    window `beta = 0 0 1^(n - 1) 0` sends it to 1, and every other window keeps it, so two steps return every
    configuration to itself.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        n:
            The length of the runs of ones.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import InvolutiveRuleInteraction
        >>> InvolutiveRuleInteraction('rule', target='cells', n=4).n
        4
    """

    def __init__(self, label: str, *, target: Role = 'cells', n: int = 3) -> None:
        super().__init__(label)
        self.target = target
        self.n = n

    @staticmethod
    def _get_next(*values: Array, **kwargs: object) -> Array:
        """Return the cell under the involution.

        The values are those of the offsets `-1, 0, ..., n`, so the cell itself is the second.
        """
        window = np.stack(values)
        run = window.shape[0] - 2
        alpha = np.asarray([0, *([1] * run), 0])[:, None]
        beta = np.asarray([0, 0, *([1] * (run - 1)), 0])[:, None]
        center = window[1]
        return np.where(np.all(window == alpha, axis=0), 0.0, np.where(np.all(window == beta, axis=0), 1.0, center))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule on the window of offsets `-1, 0, ..., n` as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        window = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(-1, self.n + 1))})
        alive = context.target.alive
        self.laws_: list[BaseLaw] = [UpdateLaw(alive, self._get_next, neighborhood=window, label=self.label)]


class NilpotentAutomatonSystem(BaseSystem):
    """A binary automaton on a ring that is nilpotent of class `n`.

    Every configuration reaches 0 in `n` steps. The memory set is `{-1, 0, ..., n - 1}`, and a cell becomes 0 when the
    whole window holds ones or when it is the left end of a run of ones, `p(-1) = 0` and `p(0) = 1`, and keeps its value
    otherwise (Ceccherini-Silberstein and Coornaert 2023, Exercise 1.15). After one step every run of ones is shorter
    than `n`, and every further step removes the left end of each run, so `n` steps reach 0 and the run of `n + 1` ones
    needs all of them. The exercise prints the memory set `{-1, ..., n - 2}`, whose class is `n - 1`, while its solution
    relies on `{-1, ..., n - 1}`, which this system takes. The system has the cells `cells.alive`.

    `simulate()` runs to time 6 in frames 1 apart by default.

    Args:
        n:
            The nilpotency class, at least 2.

        n_cells:
            The number of cells of the ring.

        density:
            The probability that a cell starts at 1, when no initial cells are given.

        initial:
            The initial cells, or `None` for random ones.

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
            The class is below 2.

    References:
        - Ceccherini-Silberstein and Coornaert 2023

    Examples:
        >>> from skcomplex.systems.computer_science.automata import NilpotentAutomatonSystem
        >>> trajectory = (
        ...     NilpotentAutomatonSystem(n=3, n_cells=12, density=1.0, random_state=0).prepare().simulate(horizon=3)
        ... )
        >>> trajectory.get_values('cells.alive').sum(axis=1).tolist()
        [12, 0, 0, 0]
    """

    _horizon = np.arange(7.0)

    _topics = ('lattice', 'cellular automaton', 'nilpotent')

    def __init__(
        self,
        *,
        n: int = 4,
        n_cells: int = 80,
        density: float = 0.7,
        initial: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('density', group='cells', variable='alive'),),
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
        self.n = n
        self.n_cells = n_cells
        self.density = density
        self.initial = initial

    def _get_cells(self) -> Array:
        """Return the initial cells, given or 1 with the probability `density`."""
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float)
        return (check_random_state(self.random_state).random(self.n_cells) < self.density).astype(float)

    def _build_system(self) -> System:
        """Return the system of a ring of cells and their nilpotent rule."""
        if self.n < MIN_NILPOTENT_CLASS:
            error_msg = f'The nilpotency class of the automaton is at least 2, but it is {self.n}.'
            raise ParameterError(error_msg)
        cells = self._get_cells()
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=LatticeSpace(cells.size))],
            interactions=[NilpotentRuleInteraction('rule', target='cells', n=self.n)],
        )


class InvolutiveAutomatonSystem(BaseSystem):
    """A binary automaton on a ring that is its own inverse.

    Its minimal memory set is `{-1, 0, ..., n}`. A cell at the left end of a run of exactly `n` ones, the window
    `alpha = 0 1^n 0`, becomes 0, a cell just before a run of exactly `n - 1` ones, the window `beta = 0 0 1^(n - 1) 0`,
    becomes 1, and every other cell keeps its value (Ceccherini-Silberstein and Coornaert 2023, Exercise 1.36). The two
    moves undo each other, so two steps return every configuration to itself, and the automaton is invertible with
    `τ^-1 = τ`. The system has the cells `cells.alive`.

    `simulate()` runs to time 10 in frames 1 apart by default.

    Args:
        n:
            The length of the runs of ones, at least 3.

        n_cells:
            The number of cells of the ring.

        density:
            The probability that a cell starts at 1, when no initial cells are given.

        initial:
            The initial cells, or `None` for random ones.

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
            The run length is below 3.

    References:
        - Ceccherini-Silberstein and Coornaert 2023

    Examples:
        >>> from skcomplex.systems.computer_science.automata import InvolutiveAutomatonSystem
        >>> values = InvolutiveAutomatonSystem(
        ...     n=3, n_cells=20, random_state=0).prepare().simulate(horizon=2).get_values('cells.alive')
        >>> bool((values[2] == values[0]).all())
        True
    """

    _horizon = np.arange(11.0)

    _topics = ('lattice', 'cellular automaton', 'invertible', 'involution')

    def __init__(
        self,
        *,
        n: int = 3,
        n_cells: int = 80,
        density: float = 0.6,
        initial: npt.ArrayLike | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('density', group='cells', variable='alive'),),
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
        self.n = n
        self.n_cells = n_cells
        self.density = density
        self.initial = initial

    def _get_cells(self) -> Array:
        """Return the initial cells, given or 1 with the probability `density`."""
        if self.initial is not None:
            return np.asarray(self.initial, dtype=float)
        return (check_random_state(self.random_state).random(self.n_cells) < self.density).astype(float)

    def _build_system(self) -> System:
        """Return the system of a ring of cells and their involutive rule."""
        if self.n < MIN_INVOLUTION_RUN:
            error_msg = f'The run length of the involutive automaton is at least 3, but it is {self.n}.'
            raise ParameterError(error_msg)
        cells = self._get_cells()
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=LatticeSpace(cells.size))],
            interactions=[InvolutiveRuleInteraction('rule', target='cells', n=self.n)],
        )
