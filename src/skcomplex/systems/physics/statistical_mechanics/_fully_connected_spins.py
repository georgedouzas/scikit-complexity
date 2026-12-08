"""Fully connected spin systems with Glauber dynamics.

The module covers the Curie-Weiss magnet and the Sherrington-Kirkpatrick glass.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import JumpLaw
from ....core.components.laws.utils import reduction, where
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

INITIALS = ('up', 'random')


class FullyConnectedSpinElement(Element):
    """Ising spins of 1 or -1, each coupled to every other spin.

    Args:
        label:
            The label of the spin or the group.

        spin:
            The initial spin, 1 or -1, or one spin per site.

        space:
            The row of sites of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import FullyConnectedSpinElement
        >>> FullyConnectedSpinElement('spin').spin
        1.0
    """

    _visual = ('image', {'states': ('spin',), 'low': -1.0, 'high': 1.0})

    def __init__(self, label: str, *, spin: object = 1.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.spin = spin


class GlauberFlipInteraction(Interaction):
    """Glauber flips of fully connected Ising spins.

    A spin flips at the rate `1 / (1 + exp(2 s h / T))`. The local field is `h = J (sum_{j != i} s_j) / N + h_ext` of
    the Curie-Weiss energy `-(J / N) sum_{i<j} s_i s_j`, or `h = J sum_j C_ij s_j + h_ext` with a symmetric coupling
    matrix `C` of zero diagonal. The rate satisfies detailed balance with the Boltzmann distribution at the temperature
    `T`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the spins.

        J:
            The scale of the couplings.

        h:
            The external field.

        temperature:
            The temperature.

        couplings:
            The coupling matrix `C`, one row and one column per spin, or `None` for the uniform couplings `1 / N`.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import GlauberFlipInteraction
        >>> GlauberFlipInteraction('flips', target='spins').temperature
        0.5
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        J: float = 1.0,
        h: float = 0.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 0.5,
        couplings: npt.ArrayLike | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.J = J
        self.h = h
        self.temperature = temperature
        self.couplings = couplings

    def _get_field(self, s: SimpleNamespace) -> Expression:
        """Return the local field of a spin, without its own contribution."""
        spin = s.target.spin
        if self.couplings is None:
            return s.J * (reduction(spin, kind='mean') - spin / reduction(1, kind='count')) + s.h
        return s.J * reduction(spin, weights=np.asarray(self.couplings, dtype=float)) + s.h

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flips of up spins and of down spins at the Glauber rate.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        spin = context.target.spin
        rate = 1 / (1 + exp(2 * spin * self._get_field(context) / context.temperature))
        self.laws_ = [JumpLaw(where(spin > 0, rate, 0), {spin: -2}), JumpLaw(where(spin < 0, rate, 0), {spin: 2})]


def _get_magnetization() -> Observable:
    """Return the observable of the mean spin of the group `spins`."""
    return Observable('magnetization', group='spins', variable='spin')


class CurieWeissSystem(BaseSystem):
    """The fully connected Ising system with Glauber dynamics.

    The system orders below the critical temperature `T_c = J`.

    The energy is `-(J / N) sum_{i<j} s_i s_j - h sum_i s_i`. In the large system limit the magnetization `m` solves `m
    = tanh((J m + h) / T)`, which has a nonzero root below `T_c` when `h = 0`. One unit of time is one attempted flip
    per spin. The spins are drawn in a row, which orders the drawing only. The system has the spins `spins.spin` and the
    observable `magnetization`.

    `simulate()` runs to time 30 in frames 1 apart by default.

    Args:
        n_spins:
            The number of spins.

        temperature:
            The temperature, which can change during a run.

        J:
            The coupling.

        h:
            The external field.

        initial:
            `'random'` for random spins or `'up'` for all spins up.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the random initial spins.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Bertin 2021
        - Glauber 1963

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import CurieWeissSystem
        >>> trajectory = CurieWeissSystem(n_spins=10, random_state=0).prepare().simulate(horizon=[0.0, 1.0, 2.0])
        >>> trajectory.get_values('spins.spin').shape
        (3, 10)
    """

    _horizon = np.arange(31.0)

    _topics = ('mean field', 'phase transition', 'spins', 'jump process')

    @staticmethod
    def _get_initial_spins(n_spins: int, initial: str, random_state: int | np.random.Generator | None) -> Array:
        """Return all spins up, or random spins, for `initial` set to `'up'` or `'random'`."""
        if initial == 'up':
            return np.ones(n_spins)
        return check_random_state(random_state).choice([-1.0, 1.0], size=n_spins).astype(np.float64)

    def __init__(
        self,
        *,
        n_spins: int = 500,
        temperature: float = 0.5,
        J: float = 1.0,
        h: float = 0.0,
        initial: str = 'random',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (_get_magnetization(),),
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
        self.n_spins = n_spins
        self.temperature = temperature
        self.J = J
        self.h = h
        self.initial = initial

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The initial spins are neither `'up'` nor `'random'`, named in the message.
        """
        super()._check()
        if self.initial not in INITIALS:
            error_msg = f'The initial of {self._get_owner()} is {self.initial!r}. Use one of {", ".join(INITIALS)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the spins and their Glauber flips."""
        spins = CurieWeissSystem._get_initial_spins(self.n_spins, self.initial, self.random_state)
        return System(
            self.label,
            elements=[FullyConnectedSpinElement('spins', spin=spins, space=LatticeSpace(self.n_spins))],
            interactions=[
                GlauberFlipInteraction('flips', target='spins', J=self.J, h=self.h, temperature=self.temperature),
            ],
        )


class SherringtonKirkpatrickSystem(BaseSystem):
    """The Sherrington-Kirkpatrick spin glass with Glauber dynamics.

    The glass freezes below the temperature `T_c = J`.

    The energy is `-sum_{i<j} J_ij s_i s_j - h sum_i s_i` with quenched Gaussian couplings `J_ij` of mean 0 and variance
    `J^2 / N`, drawn once. Above `T_c` the energy per spin is `-J^2 / (2 T)`, and below it the spins freeze in random
    directions, with no magnetization. The spins are drawn in a row, which orders the drawing only. The system has the
    spins `spins.spin`, the coupling matrix of unit scale in the interaction `flips`, and the observable
    `magnetization`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_spins:
            The number of spins.

        temperature:
            The temperature, which can change during a run.

        J:
            The standard deviation of the couplings times the square root of the number of spins.

        h:
            The external field.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the couplings and of the random initial spins.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Sherrington and Kirkpatrick 1975
        - Bertin 2021
        - Mezard, Parisi, and Virasoro 1987

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import SherringtonKirkpatrickSystem
        >>> couplings = SherringtonKirkpatrickSystem(n_spins=10).prepare().system_.interactions[0].couplings
        >>> bool((couplings == couplings.T).all()), float(couplings.trace())
        (True, 0.0)
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('spin glass', 'disorder', 'mean field', 'spins', 'jump process')

    def __init__(
        self,
        *,
        n_spins: int = 200,
        temperature: float = 0.5,
        J: float = 1.0,
        h: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (_get_magnetization(),),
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
        self.n_spins = n_spins
        self.temperature = temperature
        self.J = J
        self.h = h

    def _build_system(self) -> System:
        """Return the spins and their Glauber flips on quenched Gaussian couplings."""
        rng = check_random_state(self.random_state)
        upper = np.triu(rng.normal(0.0, 1.0 / np.sqrt(self.n_spins), (self.n_spins, self.n_spins)), 1)
        spins = CurieWeissSystem._get_initial_spins(self.n_spins, 'random', rng)
        flips = GlauberFlipInteraction(
            'flips',
            target='spins',
            J=self.J,
            h=self.h,
            temperature=self.temperature,
            couplings=upper + upper.T,
        )
        return System(
            self.label,
            elements=[FullyConnectedSpinElement('spins', spin=spins, space=LatticeSpace(self.n_spins))],
            interactions=[flips],
        )
