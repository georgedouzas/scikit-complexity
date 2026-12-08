"""Amplitude death.

The coupling of globally coupled limit-cycle oscillators restabilizes their common fixed point.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet
from scipy import stats

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.oscillators import StuartLandauInteraction

QUANTILE_GRID_SIZE = 20001
DISTRIBUTIONS = ('lorentzian', 'quartic')


class GlobalCouplingInteraction(Interaction):
    """Diffusive coupling of one state of every member to the mean of the group.

    The coupling is `x_i' += K (mean_j x_j - x_i)`.

    The mean runs over every member, the member itself included, as for oscillators that share one medium, such as
    cells that exchange a chemical or lasers that share a cavity.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group.

        state:
            The name of the coupled state.

        K:
            The coupling strength.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import GlobalCouplingInteraction
        >>> GlobalCouplingInteraction('coupling', target='oscillators', state='y').state
        'y'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        K: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.K = K

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull of the state of every member towards the mean of the group.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, other = getattr(context.target, self.state), getattr(context.target.other, self.state)
        self.laws_ = [RateLaw(x.diff(context.t), reduction(context.K * (other - x)) / reduction(1, kind='count'))]


def _get_amplitude(member: SimpleNamespace) -> Expression:
    """Return the amplitude `|z|` of an oscillator."""
    return sqrt(member.x**2 + member.y**2)


def _get_order(s: SimpleNamespace) -> Expression:
    """Return the modulus of the mean field `X + iY`."""
    return sqrt(s.X**2 + s.Y**2)


class OscillatorDeathSystem(BaseSystem):
    """Globally coupled Stuart-Landau oscillators.

    Their oscillations all die for strong coupling and spread.

    Oscillator `j` follows `z_j' = (1 + iω_j) z_j - |z_j|² z_j + (K / N) Σ_k (z_k - z_j)` for `z_j = x_j + i y_j`. Alone
    it settles on the unit circle. The frequencies are the midpoint quantiles of a density of width `ω0`, the Lorentzian
    `ω0 / (π (ω² + ω0²))` or the quartic `g0 / (ω⁴ + ω0⁴)`. For many oscillators, the common fixed point `z = 0` is
    stable for `K > 1` and `ω0` above a critical width, 1 for the Lorentzian and `(1 + √(2K - 1)) / √2` for the quartic
    density, and every amplitude then decays to zero. For the Lorentzian, the slowest perturbation decays at the rate
    `ω0 - 1`. The system has the states `oscillators.x` and `oscillators.y` and the observables `amplitude`, the mean
    amplitude, `X` and `Y`, the mean field, and `order`, its modulus.

    `simulate()` runs to time 20 in frames 0.2 apart by default.

    Args:
        n_oscillators:
            The number of oscillators.

        K:
            The coupling strength.

        width:
            The width `ω0` of the density of frequencies.

        distribution:
            The density of frequencies, `'lorentzian'` or `'quartic'`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial phases.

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

    Raises:
        ValidationError:
            The distribution is neither `'lorentzian'` nor `'quartic'`.

    References:
        - Ermentrout 1990
        - Mirollo and Strogatz 1990
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.physics.synchronization import OscillatorDeathSystem
        >>> OscillatorDeathSystem(n_oscillators=4, distribution='quartic').prepare().system_.elements[0].n_members
        4
    """

    _horizon = np.arange(101) * 0.2

    _topics = ('synchronization', 'oscillators', 'amplitude death', 'mean field', 'ode')

    @staticmethod
    def _get_quartic_cumulative(t: np.ndarray) -> np.ndarray:
        """Return the cumulative distribution of a quartic density.

        The density is proportional to `1 / (t⁴ + 1)`.
        """
        root = math.sqrt(2)
        antiderivative = np.log((t**2 + root * t + 1) / (t**2 - root * t + 1)) + 2 * (
            np.arctan(root * t + 1) + np.arctan(root * t - 1)
        )
        return 1 / 2 + antiderivative / (4 * math.pi)

    @staticmethod
    def _spread_on_circle(size: int, random_state: int | np.random.Generator | None) -> tuple[np.ndarray, np.ndarray]:
        """Return points of the unit circle at phases drawn uniformly."""
        phases = check_random_state(random_state).uniform(0, 2 * math.pi, size)
        return np.cos(phases), np.sin(phases)

    def __init__(
        self,
        *,
        n_oscillators: int = 100,
        K: float = 3.0,
        width: float = 1.5,
        distribution: str = 'lorentzian',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('amplitude', _get_amplitude, group='oscillators'),
            Observable('X', group='oscillators', variable='x'),
            Observable('Y', group='oscillators', variable='y'),
            Observable('order', _get_order),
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
        self.n_oscillators = n_oscillators
        self.K = K
        self.width = width
        self.distribution = distribution

    @staticmethod
    def _get_frequency_quantiles(size: int, width: float, distribution: str) -> np.ndarray:
        """Return the midpoint quantiles of a density of frequencies of a given width.

        The density is Lorentzian or quartic.
        """
        levels = (np.arange(size) + 1 / 2) / size
        if distribution == 'lorentzian':
            return width * stats.cauchy.ppf(levels)
        grid = np.tan(np.linspace(-math.pi / 2, math.pi / 2, QUANTILE_GRID_SIZE)[1:-1])
        return width * np.interp(levels, OscillatorDeathSystem._get_quartic_cumulative(grid), grid)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The distribution is neither `'lorentzian'` nor `'quartic'`, named in the message.
        """
        super()._check()
        if self.distribution not in DISTRIBUTIONS:
            error_msg = (
                f'The distribution of {self._get_owner()} is {self.distribution!r}. Use one of '
                f'{", ".join(DISTRIBUTIONS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of globally coupled Stuart-Landau oscillators."""
        omegas = self._get_frequency_quantiles(self.n_oscillators, self.width, self.distribution)
        x, y = OscillatorDeathSystem._spread_on_circle(self.n_oscillators, self.random_state)
        values = {'x': x, 'y': y}
        return System(
            self.label,
            elements=[Element('oscillators', values=values, n_members=self.n_oscillators)],
            interactions=[
                StuartLandauInteraction('flow', target='oscillators', omega=omegas),
                *[
                    GlobalCouplingInteraction(f'coupling_{state}', target='oscillators', state=state, K=self.K)
                    for state in 'xy'
                ],
            ],
        )


def _get_time_scale_deviation_x(member: SimpleNamespace) -> Expression:
    """Return the time scale deviation from its mean 1 times the first variable."""
    return (member.flow.tau - 1) * member.x


def _get_time_scale_deviation_y(member: SimpleNamespace) -> Expression:
    """Return the time scale deviation from its mean 1 times the second variable."""
    return (member.flow.tau - 1) * member.y


class HeterogeneousGlobalCouplingSystem(BaseSystem):
    """Globally coupled oscillators with heterogeneous time scales.

    The coupling restabilizes their fixed point.

    System `j` follows `x_j' = τ_j g(x_j, y_j) + k (X - x_j)` and `y_j' = τ_j h(x_j, y_j) + k (Y - y_j)`, where `X` and
    `Y` are the population means and `g + ih = (beta + i gamma) z - |z|² z` is the Hopf normal form of `z = x + iy`. Its
    fixed point 0 is an unstable focus with eigenvalues `beta ± i gamma`. The time scales `τ_j` are spread evenly over
    `[1 - heterogeneity, 1 + heterogeneity]`, with mean 1 and variance `sigma²`. The order parameters `X`, `Y`, `V = <δτ
    δx>`, and `W = <δτ δy>` close on four equations. The global fixed point is stable when their eigenvalues `nu - k / 2
    ± √(k² / 4 + sigma² nu²)`, for `nu = beta ± i gamma`, have negative real parts, which holds roughly for `2 beta (1 +
    sigma) < k < (gamma² - beta²) sigma² / beta`. The system has the states `systems.x` and `systems.y` and the
    observables `amplitude`, the mean amplitude, and the order parameters `X`, `Y`, `V`, and `W`.

    `simulate()` runs to time 40 in frames 0.2 apart by default.

    Args:
        n_systems:
            The number of coupled systems.

        k:
            The coupling constant.

        beta:
            The growth rate `β` of the unstable focus.

        gamma:
            The rotation rate `gamma` of the unstable focus.

        heterogeneity:
            The half width of the interval of time scales, below 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial phases.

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
        - De Monte, d'Ovidio, and Mosekilde 2003
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.physics.synchronization import HeterogeneousGlobalCouplingSystem
        >>> HeterogeneousGlobalCouplingSystem(n_systems=4).prepare().system_.interactions[0].tau
        array([0.4, 0.8, 1.2, 1.6])
    """

    _horizon = np.arange(201) * 0.2

    _topics = ('synchronization', 'oscillators', 'amplitude death', 'mean field', 'heterogeneity', 'ode')

    def __init__(
        self,
        *,
        n_systems: int = 100,
        k: float = 2.0,
        beta: float = 0.1,
        gamma: float = 2.0,
        heterogeneity: float = 0.8,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('amplitude', _get_amplitude, group='systems'),
            Observable('X', group='systems', variable='x'),
            Observable('Y', group='systems', variable='y'),
            Observable('V', _get_time_scale_deviation_x, group='systems'),
            Observable('W', _get_time_scale_deviation_y, group='systems'),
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
        self.n_systems = n_systems
        self.k = k
        self.beta = beta
        self.gamma = gamma
        self.heterogeneity = heterogeneity

    def _build_system(self) -> System:
        """Return the system of globally coupled oscillators with heterogeneous time scales."""
        taus = 1 + self.heterogeneity * (2 * (np.arange(self.n_systems) + 1 / 2) / self.n_systems - 1)
        x, y = OscillatorDeathSystem._spread_on_circle(self.n_systems, self.random_state)
        radius = math.sqrt(abs(self.beta))
        values = {'x': radius * x, 'y': radius * y}
        return System(
            self.label,
            elements=[Element('systems', values=values, n_members=self.n_systems)],
            interactions=[
                StuartLandauInteraction('flow', target='systems', mu=self.beta, omega=self.gamma, tau=taus),
                *[
                    GlobalCouplingInteraction(f'coupling_{state}', target='systems', state=state, K=self.k)
                    for state in 'xy'
                ],
            ],
        )
