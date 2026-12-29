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

from shared.physics.oscillators import StuartLandauInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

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
    """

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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, other = getattr(context.get_value(self.target), self.state), getattr(
            context.get_value(f'{self.target}.other'),
            self.state,
        )
        self.laws_ = [
            DynamicLaw(
                target=x.diff(context.get_value('time')),
                rate=reduction(context.get_value('K') * (other - x)) / reduction(1, kind='count'),
            ),
        ]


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
    """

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
        """Raise an error for a model constant the system cannot take.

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
            components=[
                Element('oscillators', states=values, constants={'n_members': self.n_oscillators}),
                StuartLandauInteraction('flow', target='oscillators', omega=omegas),
                *[
                    GlobalCouplingInteraction(f'coupling_{state}', target='oscillators', state=state, K=self.K)
                    for state in 'xy'
                ],
            ],
        )
