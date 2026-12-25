"""Tipping types.

The module covers bifurcation-, noise-, and rate-induced tipping of a stochastic energy balance and a ramped fold.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw
from skcomplex.components.laws.utils import ramp
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

REAL_TOLERANCE = 1e-9


NONNEGATIVE = RealSet.closed_open(0, oo)


POSITIVE = RealSet.open(0, oo)


SDE_SOLVER = SDESolver(dt=0.01)


class RampedFoldElement(Element):
    """Element in the normal form of a fold whose control is ramped, its state `x`.

    Args:
        label:
            The label of the element.

        x:
            The initial state.
    """

    def __init__(self, label: str, *, x: float = -1.3247) -> None:
        super().__init__(label)
        self.x = x


class RampedFoldInteraction(Interaction):
    """Stochastic fold `dx = (a x^3 + b x + phi(t)) dt + sigma dW` whose control rises from `phi0` to `phi1`.

    For `a < 0 < b` the fold has two stable branches for `|phi| < phi_c = sqrt(-4 b^3 / (27 a))`, and the lower
    branch vanishes at `phi = phi_c`. The control rises at the rate `rate` and stays at `phi1` once it reaches it, so
    `phi1 = phi0` gives the constant control `phi0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element.

        a:
            The cubic coefficient, negative.

        b:
            The linear coefficient, positive.

        sigma:
            The amplitude of the noise.

        phi0:
            The initial control.

        phi1:
            The final control.

        rate:
            The rate at which the control rises, positive.
    """

    _law_classes = (NoiseLaw, RateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = -1.0,
        b: float = 1.0,
        sigma: Annotated[float, NONNEGATIVE] = 0.02,
        phi0: float = -1.0,
        phi1: float = 1.0,
        rate: Annotated[float, POSITIVE] = 0.004,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.sigma = sigma
        self.phi0 = phi0
        self.phi1 = phi1
        self.rate = rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fold with its ramped control and its noise.

        Args:
            context:
                The namespace of the element, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, t = context.target.x, context.t
        control = self.phi0 + ramp(t, 0.0, (self.phi1 - self.phi0) / self.rate, self.phi1 - self.phi0)
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=context.a * x**3 + context.b * x + control),
            DynamicLaw(target=x, noise=context.sigma),
        ]


class RampedStochasticFoldSystem(BaseSystem):
    """A stochastic fold whose control is ramped through a tipping point.

    The tipping point is that of its lower branch.

    The state follows `dx = (a x^3 + b x + phi(t)) dt + sigma dW` with `phi = phi0 + rate t` until it reaches `phi1`,
    Eq. 4 of Fang et al. with `phi = -1 + 0.004 t`. It starts on the lower branch, which vanishes at the static fold
    `phi_c = sqrt(-4 b^3 / (27 a))`, `2 / (3 sqrt(3))` for `a = -1` and `b = 1`. Near the fold, recovery slows down, so
    the variance and the lag-1 autocorrelation of the state rise. A ramp faster than the relaxation carries the control
    past `phi_c` before the state tips, by a lag that grows with the rate. The system has the state `system.x`, starting
    on the lower branch at `phi0`.

    Args:
        rate:
            The rate at which the control rises.

        sigma:
            The amplitude of the noise.

        a:
            The cubic coefficient, negative.

        b:
            The linear coefficient, positive.

        phi0:
            The initial control.

        phi1:
            The final control.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Fang, Wang, Kurths, and Fan 2025
        - Scheffer et al. 2009
    """

    _topics = ('tipping points', 'fold', 'ramp', 'sde', 'early warning signals', 'critical slowing down')

    @staticmethod
    def _lower_branch(a: float, b: float, phi: float) -> float:
        """Return the lowest real root of `a x^3 + b x + phi`.

        The root is the lower branch of the fold.
        """
        roots = np.roots([a, 0.0, b, phi])
        return float(min(root.real for root in roots if abs(root.imag) < REAL_TOLERANCE))

    def __init__(
        self,
        *,
        rate: float = 0.004,
        sigma: float = 0.02,
        a: float = -1.0,
        b: float = 1.0,
        phi0: float = -1.0,
        phi1: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.rate = rate
        self.sigma = sigma
        self.a = a
        self.b = b
        self.phi0 = phi0
        self.phi1 = phi1

    def _build_system(self) -> System:
        """Return the system of a stochastic fold ramped through the tipping point of its lower branch."""
        fold = RampedFoldElement('system', x=RampedStochasticFoldSystem._lower_branch(self.a, self.b, self.phi0))
        ramped = RampedFoldInteraction(
            'fold',
            target='system',
            a=self.a,
            b=self.b,
            sigma=self.sigma,
            phi0=self.phi0,
            phi1=self.phi1,
            rate=self.rate,
        )
        return System(self.label, elements=[fold], interactions=[ramped])
