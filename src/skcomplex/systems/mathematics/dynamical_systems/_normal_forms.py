"""Dynamical systems of the normal forms of bifurcations."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class SaddleNodeFormInteraction(Interaction):
    """The laws of the saddle-node normal form `x' = μ - x²`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` the flow moves.

        mu:
            The bifurcation parameter.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import SaddleNodeFormInteraction
        >>> SaddleNodeFormInteraction('saddle_node_form', target='form', mu=0.5).mu
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        mu: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        mu = context.mu
        self.laws_: list[BaseLaw] = [
            RateLaw(x, mu - x**2),
        ]


class SaddleNodeFormSystem(BaseSystem):
    """The saddle-node normal form `x' = μ - x²`.

    Its two equilibria `±√μ` meet and vanish at μ = 0.

    The system has the state `form.x`.

    `simulate()` runs to time 10 in frames 0.05 apart by default.

    Args:
        x:
            The initial value.

        mu:
            The bifurcation parameter.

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
        - Gros 2015
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import SaddleNodeFormSystem
        >>> SaddleNodeFormSystem(mu=0.5).prepare().system_.interactions[0].mu
        0.5
    """

    _horizon = np.arange(201) * 0.05

    _topics = ('bifurcation', 'normal form', 'ode')

    def __init__(
        self,
        *,
        x: float = 0.0,
        mu: float = 1.0,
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
        self.x = x
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x})],
            interactions=[SaddleNodeFormInteraction('saddle_node_form', target='form', mu=self.mu)],
        )


class HopfFormInteraction(Interaction):
    """The laws of the Hopf normal form.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the flow moves.

        mu:
            The bifurcation parameter.

        omega:
            The angular frequency.

        a:
            The cubic coefficient, the sign of the first Lyapunov coefficient.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import HopfFormInteraction
        >>> HopfFormInteraction('hopf_form', target='form', mu=0.5).mu
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        mu: float = 0.25,
        omega: float = 1.0,
        a: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.omega = omega
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        mu, omega, a = context.mu, context.omega, context.a
        self.laws_: list[BaseLaw] = [
            RateLaw(x, mu * x - omega * y + a * x * (x**2 + y**2)),
            RateLaw(y, omega * x + mu * y + a * y * (x**2 + y**2)),
        ]


class HopfFormSystem(BaseSystem):
    """The Hopf normal form.

    Its focus gives birth to a limit cycle of radius `√(-μ / a)` as μ crosses 0.

    `x' = μx - ωy + a x (x² + y²)` and `y' = ωx + μy + a y (x² + y²)`, supercritical for `a < 0`. The system has the
    states `form.x` and `form.y`.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        mu:
            The bifurcation parameter.

        omega:
            The angular frequency.

        a:
            The cubic coefficient, the sign of the first Lyapunov coefficient.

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
        - Gros 2015
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import HopfFormSystem
        >>> HopfFormSystem(mu=-0.1).prepare().system_.interactions[0].mu
        -0.1
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('bifurcation', 'normal form', 'ode', 'limit cycle')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        mu: float = 0.25,
        omega: float = 1.0,
        a: float = -1.0,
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
        self.x = x
        self.y = y
        self.mu = mu
        self.omega = omega
        self.a = a

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x, 'y': self.y})],
            interactions=[HopfFormInteraction('hopf_form', target='form', mu=self.mu, omega=self.omega, a=self.a)],
        )


class TakensBogdanovFormInteraction(Interaction):
    """The laws of the Takens-Bogdanov normal form `x' = y`, `y' = β1 + β2 x + x² + s x y`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x` and `y` the flow moves.

        beta1:
            The first unfolding parameter.

        beta2:
            The second unfolding parameter.

        sign:
            The sign `s` of the mixed term, `-1` or `1`.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import TakensBogdanovFormInteraction
        >>> TakensBogdanovFormInteraction('takens_bogdanov_form', target='form', beta1=0.5).beta1
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        beta1: float = 0.1,
        beta2: float = -1.0,
        sign: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta1 = beta1
        self.beta2 = beta2
        self.sign = sign

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        beta1, beta2, sign = context.beta1, context.beta2, context.sign
        self.laws_: list[BaseLaw] = [
            RateLaw(x, y),
            RateLaw(y, beta1 + beta2 * x + x**2 + sign * x * y),
        ]


class TakensBogdanovFormSystem(BaseSystem):
    """The Takens-Bogdanov normal form `x' = y`, `y' = β1 + β2 x + x² + s x y`.

    In this form a saddle-node meets a Hopf.

    The system has the states `form.x` and `form.y`.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        x:
            The initial position.

        y:
            The initial velocity.

        beta1:
            The first unfolding parameter.

        beta2:
            The second unfolding parameter.

        sign:
            The sign `s` of the mixed term, `-1` or `1`.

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
        - Gros 2015
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import TakensBogdanovFormSystem
        >>> TakensBogdanovFormSystem(beta1=0.0).prepare().system_.interactions[0].beta1
        0.0
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('bifurcation', 'normal form', 'ode', 'codimension two')

    def __init__(
        self,
        *,
        x: float = 0.2,
        y: float = 0.0,
        beta1: float = 0.1,
        beta2: float = -1.0,
        sign: float = -1.0,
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
        self.x = x
        self.y = y
        self.beta1 = beta1
        self.beta2 = beta2
        self.sign = sign

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x, 'y': self.y})],
            interactions=[
                TakensBogdanovFormInteraction(
                    'takens_bogdanov_form',
                    target='form',
                    beta1=self.beta1,
                    beta2=self.beta2,
                    sign=self.sign,
                ),
            ],
        )


class CuspFormInteraction(Interaction):
    """The laws of the cusp normal form `x' = β1 + β2 x - x³`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` the flow moves.

        beta1:
            The asymmetry.

        beta2:
            The splitting parameter.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import CuspFormInteraction
        >>> CuspFormInteraction('cusp_form', target='form', beta1=0.5).beta1
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        beta1: float = 0.0,
        beta2: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta1 = beta1
        self.beta2 = beta2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        beta1, beta2 = context.beta1, context.beta2
        self.laws_: list[BaseLaw] = [
            RateLaw(x, beta1 + beta2 * x - x**3),
        ]


class CuspFormSystem(BaseSystem):
    """The cusp normal form `x' = β1 + β2 x - x³`.

    The form is bistable inside the cusp `27 β1² < 4 β2³`.

    The system has the state `form.x`.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

    Args:
        x:
            The initial value.

        beta1:
            The asymmetry.

        beta2:
            The splitting parameter.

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
        - Gros 2015
        - Dilão 2023

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import CuspFormSystem
        >>> CuspFormSystem(beta1=0.2).prepare().system_.interactions[0].beta1
        0.2
    """

    _horizon = np.arange(201) * 0.1

    _topics = ('bifurcation', 'normal form', 'ode', 'bistability', 'hysteresis')

    def __init__(
        self,
        *,
        x: float = 0.5,
        beta1: float = 0.0,
        beta2: float = 1.0,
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
        self.x = x
        self.beta1 = beta1
        self.beta2 = beta2

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x})],
            interactions=[CuspFormInteraction('cusp_form', target='form', beta1=self.beta1, beta2=self.beta2)],
        )
