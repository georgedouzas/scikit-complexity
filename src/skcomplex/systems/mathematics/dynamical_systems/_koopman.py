"""Koopman embeddings.

A finite set of observables makes a quadratic flow with a slow manifold linear.
"""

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


class KoopmanSlowManifoldInteraction(Interaction):
    """The laws of the quadratic flow `x1' = mu x1`, `x2' = lam (x2 - x1^2)`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x1` and `x2` the flow moves.

        mu:
            The slow eigenvalue.

        lam:
            The fast eigenvalue.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import KoopmanSlowManifoldInteraction
        >>> KoopmanSlowManifoldInteraction('koopman_slow_manifold', target='flow', mu=0.5).mu
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'flow',
        mu: float = -0.05,
        lam: float = -1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.lam = lam

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x1, x2 = context.target.x1, context.target.x2
        mu, lam = context.mu, context.lam
        self.laws_: list[BaseLaw] = [
            RateLaw(x1, mu * x1),
            RateLaw(x2, lam * (x2 - x1**2)),
        ]


class KoopmanSlowManifoldSystem(BaseSystem):
    """The quadratic flow `x1' = mu x1`, `x2' = lam (x2 - x1^2)`.

    The flow has a slow manifold and a linear embedding.

    For `lam < mu < 0` the fast direction contracts onto the slow manifold `x2 = x1^2`, and the state then slides along
    it to the origin. With the observable `x1^2`, the coordinates `(x1, x2, x1^2)` span a Koopman-invariant subspace in
    which the flow is linear, with the eigenvalues `mu`, `lam`, and `2 mu`. The Koopman eigenfunctions `phi_mu = x1` and
    `phi_lam = x2 - b x1^2` with `b = lam / (lam - 2 mu)` decay exactly as `exp(mu t)` and `exp(lam t)`, so trajectories
    follow the parabolas `x2 = b x1^2 + C |x1|^(lam / mu)`. The system has the states `flow.x1` and `flow.x2`.

    `simulate()` runs to time 40 in frames 0.1 apart by default.

    Args:
        x1:
            The initial slow coordinate.

        x2:
            The initial fast coordinate.

        mu:
            The slow eigenvalue.

        lam:
            The fast eigenvalue.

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
        - Brunton, Budišić, Kaiser, and Kutz 2022
        - Tu et al. 2014
        - Brunton et al. 2016

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import KoopmanSlowManifoldSystem
        >>> KoopmanSlowManifoldSystem(lam=-2.0).prepare().system_.interactions[0].lam
        -2.0
    """

    _horizon = np.arange(401) * 0.1

    _topics = ('Koopman operator', 'slow manifold', 'eigenfunctions', 'ode')

    def __init__(
        self,
        *,
        x1: float = 1.0,
        x2: float = -1.0,
        mu: float = -0.05,
        lam: float = -1.0,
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
        self.x1 = x1
        self.x2 = x2
        self.mu = mu
        self.lam = lam

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('flow', values={'x1': self.x1, 'x2': self.x2})],
            interactions=[
                KoopmanSlowManifoldInteraction('koopman_slow_manifold', target='flow', mu=self.mu, lam=self.lam),
            ],
        )
