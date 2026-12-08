"""Driven flows.

The control parameter of a Rössler flow follows an Ornstein-Uhlenbeck process.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.flows._rossler import RosslerInteraction

OU_DRIVEN_ROSSLER_SOLVER = SDESolver(dt=0.01)


class OUDriveInteraction(Interaction):
    """The drive of a flow by a control `eta` that follows an Ornstein-Uhlenbeck process.

    The control adds to the rate of `y` and follows `eta' = (-eta + rho xi) / tau` with white noise `xi`, so it relaxes
    to 0 over the correlation time `tau`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose coordinate `y` the control drives and that holds the control `eta`.

        tau:
            The correlation time of the control.

        rho:
            The amplitude of the noise of the control.

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import OUDriveInteraction
        >>> OUDriveInteraction('control', target='rossler', tau=10.0).tau
        10.0
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(self, label: str, *, target: Role = 'rossler', tau: float = 50.0, rho: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.tau = tau
        self.rho = rho

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive of `y` and the rate and noise of the control as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        y, eta = context.target.y, context.target.eta
        self.laws_: list[BaseLaw] = [
            RateLaw(y, eta),
            RateLaw(eta, -eta / context.tau),
            NoiseLaw(eta, context.rho / context.tau),
        ]


class OUDrivenRosslerSystem(BaseSystem):
    """The Rössler flow driven through its bifurcations.

    A slow Ornstein-Uhlenbeck control parameter drives the flow.

    The flow is `x' = -y - z`, `y' = x + a y + eta`, `z' = b + z (x - c)`, Eq. 13 of Cestnik and Martens, and the
    control follows `eta' = (-eta + rho xi) / tau` with white noise `xi`. The control is an Ornstein-Uhlenbeck process
    with the correlation time `tau` and the stationary variance `rho^2 / (2 tau)`. A control that varies slowly against
    the period of the flow sweeps it through the period doublings and chaotic bands of its bifurcation diagram. The
    system has the states `rossler.x`, `rossler.y`, `rossler.z`, and the control `rossler.eta`.

    `simulate()` runs to time 500 in frames 0.1 apart by default.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate.

        a:
            The feedback of the second coordinate on itself.

        b:
            The constant drive of the third coordinate.

        c:
            The threshold of the third coordinate's growth.

        tau:
            The correlation time of the control.

        rho:
            The amplitude of the noise of the control.

        eta:
            The initial control.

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
            The solver of the problem, by default the one tuned for the system, or `'auto'` for the one the system
            chooses.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Cestnik and Martens 2025
        - Rössler 1976
        - Uhlenbeck and Ornstein 1930

    Examples:
        >>> from skcomplex.systems.mathematics.dynamical_systems import OUDrivenRosslerSystem
        >>> OUDrivenRosslerSystem(tau=10.0).prepare().system_.interactions[1].tau
        10.0
    """

    _horizon = np.arange(5001) * 0.1

    _topics = ('Rössler', 'Ornstein-Uhlenbeck', 'sde', 'bifurcation diagram', 'chaos', 'nonstationary')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
        a: float = 0.2,
        b: float = 0.4,
        c: float = 5.743,
        tau: float = 50.0,
        rho: float = 0.5,
        eta: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = OU_DRIVEN_ROSSLER_SOLVER,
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
        self.z = z
        self.a = a
        self.b = b
        self.c = c
        self.tau = tau
        self.rho = rho
        self.eta = eta

    def _build_system(self) -> System:
        """Return the system of the flow and its drive."""
        return System(
            self.label,
            elements=[Element('rossler', values={'x': self.x, 'y': self.y, 'z': self.z, 'eta': self.eta})],
            interactions=[
                RosslerInteraction('flow', target='rossler', a=self.a, b=self.b, c=self.c),
                OUDriveInteraction('control', target='rossler', tau=self.tau, rho=self.rho),
            ],
        )
