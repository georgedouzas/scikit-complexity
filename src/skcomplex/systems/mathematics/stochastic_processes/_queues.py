"""Queues.

Birth-death processes give the number of customers waiting at a desk.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, JumpLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class QueueElement(Element):
    """Queues at desks, each holding the number `n` of customers waiting.

    Args:
        label:
            The label of the queues.

        n:
            The initial number of customers, one per queue or shared.

        n_members:
            The number of queues, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import QueueElement
        >>> QueueElement('desk', n=3.0).n
        3.0
    """

    def __init__(self, label: str, *, n: Annotated[float, NN] = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.n = n


class ServiceInteraction(Interaction):
    """The arrivals and departures of an M/M/1 queue.

    Customers arrive at rate `arrival_rate` and leave at rate `service_rate` while the queue is not empty.

    Args:
        label:
            The label of the interaction.

        target:
            The queues whose customers arrive and leave.

        arrival_rate:
            The rate of arrivals.

        service_rate:
            The rate of departures from a queue that is not empty.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import ServiceInteraction
        >>> ServiceInteraction('service', target='queues', arrival_rate=0.8).arrival_rate
        0.8
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'queues',
        arrival_rate: float = 0.5,
        service_rate: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.arrival_rate = arrival_rate
        self.service_rate = service_rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the arrival and the departure of a customer as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        n = context.target.n
        self.laws_: list[BaseLaw] = [
            JumpLaw(context.arrival_rate, {n: 1}),
            JumpLaw(where(n > 0, context.service_rate, 0), {n: -1}),
        ]


class BirthDeathQueueSystem(BaseSystem):
    """Independent M/M/1 queues.

    The queues are birth-death processes with constant arrival and service rates.

    Customers arrive as a Poisson process of rate `lambda` and are served one at a time in exponential times of rate
    `mu`. For the load `rho = lambda / mu < 1` the length of an unbounded queue reaches the stationary geometric
    distribution `(1 - rho) rho^n`, of mean `rho / (1 - rho)` and variance `rho / (1 - rho)^2`, and for `rho > 1` it
    grows without bound. The system has the lengths `queues.n`.

    `simulate()` runs to time 200 in frames 0.5 apart by default.

    Args:
        n_queues:
            The number of independent queues.

        arrival_rate:
            The rate `lambda` of arrivals.

        service_rate:
            The rate `mu` of departures.

        n:
            The initial number of customers of every queue.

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
        - Bertin 2021
        - Kendall 1953
        - Feller 1968

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import BirthDeathQueueSystem
        >>> BirthDeathQueueSystem(n_queues=5).prepare().system_.elements[0].n_members
        5
    """

    _horizon = np.arange(401) * 0.5

    _topics = ('jump process', 'birth-death process', 'queueing')

    def __init__(
        self,
        *,
        n_queues: int = 100,
        arrival_rate: float = 0.5,
        service_rate: float = 1.0,
        n: float = 0.0,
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
        self.n_queues = n_queues
        self.arrival_rate = arrival_rate
        self.service_rate = service_rate
        self.n = n

    def _build_system(self) -> System:
        """Return the system of the queues and their service."""
        service = ServiceInteraction(
            'service',
            target='queues',
            arrival_rate=self.arrival_rate,
            service_rate=self.service_rate,
        )
        return System(
            self.label,
            elements=[QueueElement('queues', n=self.n, n_members=self.n_queues)],
            interactions=[service],
        )
