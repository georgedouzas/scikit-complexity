"""
# Birth-death process and M/M/1 queue

The lengths of three independent queues at half load jump up by one at every arrival and down by one at every
departure, and spend about half of the time empty and rarely grow beyond a few customers.
"""

# %%
# The example builds `BirthDeathQueueSystem` with three queues of arrival rate 0.5 and service rate 1, so of load
# `rho = 0.5`, and simulates it for 60 time units with the Gillespie algorithm. The observer saves every frame with the
# default blueprint, whose primary view holds the three queue lengths.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, JumpLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class QueueElement(Element):
    """Queues at desks, each holding the number `n` of customers waiting.

    Args:
        label:
            The label of the queues.

        n:
            The initial number of customers, one per queue or shared.

        n_members:
            The number of queues, or `None` for one.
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
        self.laws_: list[BaseTerm] = [
            DynamicLaw(jumps={'jump': {'frequency': context.arrival_rate, 'change': {n: 1}}}),
            DynamicLaw(jumps={'jump': {'frequency': where(n > 0, context.service_rate, 0), 'change': {n: -1}}}),
        ]


class BirthDeathQueueSystem(BaseSystem):
    """Independent M/M/1 queues.

    The queues are birth-death processes with constant arrival and service rates.

    Customers arrive as a Poisson process of rate `lambda` and are served one at a time in exponential times of rate
    `mu`. For the load `rho = lambda / mu < 1` the length of an unbounded queue reaches the stationary geometric
    distribution `(1 - rho) rho^n`, of mean `rho / (1 - rho)` and variance `rho / (1 - rho)^2`, and for `rho > 1` it
    grows without bound. The system has the lengths `queues.n`.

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
    """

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


SYSTEM = 'birth_death_queue'

system = BirthDeathQueueSystem(n_queues=3, arrival_rate=0.5, service_rate=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 0.2)

# %%
# Stationary distribution
# -----------------------
# Detailed balance between `n` and `n + 1` customers, `lambda p_n = mu p_{n + 1}`, gives the stationary geometric
# distribution `p_n = (1 - rho) rho^n` for the load `rho = lambda / mu < 1`, with the mean length `rho / (1 - rho)`.
# Frames at regular times sample the time average, so the share of frames with `n` customers in 200 queues over 2000
# time units, after a transient, should match `p_n` for every load, where at least 100 frames are counted, and the mean
# length should grow without bound as the load approaches 1.

loads = np.array([0.2, 0.4, 0.5, 0.6, 0.8])
occupations, means = {}, []
for rho in loads:
    queues = BirthDeathQueueSystem(n_queues=200, arrival_rate=rho).prepare().system_
    run = (
        queues.set_params(backend=NumbaBackend())
        .set_params(random_state=1)
        .prepare()
        .simulate(horizon=np.arange(4001) * 0.5)
    )
    lengths = run.get_values('queues.n')[200:]
    counts = np.bincount(lengths.astype(int).ravel(), minlength=12)[:12]
    occupations[rho] = np.where(counts >= 100, counts / lengths.size, np.nan)
    means.append(lengths.mean())

fig, (distribution, mean) = plt.subplots(1, 2, figsize=(10, 4))
customers = np.arange(12)
for rho in (0.2, 0.5, 0.8):
    (points,) = distribution.semilogy(customers, occupations[rho], 'o', label=f'rho = {rho}')
    distribution.semilogy(customers, (1 - rho) * rho**customers, color=points.get_color(), linestyle='--')
distribution.set_xlabel('number of customers n')
distribution.set_ylabel('share of time')
distribution.set_title('Geometric occupation (dashed: (1 - rho) rho^n)')
distribution.legend()
grid = np.linspace(0.05, 0.85, 100)
mean.plot(grid, grid / (1 - grid), color='black', label='rho / (1 - rho)')
mean.plot(loads, means, 'o', label='simulated')
mean.set_xlabel('load rho')
mean.set_ylabel('mean queue length')
mean.set_title('The queue grows as the load approaches 1')
mean.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and an M/M/1 queue holds its customers with the geometric
# stationary law.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(BirthDeathQueueSystem(n_queues=3, arrival_rate=0.5, service_rate=1.0, random_state=0))

# Check that an M/M/1 queue of load 1/2 occupies n customers a fraction `(1 - rho) rho^n` of the time.
rho = 0.5
system = BirthDeathQueueSystem(n_queues=200, arrival_rate=rho, service_rate=1.0).prepare().system_
trajectory = (
    system.set_params(backend=NumbaBackend()).set_params(random_state=0).prepare().simulate(horizon=_horizon(2000, 0.5))
)
lengths = trajectory.get_values('queues.n')[100:]
occupation = np.array([np.mean(lengths == n) for n in range(6)])
assert np.all(np.abs(occupation - (1 - rho) * rho ** np.arange(6)) < 0.01)
