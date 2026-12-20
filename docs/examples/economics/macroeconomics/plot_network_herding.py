"""
# Linear network herding

Every agent's choice, such as its consumption, is a weighted sum of the choices of the agents it listens to in the
previous period plus a response to its own characteristic. Aggregating the choices gives a mean that depends on the
out-degrees of the network, so direct interaction makes the aggregate persistent.
"""

# %%
# Fifty agents on a random directed network whose weights add up to 0.5 for every agent receive shocks of standard
# deviation 0.1 on lognormal characteristics, for 50 periods. The default blueprint shows the mean choice.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw, reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

OBSERVABLES = (Observable('mean_choice', group='agents', variable='c', kind='mean'),)


class HerdingAgentElement(Element):
    """Agent whose choice `c` is a weighted sum of the past choices of others.

    It adds its individual characteristic, which the herding holds.

    Args:
        label:
            The label of the agent or group.

        c:
            The choice of the agent, such as its consumption.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        c: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.c = c


class HerdingInteraction(Interaction):
    """Herding of agents on the past choices of the agents they are linked to.

    The next choice of agent `i` is `c_i = sum_j theta_ij c_j + gamma (x_i + sigma eps_i)`, the past choices of the
    others weighted by the links `theta`, plus `gamma` times its individual characteristic shocked by a standard normal
    `eps_i`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        weights:
            The weight `theta_ij` of the link from agent `i` to agent `j`, one row per agent.

        gamma:
            The weight `gamma` of the individual characteristic in the choice.

        sigma:
            The standard deviation of the shocks of the individual characteristic.

        x:
            The mean of the individual characteristic of every agent.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        weights: tuple[tuple[float, ...], ...] = (),
        gamma: float = 1.0,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        x: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.weights = weights
        self.gamma = gamma
        self.sigma = sigma
        self.x = x

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the choice of every agent as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names, with the characteristic `x` of the agent.
        """
        super()._prepare(context)
        agent = context.target
        herding = reduction(agent.other.c, over=agent.other, weights=np.asarray(self.weights, dtype=float))
        choice = herding + context.gamma * (context.x + context.sigma * draw('shock', 'norm', loc=0, scale=1))
        self.laws_: list[BaseLaw] = [UpdateLaw(agent.c, choice)]


class NetworkHerdingSystem(BaseSystem):
    """Agents whose linear choices herd on the past choices of linked agents.

    They herd on the agents they are linked to. The choice of agent `i` is `c_it = sum_j theta_ij c_j,t-1 + gamma x_it`,
    so the choices follow `c_t = Theta c_t-1 + gamma x_t` on the weighted network `Theta`, without self-links, Eqs. 1.10
    and 1.11 of Caiani et al. (2016, Section 1.1.6). The individual characteristic is `x_it = x_i + sigma eps_it`, with
    a standard normal shock `eps_it`. The mean choice follows `c_t = (1/N) sum_i d_i c_i,t-1 + gamma x_t` (Eq. 1.12),
    where the out-degree `d_i` of agent `i`, the sum of column `i` of `Theta`, measures how much its choice moves the
    others, so the persistence of the aggregate depends on the out-degrees and on how they correlate with the choices.
    Without shocks the choices settle at `(I - Theta)^-1 gamma x` when the spectral radius of `Theta` is below 1.

    The system has the group `agents` of the choices `agents.c` and the herding `herding`, which holds the mean
    characteristic `herding.x` of every agent. The observable of the system is the mean choice `mean_choice`.

    Args:
        theta:
            The weights, `theta[i][j]` the weight of the past choice of `j` in the choice of `i`, or `None` for a random
            network of `n_agents` agents.

        x:
            The means of the individual characteristics, or `None` for standard lognormal draws.

        gamma:
            The weight of the individual characteristic.

        sigma:
            The standard deviation of the shocks of the individual characteristics.

        n_agents:
            The number of agents of a random network.

        density:
            The probability of a link from one agent to another in a random network.

        herding:
            The sum of the weights of every agent with links in a random network, below 1 for stable choices.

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
        - Caiani et al. 2016 §1.1.6
    """

    _draws = True

    _topics = ('herding', 'network', 'aggregation', 'agents', 'linear map')

    def __init__(
        self,
        *,
        theta: Sequence[Sequence[float]] | None = None,
        x: Sequence[float] | None = None,
        gamma: float = 1.0,
        sigma: float = 0.1,
        n_agents: int = 50,
        density: float = 0.1,
        herding: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.theta = theta
        self.x = x
        self.gamma = gamma
        self.sigma = sigma
        self.n_agents = n_agents
        self.density = density
        self.herding = herding

    @staticmethod
    def _get_random_links(n_agents: int, density: float, herding: float, rng: np.random.Generator) -> Array:
        """Return random directed weights with no self-links.

        Every row sums to `herding`.
        """
        links = (rng.random((n_agents, n_agents)) < density) * rng.random((n_agents, n_agents))
        np.fill_diagonal(links, 0.0)
        rows = links.sum(axis=1, keepdims=True)
        return np.divide(herding * links, rows, out=np.zeros_like(links), where=rows > 0)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        weights = (
            self._get_random_links(self.n_agents, self.density, self.herding, rng)
            if self.theta is None
            else np.asarray(self.theta, dtype=float)
        )
        size = len(weights)
        means = rng.lognormal(0.0, 1.0, size) if self.x is None else np.asarray(self.x, dtype=float)
        agents = HerdingAgentElement('agents', c=self.gamma * means, n_members=size)
        herding_map = HerdingInteraction(
            'herding',
            target='agents',
            weights=tuple(map(tuple, weights.tolist())),
            gamma=self.gamma,
            sigma=self.sigma,
            x=means,
        )

        return System(self.label, elements=[agents], interactions=[herding_map])


SYSTEM = 'network_herding'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = NetworkHerdingSystem(random_state=0).prepare().simulate(horizon=50, observers=[observer])

# %%
# Persistence and herding
# -----------------------
# With shocks of unit size, the autocorrelation of the mean choice should grow with the strength of the links, since
# Eq. 1.12 carries a share of last period's choices into the present through the out-degrees.

strengths = [0.0, 0.2, 0.4, 0.6, 0.8]
correlations = []
for herding in strengths:
    mean = (
        NetworkHerdingSystem(sigma=1.0, herding=herding, density=0.3, random_state=0)
        .prepare()
        .simulate(horizon=2000)
        .get_values(
            'mean_choice',
        )[100:]
    )
    correlations.append(np.corrcoef(mean[:-1], mean[1:])[0, 1])
fig, (paths, persistence) = plt.subplots(1, 2, figsize=(10, 4))
paths.plot(trajectory.times, trajectory.get_values('agents.c')[:, :10], lw=0.8)
paths.plot(trajectory.times, trajectory.get_values('mean_choice'), 'k', lw=2, label='mean')
paths.set_xlabel('period')
paths.set_ylabel('choice c')
paths.set_title('Choices of ten agents and the mean')
paths.legend()
persistence.plot(strengths, correlations, 'o-')
persistence.set_xlabel('sum of the weights of an agent')
persistence.set_ylabel('lag-1 autocorrelation of the mean choice')
persistence.set_title('Herding makes the aggregate persistent')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. The mean choice aggregates through the out-degrees to the fixed point
# `(I - Theta)^-1 gamma x` without shocks, it persists more with stronger links, and the fixed point scales with
# `gamma`.

check_system(NetworkHerdingSystem(random_state=0))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


observables = NetworkHerdingSystem(random_state=0).prepare().observables_
composite = NetworkHerdingSystem(sigma=0.0, random_state=0).prepare().system_
theta = np.asarray(composite.interactions[0].weights)
x = np.asarray(composite.get_params()['herding__x'], dtype=float)
trajectory = _run(composite, 40, observables=observables)
choices = trajectory.get_values('agents.c')
degrees = theta.sum(axis=0)
np.testing.assert_allclose(
    trajectory.get_values('mean_choice')[1:],
    choices[:-1] @ degrees / len(x) + np.mean(x),
    rtol=1e-6,
    atol=1e-12,
)
np.testing.assert_allclose(choices[-1], np.linalg.solve(np.eye(len(x)) - theta, x), rtol=1e-6)


def _persistence(herding):
    """Return the autocorrelation of the mean choice of a shocked economy."""
    system = NetworkHerdingSystem(sigma=1.0, herding=herding, density=0.3, random_state=0).prepare().system_
    mean = _run(system, 2000, observables=observables).get_values('mean_choice')
    return np.corrcoef(mean[100:-1], mean[101:])[0, 1]


assert _persistence(0.8) > _persistence(0.0) + 0.5

composite = NetworkHerdingSystem(sigma=0.0, random_state=0).prepare().system_
assert composite.get_params()['herding__gamma'] == 1.0
theta, x = np.asarray(composite.interactions[0].weights), np.asarray(composite.get_params()['herding__x'], dtype=float)
choices = _run(composite.set_params(herding__gamma=2.0), 40).get_values('agents.c')
np.testing.assert_allclose(choices[-1], np.linalg.solve(np.eye(len(x)) - theta, 2.0 * x), rtol=1e-6)
