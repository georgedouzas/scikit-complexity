"""Macroeconomics systems: linear choices of agents that herd.

They herd on the past choices of the agents they are linked to.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state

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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import HerdingAgentElement
        >>> HerdingAgentElement('agents', c=[1.0, 2.0, 3.0], n_members=3).n_members
        3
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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import HerdingInteraction
        >>> HerdingInteraction('herding', target='agents', weights=((0.0, 0.5), (0.5, 0.0))).weights
        ((0.0, 0.5), (0.5, 0.0))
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

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import NetworkHerdingSystem
        >>> NetworkHerdingSystem(theta=[[0.0, 0.5], [0.5, 0.0]], x=[1.0, 1.0]).prepare().system_.elements[0].n_members
        2
    """

    _horizon = 50.0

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
