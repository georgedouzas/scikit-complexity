"""
# SK game

Reinforcement learners on a spin-glass landscape each choose an action of ±1 and earn the reward their couplings with
the others give it. At a low exploration temperature they lock into one of many frustrated but rewarding
configurations, and learning stops. The view shows the mean reward per agent, which climbs from zero for random
actions to a plateau once the agents freeze.
"""

# %%
# The example builds `SKGameSystem` with 256 agents, the memory `alpha = 0.5`, and the temperature
# `T = 0.2`. Every agent starts with a zero incentive and a random action. The blueprint shows the standard observable
# `reward` over the whole run of 200 steps.

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import draw, reduction, where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


class LearningAgentElement(Element):
    """Agents of the SK game, each playing an action of ±1 from a softmax policy over its incentive to play +1.

    `SKReinforcementInteraction` updates the incentive `Q` and draws the action `sigma`.

    Args:
        label:
            The label of the agent or the group.

        sigma:
            The initial action, -1 or 1, or one action per agent.

        Q:
            The initial incentive.

        n_members:
            The number of agents, or `None` for one agent.
    """

    def __init__(
        self,
        label: str,
        *,
        sigma: object = 1.0,
        Q: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.sigma = sigma
        self.Q = Q


class SKReinforcementInteraction(Interaction):
    """Reinforcement learning of the agents of the SK game.

    Every step the incentive of an agent becomes `(1 - alpha) Q + alpha sum_j J_ij sigma_j`, with its memory `alpha`
    and the quenched couplings `J`, and the agent plays `sigma = 1` with the softmax probability `1 / (1 + exp(-2 Q /
    T))` at the temperature `T`, and `-1` otherwise. Both run in parallel. It is a market of traders who follow their
    past gains, players of a repeated game, or neurons that learn from their inputs.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents, whose values are `sigma` and `Q`.

        couplings:
            The coupling matrix `J`, one row and one column per agent, or `None` for none.

        alpha:
            The memory parameter, the weight of the latest reward.

        temperature:
            The exploration temperature `T` of the softmax policy.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        couplings: npt.ArrayLike | None = None,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.5,
        temperature: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.couplings = couplings
        self.alpha = alpha
        self.temperature = temperature

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the reinforcement of the incentive and the softmax draw of the action.

        Args:
            context:
                The namespace of the agents and the time `t`.
        """
        super()._prepare(context)
        s = context.target
        reward = reduction(s.sigma, weights=self.couplings)
        up = 1 / (1 + exp(-2 * s.Q / context.temperature))
        self.laws_ = [
            UpdateLaw(s.Q, (1 - context.alpha) * s.Q + context.alpha * reward),
            UpdateLaw(s.sigma, where(draw('u', 'uniform') < up, 1, -1)),
        ]


class SKGameSystem(BaseSystem):
    """The SK game of reinforcement learners.

    The rewards come from quenched Sherrington-Kirkpatrick couplings.

    Every agent plays `sigma_i = ±1` and earns `sigma_i sum_j J_ij sigma_j`, with symmetric Gaussian couplings of mean
    0, variance `1 / N`, and zero diagonal. It discounts its rewards with the memory `alpha` into the incentive `Q_i`
    and plays from a softmax policy at the temperature `T` (Lesmana et al., Eqs. 1-3). All agents start with zero
    incentives, so their first actions are random, and update in parallel. At low temperature the agents freeze into one
    of many ordered states with a high collective reward, and at high temperature they explore noisily with a low one.
    The system has the actions `agents.sigma`, the incentives `agents.Q`, and the coupling matrix `couplings` of its
    interaction `learning`. Its standard observable `reward` is the mean reward per agent.

    Args:
        n_agents:
            The number of agents `N`.

        alpha:
            The memory parameter.

        temperature:
            The exploration temperature of every agent.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the couplings and of the initial actions.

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
        - Lesmana et al. 2026
        - Sherrington and Kirkpatrick 1975
        - Watkins and Dayan 1992
    """

    _topics = ('spin glass', 'reinforcement learning', 'game', 'disorder', 'discrete map')

    @staticmethod
    def _get_reward(actions: Array, couplings: Array) -> float:
        """Return the mean reward per agent, `sum_ij J_ij sigma_i sigma_j / N`."""
        actions = np.asarray(actions, dtype=float)
        return float(actions @ couplings @ actions / actions.size)

    def __init__(
        self,
        *,
        n_agents: int = 256,
        alpha: float = 0.5,
        temperature: float = 0.5,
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
        self.n_agents = n_agents
        self.alpha = alpha
        self.temperature = temperature

    def _build_system(self) -> System:
        """Return the agents and their learning, and the observable of the mean reward per agent.

        The reward reads the couplings, so the observable is built with them unless observables are given.
        """
        rng = check_random_state(self.random_state)
        upper = np.triu(rng.normal(0.0, 1.0 / np.sqrt(self.n_agents), (self.n_agents, self.n_agents)), 1)
        couplings = upper + upper.T
        agents = LearningAgentElement(
            'agents',
            sigma=rng.choice([-1.0, 1.0], size=self.n_agents),
            Q=0.0,
            n_members=self.n_agents,
        )
        learning = SKReinforcementInteraction(
            'learning',
            target='agents',
            couplings=couplings,
            alpha=self.alpha,
            temperature=self.temperature,
        )
        reward = partial(SKGameSystem._get_reward, couplings=couplings)
        observables = () if self.observables else (Observable('reward', group='agents', variable='sigma', kind=reward),)
        return System(self.label, elements=[agents], interactions=[learning], observables=observables)


SYSTEM = 'sk_game'

# The view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/reward', name='mean reward per agent', axis_x=whole_run),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = SKGameSystem(temperature=0.2, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201.0))

# %%
# Freezing and exploration
# ------------------------
# The temperature sets the exploration of the softmax policy. At low temperature the agents should freeze, so the
# fraction of agents that change their action per step falls to zero while the reward stays high. At high temperature
# they should flip often and earn little, since random actions earn nothing on average (Lesmana et al., Sec. II.A).

temperatures = np.geomspace(0.05, 5.0, 12)
rewards, flips = [], []
for temperature in temperatures:
    run = SKGameSystem(temperature=temperature, random_state=0).prepare()
    couplings = run.system_.interactions[0].couplings
    actions = np.asarray(run.simulate(horizon=np.arange(151.0)).get_values('agents.sigma'))[-50:]
    rewards.append(np.einsum('ti,ij,tj->t', actions, couplings, actions).mean() / actions.shape[1])
    flips.append((actions[1:] != actions[:-1]).mean())

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogx(temperatures, rewards, 'o-', label='mean reward per agent')
ax.semilogx(temperatures, flips, 's--', label='fraction of agents flipping per step')
ax.set_xlabel('temperature T')
ax.set_ylabel('late-time average')
ax.set_title('Low temperature freezes a rewarding state')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the agents freeze into a rewarding state at low
# temperature and explore noisily at high temperature.

check_system(SKGameSystem(temperature=0.2, random_state=0))
outcomes = []
for temperature in (0.05, 3.0):
    game = SKGameSystem(n_agents=128, temperature=temperature, random_state=0).prepare()
    couplings = game.system_.interactions[0].couplings
    actions = np.asarray(game.simulate(horizon=np.arange(151.0)).get_values('agents.sigma'))[-50:]
    reward = np.einsum('ti,ij,tj->t', actions, couplings, actions).mean() / actions.shape[1]
    outcomes.append((reward, (actions[1:] != actions[:-1]).mean()))
(frozen_reward, frozen_flips), (noisy_reward, noisy_flips) = outcomes
assert frozen_flips < 0.02
assert noisy_flips > 0.3
assert frozen_reward > 1.0
assert noisy_reward < 0.2
