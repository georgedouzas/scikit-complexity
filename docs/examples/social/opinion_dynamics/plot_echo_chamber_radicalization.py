"""
# Echo chambers and radicalization

Baumann and coauthors couple opinions to an activity-driven network that is redrawn all the time. Agents push the
opinions of those they contact toward their own sign, more so the more convinced they are, and they prefer contacts of
similar opinion. A controversial issue radicalizes the population, to one side without homophily and into two
opposite echo chambers with it.
"""

# %%
# Two hundred agents with power-law activities debate an issue of controversialness `alpha = 3` with homophily
# `beta = 3`, for ten time units. The default blueprint shows the opinions.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

PAIR = 2


class RadicalView(AgentViewProtocol, Protocol):
    """View of an agent of the echo chamber system, with its states as attributes."""

    opinion: float


class RadicalElement(Element):
    """Agent with an unbounded opinion.

    The sign of the opinion is its stance and its size is its conviction. The radicalization holds the activity of every
    agent.

    Args:
        label:
            The label of the agent or the group.

        opinion:
            The opinion `x`.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (-3.0, 3.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class RadicalizationInteraction(Interaction):
    """Opinion dynamics of Baumann and coauthors.

    The opinions follow `dx_i/dt = -x_i + K sum_j A_ij(t) tanh(alpha x_j)`. Every step of the system integrates the
    opinions with `substeps` Euler steps of length `dt`, and draws a new temporal network for every one of them. In a
    draw, every agent is active with the probability of its activity and contacts `contacts` distinct others, each
    chosen with the probability `|x_i - x_j|^-beta` normalized over the others. A contacted agent receives the influence
    of the agent that contacts it, which receives the influence back when the contact is reciprocated, with the
    probability `reciprocity`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        strength:
            The social interaction strength `K`.

        controversy:
            The controversialness `alpha` of the issue, the steepness of the influence `tanh(alpha x)`.

        homophily:
            The exponent `beta` of the homophily of the contacts.

        contacts:
            The number `m` of distinct agents an active agent contacts.

        reciprocity:
            The probability `r` that a contact is reciprocated.

        dt:
            The length of an Euler step.

        substeps:
            The number of Euler steps per step of the system.

        activity:
            The probability `a` that every agent contacts others in an integration step.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        strength: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        controversy: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        homophily: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        contacts: Annotated[int, NN] = 10,
        reciprocity: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        dt: Annotated[float, RealSet.open(0, oo)] = 0.01,
        substeps: Annotated[int, NN] = 10,
        activity: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed(0, 1)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.strength = strength
        self.controversy = controversy
        self.homophily = homophily
        self.contacts = contacts
        self.reciprocity = reciprocity
        self.dt = dt
        self.substeps = substeps
        self.activity = activity

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the opinion rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._influence)]

    def _get_inputs(self, opinions: Array, activities: Array, rng: np.random.Generator) -> Array:
        """Return the summed influence `sum_j A_ij tanh(alpha x_j)` on every agent.

        The influence comes from one temporal network.
        """
        size = opinions.size
        influence = np.tanh(self.controversy * opinions)
        inputs = np.zeros(size)
        contacts = min(int(self.contacts), size - 1)
        for active in np.flatnonzero(rng.random(size) < activities).tolist():
            distances = np.abs(opinions - opinions[active])
            distances[active] = np.inf
            weights = np.maximum(distances, 1e-12) ** -self.homophily
            weights[active] = 0.0
            chosen = rng.choice(size, contacts, replace=False, p=weights / weights.sum())
            inputs[chosen] += influence[active]
            reciprocated = chosen[rng.random(contacts) < self.reciprocity]
            inputs[active] += influence[reciprocated].sum()
        return inputs

    def _influence(self, system: SystemView) -> None:
        """Integrate the opinions over the Euler steps of one step of the system.

        Args:
            system:
                The system.
        """
        agents = cast(list[RadicalView], system.get_agents(self.target))
        if len(agents) < PAIR:
            return
        opinions = np.array([agent.opinion for agent in agents])
        activities = np.array([system.get_parameter('activity', agent) for agent in agents])
        for _ in range(int(self.substeps)):
            inputs = self._get_inputs(opinions, activities, system.random_state)
            opinions = opinions + self.dt * (-opinions + self.strength * inputs)
        for agent, opinion in zip(agents, opinions.tolist(), strict=True):
            agent.opinion = opinion


class EchoChamberRadicalizationSystem(BaseSystem):
    """The radicalization model of echo chambers of Baumann and coauthors.

    It runs on an activity-driven network. Opinions follow `dx_i/dt = -x_i + K sum_j A_ij(t) tanh(alpha x_j)`, where the
    controversialness `alpha` shapes the influence and `A_ij(t)` is an activity-driven temporal network redrawn at every
    integration step `dt = 0.01`: agent `i` is active with the probability `a_i`, drawn from `F(a) ~ a^-gamma` on
    `[epsilon, 1]`, and contacts `m` others with the homophilic probability
    `|x_i - x_j|^-beta / sum_j |x_i - x_j|^-beta`, and a contact is reciprocated with the probability `r` (arXiv
    1906.12325 Eqs. 1 and 2). Opinions start uniformly spaced on `[-1, 1]`. For small `K alpha` they reach the neutral
    consensus, above `alpha_c = 1 / ((1 + r) K m <a>)` they radicalize, all to one side without homophily (`beta = 0`),
    and into two opposite echo chambers with it. The defaults are the polarized case of Fig. 1(c), `K = 3`, `alpha = 3`,
    `beta = 3`, `r = 0.5`, `m = 10`, and `gamma = 2.1`, with fewer agents than the 1000 of the paper so a step is fast.
    Every step of the system is ten integration steps.

    The system has the group `agents`.

    Args:
        n_agents:
            The number of agents.

        strength:
            The social interaction strength `K`.

        controversy:
            The controversialness `alpha`.

        homophily:
            The exponent `beta` of the homophily of the contacts.

        contacts:
            The number `m` of distinct agents an active agent contacts.

        reciprocity:
            The probability `r` that a contact is reciprocated.

        exponent:
            The exponent `gamma` of the power law of the activities.

        least_activity:
            The least activity `epsilon`.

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
        - Baumann, Lorenz-Spreen, Sokolov, and Starnini 2020
    """

    _topics = ('opinion', 'agents', 'temporal network', 'polarization', 'echo chambers')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        strength: float = 3.0,
        controversy: float = 3.0,
        homophily: float = 3.0,
        contacts: int = 10,
        reciprocity: float = 0.5,
        exponent: float = 2.1,
        least_activity: float = 0.01,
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
        self.strength = strength
        self.controversy = controversy
        self.homophily = homophily
        self.contacts = contacts
        self.reciprocity = reciprocity
        self.exponent = exponent
        self.least_activity = least_activity

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        low, power = self.least_activity ** (1 - self.exponent), 1 - self.exponent
        activities = (low + rng.random(self.n_agents) * (1 - low)) ** (1 / power)
        agents = RadicalElement(
            'agents',
            opinion=np.linspace(-1.0, 1.0, self.n_agents),
            n_members=self.n_agents,
        )
        influence = RadicalizationInteraction(
            'influence',
            target='agents',
            strength=self.strength,
            controversy=self.controversy,
            homophily=self.homophily,
            contacts=self.contacts,
            reciprocity=self.reciprocity,
            activity=activities,
        )
        return System(self.label, elements=[agents], interactions=[influence])


SYSTEM = 'echo_chamber_radicalization'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = EchoChamberRadicalizationSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# Consensus, radicalization, and polarization
# -------------------------------------------
# As in Fig. 1 of the paper, opinions should converge to zero for `alpha = 0.05`, all move to one side for `alpha = 3`
# without homophily, and split into two radical groups with homophily.

cases = {
    'consensus, alpha = 0.05': EchoChamberRadicalizationSystem(controversy=0.05, homophily=2.0, random_state=0),
    'radicalization, beta = 0': EchoChamberRadicalizationSystem(homophily=0.0, random_state=0),
    'polarization, beta = 3': EchoChamberRadicalizationSystem(random_state=0),
}
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for axis, (name, system) in zip(axes, cases.items(), strict=True):
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=100)
    opinions = np.array([trajectory.get_agents('agents', frame).values['opinion'] for frame in range(101)])
    axis.plot(np.asarray(trajectory.times) / 10, opinions[:, ::5], linewidth=0.6)
    axis.set_xlabel('time')
    axis.set_title(name)
axes[0].set_ylabel('opinion')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the three regimes of consensus, radicalization, and
# polarization appear.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(EchoChamberRadicalizationSystem(random_state=0))

# Opinions converge to zero for a small controversialness.
opinions = _values(
    _run(EchoChamberRadicalizationSystem(n_agents=100, controversy=0.05, homophily=2.0, random_state=0), 100),
    'agents',
    'opinion',
)
assert np.max(np.abs(opinions)) < 0.01

# Without homophily every opinion ends far out on one side.
opinions = _values(
    _run(EchoChamberRadicalizationSystem(n_agents=100, homophily=0.0, random_state=0), 100),
    'agents',
    'opinion',
)
assert np.all(np.sign(opinions) == np.sign(opinions[0]))
assert np.mean(np.abs(opinions)) > 1.0

# With homophily the opinions split into two radical groups of opposite signs.
opinions = _values(_run(EchoChamberRadicalizationSystem(n_agents=100, random_state=0), 100), 'agents', 'opinion')
assert 0.3 < np.mean(opinions > 0) < 0.7
assert np.mean(np.abs(opinions)) > 1.0

# The radicalization holds the activity of every agent, and agents that never act only relax.
system = EchoChamberRadicalizationSystem(n_agents=20, random_state=0).prepare().system_
assert np.shape(system.get_params()['influence__activity']) == (20,)
still = system.set_params(influence__activity=np.zeros(20)).prepare().simulate(horizon=3).get_values('agents.opinion')
np.testing.assert_allclose(np.abs(still[-1]), np.abs(still[0]) * 0.99**30, rtol=1e-6)
