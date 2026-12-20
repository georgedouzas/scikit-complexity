"""
# Majority rule with willingness

An agent consults a few random others and adopts their majority opinion with the probability of its willingness.
Willing agents reach consensus, zealots of willingness zero holding both opinions prevent it, and a small group of
zealots of one opinion wins everyone over.
"""

# %%
# Two hundred agents consult groups of three, and a tenth of them are zealots of opinion `A`. The default blueprint
# shows the opinions.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN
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
from skcomplex.core.types import Observable, PerMember, Role, check_random_state


class WillingVoterView(AgentViewProtocol, Protocol):
    """View of a voter of the majority rule with willingness.

    Its states are attributes.
    """

    opinion: float


class WillingVoterElement(Element):
    """Voter with a binary opinion.

    The majority rule holds its willingness to follow the majority, and it is a zealot at willingness 0.

    Args:
        label:
            The label of the voter or the group.

        opinion:
            The opinion, 0 for `B` or 1 for `A`.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class WillingMajorityInteraction(Interaction):
    """Majority rule with willingness.

    A random agent adopts the majority opinion of a random group. Every step has one update per agent. An update chooses
    an agent uniformly, then an odd number `group_size` of other agents uniformly, and the agent adopts the majority
    opinion of the group with the probability of its willingness.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of voters.

        group_size:
            The odd number of other agents an agent consults.

        willingness:
            The probability that every agent adopts the majority opinion of the group it consults.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        group_size: Annotated[int, NN] = 3,
        willingness: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed(0, 1)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.group_size = group_size
        self.willingness = willingness

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the majority rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._follow)]

    def _follow(self, system: SystemView) -> None:
        """Update as many random agents as there are agents.

        Each agent follows the majority of a random group.

        Args:
            system:
                The system.
        """
        voters = cast(list[WillingVoterView], system.get_agents(self.target))
        size = len(voters)
        group_size = int(self.group_size)
        if size <= group_size:
            return
        opinions = np.array([voter.opinion for voter in voters])
        willingness = np.array([system.get_parameter('willingness', voter) for voter in voters])
        rng = system.random_state
        for chosen in rng.integers(size, size=size).tolist():
            others = rng.choice(size - 1, group_size, replace=False)
            others = others + (others >= chosen)
            if rng.random() < willingness[chosen]:
                opinions[chosen] = float(2 * opinions[others].sum() > group_size)
        for voter, opinion in zip(voters, opinions.tolist(), strict=True):
            voter.opinion = opinion


class WillingMajoritySystem(BaseSystem):
    """The majority rule with willingness.

    Zealots of willingness 0 never change their opinion. Every agent holds opinion `A` or `B`, drawn with probability
    1/2, and a willingness `w_i`. An update chooses an agent and an odd number `n` of other agents at random, and the
    agent adopts the majority opinion of the group with the probability `w_i` (Jensen 2023 section 11.5, Exercise 4).
    Every agent has `w_i = willingness`, except a fraction `zealots` of them with `w_i = 0`. With every agent willing,
    the population reaches consensus. Zealots of both opinions prevent it, while a small group of zealots of one
    opinion, `zealot_opinion`, wins over everyone. The system has the group `voters`.

    Args:
        n_agents:
            The number of agents.

        group_size:
            The odd number `n` of other agents an agent consults.

        zealots:
            The fraction `f` of agents with willingness 0.

        zealot_opinion:
            The opinion, 1 for `A` or 0 for `B`, every zealot starts with, or `None` for random opinions.

        willingness:
            The willingness of the other agents.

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
        - Jensen 2023
    """

    _topics = ('opinion', 'agents', 'majority', 'zealots', 'consensus')

    def __init__(
        self,
        *,
        n_agents: int = 200,
        group_size: int = 3,
        zealots: float = 0.0,
        zealot_opinion: float | None = None,
        willingness: float = 1.0,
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
        self.group_size = group_size
        self.zealots = zealots
        self.zealot_opinion = zealot_opinion
        self.willingness = willingness

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        opinions = rng.integers(2, size=self.n_agents).astype(float)
        stubborn = rng.random(self.n_agents) < self.zealots
        if self.zealot_opinion is not None:
            opinions[stubborn] = self.zealot_opinion
        voters = WillingVoterElement(
            'voters',
            opinion=opinions,
            n_members=self.n_agents,
        )
        majority = WillingMajorityInteraction(
            'majority',
            target='voters',
            group_size=self.group_size,
            willingness=np.where(stubborn, 0.0, self.willingness),
        )
        return System(self.label, elements=[voters], interactions=[majority])


SYSTEM = 'willing_majority'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
system = WillingMajoritySystem(zealots=0.1, zealot_opinion=1.0, random_state=0)
trajectory = system.prepare().simulate(horizon=50, observers=[observer])

# %%
# Consensus and zealots
# ---------------------
# The share of opinion `A` should reach 0 or 1 when every agent is willing, stay between them with zealots of both
# opinions, and reach 1 with the zealots of `A`.

runs = {
    'all willing': WillingMajoritySystem(random_state=0),
    'zealots of both opinions': WillingMajoritySystem(zealots=0.2, random_state=0),
    'zealots of A': system,
}
fig, (shares, groups) = plt.subplots(1, 2, figsize=(10, 4))
for name, item in runs.items():
    trajectory = item.set_params(random_state=0).prepare().simulate(horizon=50)
    share = [np.mean(trajectory.get_agents('voters', frame).values['opinion']) for frame in range(51)]
    shares.plot(trajectory.times, share, label=name)
shares.set_xlabel('sweeps')
shares.set_ylabel('share of opinion A')
shares.set_title('Who reaches consensus')
shares.legend()
fractions = np.linspace(0.0, 0.4, 9)
finals = []
for fraction in fractions:
    trajectory = WillingMajoritySystem(zealots=fraction, random_state=0).prepare().simulate(horizon=50)
    opinions = trajectory.get_agents('voters', 50).values['opinion']
    finals.append(min(opinions.mean(), 1 - opinions.mean()))
groups.plot(fractions, finals, 'o-')
groups.set_xlabel('fraction of zealots f')
groups.set_ylabel('share of the minority opinion')
groups.set_title('Zealots of both opinions keep a minority')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and willing agents reach consensus and zealots hold or steer
# it.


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


check_system(WillingMajoritySystem(zealots=0.1, zealot_opinion=1.0, random_state=0))

# Agents who all follow the majority reach consensus.
opinions = _values(_run(WillingMajoritySystem(random_state=0), 50), 'voters', 'opinion')
assert np.all(opinions == opinions[0])

# Zealots of willingness 0 holding both opinions keep the population from consensus.
trajectory = _run(WillingMajoritySystem(zealots=0.2, random_state=0), 50)
willingness = trajectory.get_values('majority.willingness')[-1]
opinions = _values(trajectory, 'voters', 'opinion')
np.testing.assert_array_equal(
    opinions[willingness == 0],
    _values(trajectory, 'voters', 'opinion', 0)[willingness == 0],
)
assert 0 < opinions.mean() < 1

# A tenth of zealots of one opinion brings every agent to it.
opinions = _values(
    _run(WillingMajoritySystem(zealots=0.1, zealot_opinion=1.0, random_state=0), 50),
    'voters',
    'opinion',
)
assert np.all(opinions == 1.0)

# Agents made unwilling on the majority rule keep their opinions.
system = WillingMajoritySystem(n_agents=50, random_state=0).prepare().system_
assert np.shape(system.get_params()['majority__willingness']) == (50,)
trajectory = _run(system.set_params(majority__willingness=0.0), 5)
np.testing.assert_array_equal(
    _values(trajectory, 'voters', 'opinion'),
    _values(trajectory, 'voters', 'opinion', 0),
)
