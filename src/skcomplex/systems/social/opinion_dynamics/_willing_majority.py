"""Willing majority systems: agents who adopt the majority of a random group.

The majority is that of opinions. They adopt it with their willingness.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state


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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import WillingVoterElement
        >>> WillingVoterElement('voter').opinion
        0.0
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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import WillingMajorityInteraction
        >>> WillingMajorityInteraction('majority', target='voters').group_size
        3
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

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import WillingMajoritySystem
        >>> WillingMajoritySystem(n_agents=30, random_state=0).prepare().system_.elements[0].n_members
        30
    """

    _horizon = 50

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
