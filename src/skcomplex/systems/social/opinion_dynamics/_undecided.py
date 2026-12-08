"""Undecided systems: opinions against, undecided, and for.

They live on a network and in the mean-field flows between them.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw, UpdateLaw
from ....core.components.spaces import NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity, check_random_state


@runtime_checkable
class UndecidedView(AgentViewProtocol, Protocol):
    """View of a voter of the three-state opinion system.

    Its states and parameters are attributes.
    """

    opinion: float


class UndecidedElement(Element):
    """Voter who is against, undecided, or for, at -1, 0, or 1.

    It redraws its opinion from its neighbours, with the sensitivity that the redraw of `ThreeStateOpinionSystem`
    holds.

    Args:
        label:
            The label of the voter or the group.

        opinion:
            The opinion, -1, 0, or 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import UndecidedElement
        >>> UndecidedElement('voter', opinion=1.0).opinion
        1.0
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, FiniteEnumeratedSet([-1, 0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class UndecidedFlowsElement(Element):
    """Population split into the numbers `A` against, `B` for, and `C` undecided.

    Args:
        label:
            The label of the element.

        against:
            The number `A` of agents against.

        undecided:
            The number `C` of undecided agents.

        support:
            The number `B` of agents for.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import UndecidedFlowsElement
        >>> UndecidedFlowsElement('population').undecided
        100.0
    """

    def __init__(
        self,
        label: str,
        *,
        against: Annotated[object, RealSet.closed_open(0, oo), Quantity('agents')] = 0.0,
        undecided: Annotated[object, RealSet.closed_open(0, oo), Quantity('agents')] = 100.0,
        support: Annotated[object, RealSet.closed_open(0, oo), Quantity('agents')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.against = against
        self.undecided = undecided
        self.support = support


class ThreeStateOpinionSystem(BaseSystem):
    """The three-state opinion system on a random regular network.

    The agents are against, undecided, or for. Every step the agents redraw their opinions one after the other in random
    order, each from the sum `x` of the opinions of its neighbours: against with the probability `f(-beta x)`, for with
    `f(beta x)`, and undecided otherwise, where `f(t) = 1 / (2 (1 + exp(-t)))` (Jensen 2023 section 11.5, Project 1).
    Since `f(t) + f(-t) = 1 / 2`, half of the draws are undecided. In mean field, with every agent seeing `q <x>`, the
    mean opinion solves `<x> = tanh(beta q <x> / 2) / 2`, which has a non-zero solution only above `beta_c = 4 / q`. On
    the sparse network, domains of both signs and the undecided half keep the order weaker than in mean field.

    The system has the group `voters`.

    `simulate()` runs to time 50 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents.

        degree:
            The number `q` of neighbours of every agent.

        sensitivity:
            The sensitivity `beta` of the opinion to the sum of the opinions of the neighbours.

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
        >>> from skcomplex.systems.social.opinion_dynamics import ThreeStateOpinionSystem
        >>> ThreeStateOpinionSystem(n_agents=20, random_state=0).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 50

    _topics = ('opinion', 'agents', 'network', 'undecided')

    @staticmethod
    def _get_logistic_half(argument: float) -> float:
        """Return `f(t) = 1 / (2 (1 + exp(-t)))`, the probability of one side.

        Its values lie in (0, 1/2).
        """
        return float(0.5 / (1.0 + np.exp(-np.clip(argument, -500.0, 500.0))))

    def __init__(
        self,
        *,
        n_agents: int = 200,
        degree: int = 4,
        sensitivity: float = 2.0,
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
        self.degree = degree
        self.sensitivity = sensitivity

    @staticmethod
    def _redraw(voter: UndecidedView, system: SystemViewProtocol) -> float:
        """Return the opinion a voter draws from the sum of the opinions of its neighbours."""
        total = sum(neighbor.opinion for neighbor in voter.get_neighbors() if isinstance(neighbor, UndecidedView))
        sensitivity = system.get_parameter('sensitivity')
        against = ThreeStateOpinionSystem._get_logistic_half(-sensitivity * total)
        support = ThreeStateOpinionSystem._get_logistic_half(sensitivity * total)
        draw = float(system.random_state.random())
        if draw < against:
            return -1.0
        return 1.0 if draw < against + support else 0.0

    @staticmethod
    def _vote(system: SystemViewProtocol) -> None:
        """Let every voter redraw its opinion, one after the other in a new random order."""
        voters = list(system.get_agents('target'))
        for index in system.random_state.permutation(len(voters)):
            voter = voters[int(index)]
            if voter.alive and isinstance(voter, UndecidedView):
                voter.opinion = ThreeStateOpinionSystem._redraw(voter, system)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        graph = nx.random_regular_graph(self.degree, self.n_agents, seed=int(rng.integers(2**31)))
        voters = UndecidedElement(
            'voters',
            opinion=rng.choice([-1.0, 0.0, 1.0], self.n_agents),
            n_members=self.n_agents,
        )
        redraw = Interaction(
            'redraw',
            roles={'target': 'voters'},
            params={'sensitivity': self.sensitivity},
            laws=lambda s: [UpdateLaw(s, self._vote)],
        )
        return System(self.label, elements=[voters], interactions=[redraw], space=NetworkSpace(graph))


def _get_critical_size(s: SimpleNamespace) -> Expression:
    """Return the critical size `N_c = omega (1 / gamma + 1 / eta)`, with the rates of the flows of the system.

    It is the critical size of the flows driven by the undecided.
    """
    flows = s.flows
    return flows.omega * (1 / flows.gamma + 1 / flows.eta)


class UndecidedFlowsSystem(BaseSystem):
    """The mean-field flows between agents against, `A`, undecided, `C`, and for, `B`.

    Undecided agents join either side at the rate `omega`, and agents against and for become undecided at the rates
    `gamma` and `eta`, with no direct flow between the sides, so `N = A + B + C` is conserved (Jensen 2023 section
    11.5, Project 1). With constant rates, `driven=False`, `dA/dt = omega C - gamma A`, and the population settles at
    the attractive fixed point `A : B : C = omega / gamma : omega / eta : 1`. When the undecided drive the doubt,
    `driven=True`, the flows into the undecided grow with their number, `dA/dt = omega C - gamma A C`, and the
    dynamics change at `N_c = omega (1 / gamma + 1 / eta)`: above it `A = omega / gamma`, `B = omega / eta`, and
    `N - N_c` agents never make up their mind, and below it every agent ends on one side.

    The system has the numbers `population.against`, `population.undecided`, and `population.support`, and the flows
    `population.joining_against`, `population.joining_support`, `population.doubting_against`, and
    `population.doubting_support`. The observable of the system is `population.critical_size`.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

    Args:
        n_agents:
            The number of agents, all undecided at the start.

        omega:
            The rate at which an undecided agent joins either side.

        gamma:
            The rate at which an agent against becomes undecided.

        eta:
            The rate at which an agent for becomes undecided.

        driven:
            Whether the flows into the undecided are in proportion to their number.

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
        >>> from skcomplex.systems.social.opinion_dynamics import UndecidedFlowsSystem
        >>> UndecidedFlowsSystem(driven=False).prepare().system_.get_params()['flows__drive']
        0.0
    """

    _horizon = np.arange(201) * 0.1

    _topics = ('opinion', 'undecided', 'mean field', 'stocks and flows', 'ode')
    _observables = (Observable('population.critical_size', _get_critical_size),)

    def __init__(
        self,
        *,
        n_agents: float = 100.0,
        omega: float = 1.0,
        gamma: float = 0.05,
        eta: float = 0.02,
        driven: bool = True,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.omega = omega
        self.gamma = gamma
        self.eta = eta
        self.driven = driven

    @staticmethod
    def _get_joining_against(s: SimpleNamespace) -> Expression:
        """Return the flow of undecided agents against, `omega C`."""
        return s.omega * s.target.undecided

    @staticmethod
    def _get_joining_support(s: SimpleNamespace) -> Expression:
        """Return the flow of undecided agents for, `omega C`."""
        return s.omega * s.target.undecided

    @staticmethod
    def _get_doubting_against(s: SimpleNamespace) -> Expression:
        """Return the flow of agents against into the undecided, `gamma A C^drive`."""
        return s.gamma * s.target.against * s.target.undecided**s.drive

    @staticmethod
    def _get_doubting_support(s: SimpleNamespace) -> Expression:
        """Return the flow of agents for into the undecided, `eta B C^drive`."""
        return s.eta * s.target.support * s.target.undecided**s.drive

    @staticmethod
    def _get_flows(s: SimpleNamespace) -> list[BaseLaw]:
        """Return the flows of undecided agents to both sides and back."""
        undecided, against, support = s.target.undecided, s.target.against, s.target.support
        return [
            RateLaw(
                {undecided: -1, against: +1},
                UndecidedFlowsSystem._get_joining_against(s),
                label='joining_against',
            ),
            RateLaw(
                {undecided: -1, support: +1},
                UndecidedFlowsSystem._get_joining_support(s),
                label='joining_support',
            ),
            RateLaw(
                {against: -1, undecided: +1},
                UndecidedFlowsSystem._get_doubting_against(s),
                label='doubting_against',
            ),
            RateLaw(
                {support: -1, undecided: +1},
                UndecidedFlowsSystem._get_doubting_support(s),
                label='doubting_support',
            ),
        ]

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        population = UndecidedFlowsElement(
            'population',
            undecided=self.n_agents,
        )
        flows = Interaction(
            'flows',
            roles={'target': 'population'},
            params={'omega': self.omega, 'gamma': self.gamma, 'eta': self.eta, 'drive': 1.0 if self.driven else 0.0},
            laws=self._get_flows,
        )
        return System(self.label, elements=[population], interactions=[flows])
