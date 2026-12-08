"""Opinion dynamics systems: complex agents standardized by their interactions.

The agents have many internal configurations.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol

import numpy as np
from sage.all__sagemath_symbolics import NN, ZZ, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver
from ....core.systems import BaseSystem, System
from ....core.types import AnyArray, Array, Observable, Role, check_random_state
from ...general.agents import ChoiceInteraction

MARKED = 2
PHASE = 'default'
STANDARDIZED_AGENTS_SOLVER = MesaSolver(phases={PHASE: {'activation': 'visits', 'groups': ('agents',)}})


class ComplexAgentView(AgentViewProtocol, Protocol):
    """View of an agent of the standardization system.

    Its states and parameters are attributes.
    """

    configuration: float
    spin: float


class ComplexAgentElement(Element):
    """Agent with many internal configurations.

    Two of them show a characteristic with the spin `1` or `-1`. Configuration 0 has the spin `S = 1`, configuration 1
    the spin `S = -1`, and the configurations from 2 to `H + 1` the spin 0. In `StandardizedAgentsSystem`, an agent rule
    sets the spin after every change of configuration.

    Args:
        label:
            The label of the agent or group.

        configuration:
            The internal configuration, from 0 to `H + 1`.

        spin:
            The spin of the configuration.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import ComplexAgentElement
        >>> ComplexAgentElement('agents', configuration=5.0, spin=0.0, n_members=10).n_members
        10
    """

    def __init__(
        self,
        label: str,
        *,
        configuration: Annotated[object, NN] = 2.0,
        spin: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.configuration = configuration
        self.spin = spin


class StandardizationInteraction(ChoiceInteraction):
    """Changes of configuration of random agents.

    They are accepted with the logistic probability of their gain in utility. The utility of agent `i` is
    `u_i = K / N sum_j |S_i| |S_j| + J / N sum_j S_i S_j` over the other agents. An agent proposes a configuration drawn
    uniformly from the `H + 2` configurations, its own included, and takes it with the probability
    `1 / (1 + exp(-beta (u_i' - u_i)))` of the rule `'fermi'`, so the agents sample `P ~ exp(beta E)`. The utilities
    read the counts of the configurations of the group, so every proposal sees the changes accepted before it. In
    `StandardizedAgentsSystem`, a phase of visits draws `N` agents with replacement every unit of time.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        K:
            The coupling of the characteristics `|S_i|`, which standardizes the agents.

        J:
            The coupling of the spins `S_i`, which orders the standardized agents.

        H:
            The number of configurations without the characteristic.

        intensity:
            The intensity of choice `beta`, the inverse of the temperature.

        activity:
            The probability that a visited agent proposes a configuration.

        phase:
            The phase of the step the choice runs in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import StandardizationInteraction
        >>> StandardizationInteraction('standardization', target='agents', H=100).options[-1]
        101.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        J: float = 1.0,
        H: int = 50,
        intensity: float = 2.0,
        activity: float = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(
            label,
            target=target,
            state='configuration',
            options=tuple(float(option) for option in range(H + MARKED)),
            utility=self._get_utility,
            rule='fermi',
            intensity=intensity,
            schedule='member',
            activity=activity,
            phase=phase,
            proposal='all',
        )
        self.K = K
        self.J = J
        self.H = H

    def _get_utility(self, agent: ComplexAgentView, system: SystemViewProtocol, option: float) -> float:
        """Return the utility of a configuration for an agent.

        It is read from the counts of the configurations of the others.
        """
        counts = system.get_composition('target', 'configuration')
        up, down = counts.get(0.0, 0), counts.get(1.0, 0)
        spin, new = float(StandardizationInteraction._get_spins(np.array(agent.configuration))), float(
            StandardizationInteraction._get_spins(np.array(option)),
        )
        standardizing = system.get_parameter('K') * abs(new) * (up + down - abs(spin))
        ordering = system.get_parameter('J') * new * (up - down - spin)
        return (standardizing + ordering) / sum(counts.values())

    @staticmethod
    def _get_spins(configurations: Array) -> Array:
        """Return the spin of each configuration.

        It is 1 for configuration 0, -1 for configuration 1, and 0 otherwise.
        """
        return np.select([configurations == 0, configurations == 1], [1.0, -1.0], 0.0)


def _get_standardization(spins: AnyArray) -> float:
    """Return the share `q` of agents that show the characteristic.

    It is the mean of `|S_i|`.
    """
    return float(np.mean(np.abs(spins)))


class StandardizedAgentsSystem(BaseSystem):
    """Complex agents whose interactions make them standardized.

    They all show one characteristic, and are ordered. Below the temperature `T_S = K / (2 ln(H / 2))` the most probable
    share of agents with the characteristic jumps from `q ~ 0` to `q ~ 1`, a discontinuous transition, and below
    `T_M = J` the standardized agents order, with a magnetization `m` of either sign. Both states are long-lived on
    either side of `T_S` in large groups, so the initial share `standardized` selects the branch that the run follows.
    The system has the group `agents`, the share `q` of agents with the characteristic, and the magnetization `m`, the
    mean spin.

    `simulate()` runs to time 1000 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of agents `N`.

        K:
            The coupling of the characteristics `|S_i|`, which standardizes the agents.

        J:
            The coupling of the spins `S_i`, which orders the standardized agents.

        T:
            The temperature, the randomness of the choices.

        H:
            The number of configurations without the characteristic.

        standardized:
            The initial share of agents with the characteristic, each with a random spin. The others start in random
            configurations without it.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin 2021
        - Bertin and Jensen 2019

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import StandardizedAgentsSystem
        >>> StandardizedAgentsSystem(
        ...     n_agents=10, standardized=0.0, random_state=0
        ... ).prepare().system_.elements[0].spin.tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """

    _horizon = 1000

    _topics = ('agents', 'standardization', 'phase transition', 'large deviations', 'mean field')
    _observables = (
        Observable('q', group='agents', variable='spin', kind=_get_standardization),
        Observable('m', group='agents', variable='spin', kind='mean'),
    )

    def __init__(
        self,
        *,
        n_agents: int = 100,
        K: float = 10.0,
        J: float = 1.0,
        T: float = 0.5,
        H: int = 50,
        standardized: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = STANDARDIZED_AGENTS_SOLVER,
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
        self.K = K
        self.J = J
        self.T = T
        self.H = H
        self.standardized = standardized

    @staticmethod
    def _set_spin(agent: ComplexAgentView, system: SystemViewProtocol) -> None:
        """Set the spin of an agent to the spin of its configuration."""
        del system
        agent.spin = float(StandardizationInteraction._get_spins(np.array(agent.configuration)))

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        marked = rng.random(self.n_agents) < self.standardized
        configurations = np.where(
            marked,
            rng.integers(MARKED, size=self.n_agents),
            rng.integers(MARKED, self.H + MARKED, size=self.n_agents),
        )
        configurations = configurations.astype(float)
        return System(
            self.label,
            elements=[
                ComplexAgentElement(
                    'agents',
                    configuration=configurations,
                    spin=StandardizationInteraction._get_spins(configurations),
                    n_members=self.n_agents,
                ),
            ],
            interactions=[
                StandardizationInteraction(
                    'standardization',
                    target='agents',
                    K=self.K,
                    J=self.J,
                    H=self.H,
                    intensity=1 / self.T,
                    phase=PHASE,
                ),
                Interaction(
                    'spin',
                    roles={'target': 'agents'},
                    laws=lambda s: [UpdateLaw(s.target, self._set_spin, phase=PHASE)],
                ),
            ],
        )
