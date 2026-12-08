"""Epidemiology systems: compartmental systems of infection and recovery."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import NN, Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.agents import MovementInteraction
from ...general.elements import NonnegativeElement
from ...general.reactions import ReactionInteraction, ReactionNetworkSystem
from ...general.reactions.types import Stoichiometry

SUSCEPTIBLE, INFECTED, RECOVERED = 0.0, 2.0, 3.0
SIR_MODES = ('rate', 'jump', 'langevin', 'agents')
AGENTS = {'graph': None, 'n_nodes': 20, 'residents': 20, 'tau': 0.05, 'days': 14.0, 'm': 0.05}


class InfectionInteraction(ReactionInteraction):
    """Mass-action infection, the reaction `S + I -> 2 I` at the rate `beta S I`.

    The reaction moves individuals from susceptible to infected.

    It is a `ReactionInteraction` between the states `x` of the two compartments its roles bind, a rate equation, or
    in stochastic mode a random event that moves one individual.

    Args:
        label:
            The label of the interaction.

        susceptible:
            The path of the susceptible compartment.

        infected:
            The path of the infected compartment.

        beta:
            The transmission rate.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.biology.common.kinetics import CompartmentElement
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.epidemiology import InfectionInteraction
        >>> system = System(
        ...     elements=[CompartmentElement('S', x=99.0), CompartmentElement('I', x=1.0)],
        ...     interactions=[InfectionInteraction('infection', susceptible='S', infected='I', beta=0.01)],
        ... )
        >>> trajectory = system.prepare().simulate(horizon=np.arange(51) * 0.1)
        >>> round(float(trajectory.get_values('S.x')[-1] + trajectory.get_values('I.x')[-1]), 6)
        100.0
    """

    def __init__(
        self,
        label: str,
        *,
        susceptible: Role,
        infected: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.susceptible = susceptible
        self.infected = infected
        self.beta = beta
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction consumes."""
        return {(self.susceptible, 'x'): 1, (self.infected, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction produces."""
        return {(self.infected, 'x'): 2}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the mass action of the reaction at the rate constant `beta`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the compartments.

        Returns:
            rate:
                The propensity of the reaction.
        """
        return self._get_product_propensity(namespace, namespace.beta)


class ImmunityLossInteraction(ReactionInteraction):
    """Loss of immunity, the reaction `R -> S` at the rate `xi R`.

    The reaction moves individuals from recovered back to susceptible.

    It is a `ReactionInteraction` between the states `x` of the two compartments its roles bind, a rate equation, or
    in stochastic mode a random event that moves one individual.

    Args:
        label:
            The label of the interaction.

        recovered:
            The path of the recovered compartment.

        susceptible:
            The path of the susceptible compartment.

        xi:
            The rate at which immunity wanes.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ImmunityLossInteraction
        >>> ImmunityLossInteraction('waning', recovered='R', susceptible='S', xi=0.05).xi
        0.05
    """

    def __init__(
        self,
        label: str,
        *,
        recovered: Role,
        susceptible: Role,
        xi: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.recovered = recovered
        self.susceptible = susceptible
        self.xi = xi
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction consumes."""
        return {(self.recovered, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction produces."""
        return {(self.susceptible, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the mass action of the reaction at the rate constant `xi`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the compartments.

        Returns:
            rate:
                The propensity of the reaction.
        """
        return self._get_product_propensity(namespace, namespace.xi)


class RecoveryInteraction(ReactionInteraction):
    """Recovery, the reaction `I -> R` at the rate `gamma I`.

    The reaction moves individuals from infected to recovered.

    It is a `ReactionInteraction` between the states `x` of the two compartments its roles bind, a rate equation, or
    in stochastic mode a random event that moves one individual.

    Args:
        label:
            The label of the interaction.

        infected:
            The path of the infected compartment.

        recovered:
            The path of the recovered compartment.

        gamma:
            The recovery rate.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

    Examples:
        >>> from skcomplex.systems.biology.common.kinetics import CompartmentElement
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.epidemiology import RecoveryInteraction
        >>> system = System(
        ...     elements=[CompartmentElement('I', x=10.0), CompartmentElement('R')],
        ...     interactions=[RecoveryInteraction('recovery', infected='I', recovered='R', gamma=0.5)],
        ... )
        >>> trajectory = system.prepare().simulate(horizon=2.0)
        >>> round(float(trajectory.get_values('I.x')[-1]), 3)
        3.679
    """

    def __init__(
        self,
        label: str,
        *,
        infected: Role,
        recovered: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.infected = infected
        self.recovered = recovered
        self.gamma = gamma
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction consumes."""
        return {(self.infected, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the states `x` of the compartments the reaction produces."""
        return {(self.recovered, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the mass action of the reaction at the rate constant `gamma`.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the compartments.

        Returns:
            rate:
                The propensity of the reaction.
        """
        return self._get_product_propensity(namespace, namespace.gamma)


@runtime_checkable
class TravellerView(AgentViewProtocol, Protocol):
    """View of a traveller, with its health as an attribute.

    The rules of `SIRSystem` read it with a checked type.
    """

    health: float


class TravellerElement(Element):
    """Residents of the cities at the nodes of a network.

    The residents infect fellow residents and travel to neighbouring cities.

    In its own activation, an infected traveller infects the susceptible travellers of its node, and it recovers after
    a residence of a number of steps. A `MovementInteraction` moves it to a random neighbouring node. Health is 0
    susceptible, 2 infected, or 3 recovered.

    Args:
        label:
            The label of the agent or group.

        health:
            The health state.

        values:
            Further values by name, such as the node `node` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The network the members live on, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import TravellerElement
        >>> TravellerElement('travellers', n_members=10).n_members
        10
    """

    _visual = ('agents', {'color_by': 'health', 'color_range': (0.0, 3.0)})

    def __init__(
        self,
        label: str,
        *,
        health: Annotated[float | Array, NN] = SUSCEPTIBLE,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.health = health


class SIRSystem(BaseSystem):
    """An epidemic that moves individuals from susceptible to infected to recovered.

    In the modes of the reactions the population is well mixed in the compartments `S`, `I`, and `R`, as rate
    equations in the mode `'rate'`, random events of single individuals in the mode `'jump'`, or chemical Langevin
    equations in the mode `'langevin'`.

    In the mode `'agents'` the individuals are travellers in cities at the nodes of a network, and the system has the
    group `travellers`. Every node starts with the same number of susceptible residents, and one resident of a random
    node is infected. In its own activation an infected traveller infects every susceptible traveller of its node with
    the probability `tau`, it recovers after `days` steps, and it moves to a random neighbouring node with the
    probability `m`. The settings of the travellers are `mode_params`, whose keys and defaults are `AGENTS`: the
    NetworkX `graph` of the cities, or `None` for a Barabási-Albert graph of `n_nodes` nodes drawn from the random
    state, and `residents`, `tau`, `days`, and `m`.

    `simulate()` runs to time 160 in frames 1 apart by default.

    Args:
        susceptible:
            The initial number of susceptible individuals of the compartments.

        infected:
            The initial number of infected individuals of the compartments.

        recovered:
            The initial number of recovered individuals of the compartments.

        beta:
            The infection rate per susceptible-infected pair of the compartments.

        gamma:
            The recovery rate of the compartments.

        mode:
            The form of the epidemic, `'rate'`, `'jump'`, or `'langevin'` for the reactions of the compartments, or
            `'agents'` for travellers on a network.

        mode_params:
            The settings of the travellers by name, or `None` for the defaults of `AGENTS`. Only the mode `'agents'`
            takes them.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Kermack and McKendrick 1927
        - Datseris and Parlitz 2022
        - Thurner et al. 2018

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.biology.epidemiology import SIRSystem
        >>> [element.label for element in SIRSystem().prepare().system_.elements]
        ['S', 'I', 'R']
        >>> settings = {'graph': nx.cycle_graph(5), 'residents': 3}
        >>> SIRSystem(mode='agents', mode_params=settings, random_state=0).prepare().system_.elements[0].n_members
        15
    """

    _horizon = np.arange(161.0)

    _topics = ('compartments', 'ode', 'jump', 'agents', 'network', 'transport')

    def __init__(
        self,
        *,
        susceptible: float = 990.0,
        infected: float = 10.0,
        recovered: float = 0.0,
        beta: float = 0.0003,
        gamma: float = 0.1,
        mode: str = 'rate',
        mode_params: Mapping[str, object] | None = None,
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
        self.susceptible = susceptible
        self.infected = infected
        self.recovered = recovered
        self.beta = beta
        self.gamma = gamma
        self.mode = mode
        self.mode_params = mode_params

    def _check(self) -> None:
        """Raise an error for an unknown mode, or settings of the travellers that do not fit the mode.

        Raises:
            ValidationError:
                The mode is unknown, `mode_params` is given to a mode of the compartments, or it names an unknown
                setting.
        """
        super()._check()
        if self.mode not in SIR_MODES:
            error_msg = f'The mode of SIRSystem {self.label!r} is {self.mode!r}. Use one of {", ".join(SIR_MODES)}.'
            raise ValidationError(error_msg)
        if self.mode_params is None:
            return
        if self.mode != 'agents':
            error_msg = (
                f"SIRSystem {self.label!r} has mode_params for the mode {self.mode!r}. Only the mode 'agents' takes "
                'them.'
            )
            raise ValidationError(error_msg)
        unknown = sorted(set(self.mode_params) - set(AGENTS))
        if unknown:
            error_msg = (
                f'The mode_params of SIRSystem {self.label!r} name the unknown setting {unknown[0]!r}. Use one of '
                f'{", ".join(AGENTS)}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_step(agent: AgentViewProtocol, destination: object, system: SystemViewProtocol) -> float:
        """Return the probability `m` of the travel that a traveller moves to a neighbouring node."""
        return float(cast(float, system.get_parameter('m'))) if isinstance(agent, TravellerView) else 0.0

    @staticmethod
    def _infect(traveller: TravellerView, system: SystemViewProtocol) -> None:
        """Let an infected traveller infect every susceptible traveller of its node, with the probability `tau`."""
        if not traveller.alive or float(traveller.health) != INFECTED:
            return
        tau = float(cast(float, system.get_parameter('tau')))
        infected = [
            other
            for other in cast(list[TravellerView], traveller.get_agents_here(traveller.group))
            if other is not traveller
            and float(other.health) == SUSCEPTIBLE
            and bool(system.random_state.random() < tau)
        ]
        for other in infected:
            other.health = INFECTED

    @staticmethod
    def _recover(traveller: TravellerView, system: SystemViewProtocol) -> None:
        """Make an infected traveller recover after `days` whole steps of infection."""
        if not traveller.alive:
            return
        value = float(traveller.health)
        record = system.storage.get(f'recovery.{traveller.id}')
        held = record[1] + 1 if isinstance(record, tuple) and record[0] == value else 0
        system.storage[f'recovery.{traveller.id}'] = (value, held)
        days = float(cast(float, system.get_parameter('days')))
        if value == INFECTED and held + 1 >= math.floor(days) + 1:
            traveller.health = RECOVERED

    def _get_travellers(self, settings: Mapping[str, object]) -> System:
        """Return the system of the travellers in the cities at the nodes of a network.

        The rules read `tau`, `days`, and `m` as parameters of the infection, the recovery, and the travel.
        """
        rng = check_random_state(self.random_state)
        graph = settings['graph']
        if graph is None:
            graph = nx.barabasi_albert_graph(int(cast(int, settings['n_nodes'])), 2, seed=rng)
        nodes = list(nx.nodes(graph))
        residents = int(cast(int, settings['residents']))
        size = residents * len(nodes)
        health = np.zeros(size)
        health[rng.choice(size, size=1, replace=False)] = INFECTED
        space = NetworkSpace(graph)
        group = TravellerElement(
            'travellers',
            health=health,
            values={'node': np.array([node for node in nodes for _ in range(residents)])},
            n_members=size,
            space=space,
        )
        infection = Interaction(
            'infection',
            roles={'target': 'travellers'},
            params={'tau': settings['tau']},
            laws=lambda s: [UpdateLaw(s.target, self._infect)],
        )
        recovery = Interaction(
            'recovery',
            roles={'target': 'travellers'},
            params={'days': settings['days']},
            laws=lambda s: [UpdateLaw(s.target, self._recover)],
        )
        travel = MovementInteraction('travel', target='travellers', accept=self._get_step, params={'m': settings['m']})
        return System(self.label, elements=[group], interactions=[infection, recovery, travel], space=space)

    def _build_system(self) -> System:
        """Return the system of the compartments, or of the travellers in the mode `'agents'`."""
        if self.mode == 'agents':
            return self._get_travellers(AGENTS | dict(self.mode_params or {}))
        species = {'S': self.susceptible, 'I': self.infected, 'R': self.recovered}
        interactions = [
            InfectionInteraction('infection', susceptible='S', infected='I', beta=self.beta, mode=self.mode),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=self.gamma, mode=self.mode),
        ]
        return System(
            self.label,
            elements=[NonnegativeElement(name, x=amount) for name, amount in species.items()],
            interactions=interactions,
        )


class SISSystem(ReactionNetworkSystem):
    """An infection without immunity, where the recovered become susceptible again.

    The disease is endemic.

    Above the threshold `beta N > gamma`, the infected settle at `I = N - gamma / beta`, and below it they die out. The
    system has the compartments `S` and `I`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        susceptible:
            The initial number of susceptible individuals.

        infected:
            The initial number of infected individuals.

        beta:
            The infection rate per susceptible-infected pair.

        gamma:
            The recovery rate.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Kermack and McKendrick 1932
        - Argun et al. 2021
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import SISSystem
        >>> [element.label for element in SISSystem().prepare().system_.elements]
        ['S', 'I']
    """

    _horizon = np.arange(101.0)

    _topics = ('compartments', 'ode', 'jump', 'endemic')

    def __init__(
        self,
        *,
        susceptible: float = 990.0,
        infected: float = 10.0,
        beta: float = 0.0003,
        gamma: float = 0.1,
        mode: str = 'rate',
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
            label=label,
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
        self.susceptible = susceptible
        self.infected = infected
        self.beta = beta
        self.gamma = gamma
        self.mode = mode

    def _get_species(self) -> dict[str, float]:
        """Return the initial numbers of susceptible and infected individuals."""
        return {'S': self.susceptible, 'I': self.infected}

    def _get_interactions(self) -> list[ReactionInteraction]:
        """Return the infection and the recovery to susceptible.

        They are the interactions of an infection without immunity.

        Returns:
            interactions:
                The infection and the recovery.
        """
        return [
            InfectionInteraction(
                'infection',
                susceptible='S',
                infected='I',
                beta=self.beta,
                mode=self.mode,
            ),
            RecoveryInteraction('recovery', infected='I', recovered='S', gamma=self.gamma, mode=self.mode),
        ]


class SIRSSystem(ReactionNetworkSystem):
    """An epidemic whose immunity wanes.

    The epidemic returns in damped waves to an endemic equilibrium.

    The equilibrium has `S = gamma / beta` susceptible and `I = xi (N - S) / (gamma + xi)` infected. The system has the
    compartments `S`, `I`, and `R`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        susceptible:
            The initial number of susceptible individuals.

        infected:
            The initial number of infected individuals.

        recovered:
            The initial number of recovered individuals.

        beta:
            The infection rate per susceptible-infected pair.

        gamma:
            The recovery rate.

        xi:
            The rate at which immunity wanes.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Kermack and McKendrick 1932
        - Argun et al. 2021

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import SIRSSystem
        >>> SIRSSystem(xi=0.1).prepare().system_.interactions[-1].xi
        0.1
    """

    _horizon = np.arange(301.0)

    _topics = ('compartments', 'ode', 'jump', 'endemic', 'waning immunity')

    def __init__(
        self,
        *,
        susceptible: float = 990.0,
        infected: float = 10.0,
        recovered: float = 0.0,
        beta: float = 0.0003,
        gamma: float = 0.1,
        xi: float = 0.02,
        mode: str = 'rate',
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
            label=label,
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
        self.susceptible = susceptible
        self.infected = infected
        self.recovered = recovered
        self.beta = beta
        self.gamma = gamma
        self.xi = xi
        self.mode = mode

    def _get_species(self) -> dict[str, float]:
        """Return the initial numbers of susceptible, infected, and recovered individuals."""
        return {'S': self.susceptible, 'I': self.infected, 'R': self.recovered}

    def _get_interactions(self) -> list[ReactionInteraction]:
        """Return the infection, the recovery, and the loss of immunity.

        They are the interactions of an epidemic whose immunity wanes.

        Returns:
            interactions:
                The infection, the recovery, and the loss of immunity.
        """
        return [
            InfectionInteraction(
                'infection',
                susceptible='S',
                infected='I',
                beta=self.beta,
                mode=self.mode,
            ),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=self.gamma, mode=self.mode),
            ImmunityLossInteraction('waning', recovered='R', susceptible='S', xi=self.xi, mode=self.mode),
        ]


class ZombieOutbreakSystem(ReactionNetworkSystem):
    """The outbreak of zombies of Munz et al.

    The dead rise again and humans are eventually overrun.

    Humans `S` are born at the rate `birth` and die naturally at the rate `delta`. A zombie `Z` bites a human at the
    rate `beta S Z`, and humans destroy zombies at the rate `alpha S Z`. The dead and destroyed `R` rise as zombies at
    the rate `zeta`. Without births the total `S + Z + R` is conserved, and with resurrection the only stable state is
    the doomsday state without humans, whatever the initial numbers, whenever `beta > alpha`. The system has the
    compartments `S`, `Z`, and `R`.

    `simulate()` runs to time 10 in frames 0.05 apart by default.

    Args:
        susceptible:
            The initial number of humans.

        zombies:
            The initial number of zombies.

        removed:
            The initial number of dead and destroyed.

        birth:
            The birth rate of humans.

        beta:
            The rate at which zombies turn humans.

        alpha:
            The rate at which humans destroy zombies.

        delta:
            The rate of natural death of humans.

        zeta:
            The rate at which the removed rise as zombies.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Munz et al. 2009
        - Raman 2021

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ZombieOutbreakSystem
        >>> [element.label for element in ZombieOutbreakSystem().prepare().system_.elements]
        ['S', 'Z', 'R']
    """

    _horizon = np.arange(201) * 0.05

    _topics = ('compartments', 'ode', 'jump', 'outbreak', 'zombies')

    def __init__(
        self,
        *,
        susceptible: float = 500.0,
        zombies: float = 1.0,
        removed: float = 0.0,
        birth: float = 0.0,
        beta: float = 0.0095,
        alpha: float = 0.005,
        delta: float = 0.0001,
        zeta: float = 0.0001,
        mode: str = 'rate',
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
            label=label,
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
        self.susceptible = susceptible
        self.zombies = zombies
        self.removed = removed
        self.birth = birth
        self.beta = beta
        self.alpha = alpha
        self.delta = delta
        self.zeta = zeta
        self.mode = mode

    def _get_species(self) -> dict[str, float]:
        """Return the initial numbers of humans, zombies, and removed."""
        return {'S': self.susceptible, 'Z': self.zombies, 'R': self.removed}

    def _get_interactions(self) -> list[ReactionInteraction]:
        """Return the interactions of the outbreak.

        They are the bites, the destruction, the deaths, the resurrections, and the births.

        Returns:
            interactions:
                The reactions of the outbreak.
        """
        mode = self.mode
        return [
            InfectionInteraction(
                'bites',
                susceptible='S',
                infected='Z',
                beta=self.beta,
                mode=self.mode,
            ),
            ReactionInteraction(
                'destruction',
                reactants={('Z', 'x'): 1},
                products={('R', 'x'): 1},
                modifiers={('S', 'x'): 1},
                k=self.alpha,
                mode=mode,
            ),
            ReactionInteraction(
                'death',
                reactants={('S', 'x'): 1},
                products={('R', 'x'): 1},
                k=self.delta,
                mode=mode,
            ),
            ReactionInteraction(
                'resurrection',
                reactants={('R', 'x'): 1},
                products={('Z', 'x'): 1},
                k=self.zeta,
                mode=mode,
            ),
            ReactionInteraction('birth', products={('S', 'x'): 1}, k=self.birth, mode=mode),
        ]
