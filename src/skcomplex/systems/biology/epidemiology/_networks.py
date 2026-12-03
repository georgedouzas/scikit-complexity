"""Epidemiology systems: infection on networks.

The infection is in the mean-field limit and between subpopulations.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import laplacian, reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ...general.dynamics import NetworkDynamicalSystem
from ...general.dynamics.types import Equations

MIN_NODES = 3
COMPARTMENTS = ('sis', 'sir')


class DegreeClassElement(Element):
    """Infected density of the nodes of one degree, in heterogeneous mean field.

    A node of degree `k` recovers at rate 1 and is infected at rate `lam k Theta`, where
    `Theta = sum_k k P(k) rho_k / <k>` is the probability that an edge points to an infected node, a total over the
    degree classes, so `d rho_k / dt = -rho_k + lam k (1 - rho_k) Theta`. The classes are the members of a group, and
    the recovery and the infection are interactions of the group, which `HeterogeneousMeanFieldSISSystem` adds.
    `DegreeClassInfectionInteraction` holds the degree and its probability of every class.

    Args:
        label:
            The label of the class or the group of classes.

        rho:
            The initial infected density.

        n_members:
            The number of degree classes, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import DegreeClassElement
        >>> DegreeClassElement('network', rho=[0.1, 0.2], n_members=2).n_members
        2
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.01,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.rho = rho


class DegreeClassInfectionInteraction(Interaction):
    """Infection of the degree classes of an uncorrelated network, in heterogeneous mean field.

    A susceptible node of degree `k` meets an infected neighbour through one of its `k` edges, and an edge ends at a
    node of degree `k'` with the probability `k' P(k') / <k>`. Under `'sis'` the classes hold the infected density
    `rho`, and `d rho_k / dt = beta k (1 - rho_k) Theta` with `Theta = sum_k' k' P(k') rho_k' / <k>`. Under `'sir'`
    they hold the densities `s` and `i`, an infected neighbour of degree `k'` has `k' - 1` contacts left to infect
    through, and `d i_k / dt = -d s_k / dt = beta k s_k sum_k' (k' - 1) P(k') i_k' / <k>`. The degree `k` and its
    probability `P` are one value per class.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of degree classes.

        beta:
            The rate of transmission along one edge.

        k:
            The degree of every class.

        P:
            The probability `P(k)` of the degree of every class.

        compartments:
            `'sis'` for classes that hold `rho`, or `'sir'` for classes that hold `s` and `i`.

    Raises:
        ValidationError:
            The compartments are unknown.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import DegreeClassInfectionInteraction
        >>> DegreeClassInfectionInteraction('infection', target='network', k=[1.0, 2.0], P=[0.5, 0.5]).compartments
        'sis'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
        P: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        compartments: str = 'sis',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.k = k
        self.P = P
        self.compartments = compartments

    def _check(self) -> None:
        """Raise an error for unknown compartments.

        Raises:
            ValidationError:
                The compartments are unknown.
        """
        super()._check()
        if self.compartments not in COMPARTMENTS:
            error_msg = (
                f'The compartments of {type(self).__name__} {self.label!r} are {self.compartments!r}. Use one of '
                f'{", ".join(COMPARTMENTS)}.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the infection of every degree class by the classes its edges end at.

        Args:
            context:
                The namespace of the classes and the parameters.
        """
        super()._prepare(context)
        member = context.target
        weight = context.k * context.P
        if self.compartments == 'sis':
            share = reduction(weight * member.rho, over=member) / reduction(weight, over=member)
            self.laws_ = [RateLaw(member.rho, context.beta * context.k * (1 - member.rho) * share)]
            return
        share = reduction(weight * (context.k - 1) * member.i / context.k, over=member) / reduction(weight, over=member)
        infection = context.beta * context.k * member.s * share
        self.laws_ = [RateLaw(member.i, infection), RateLaw(member.s, -infection)]


class HeterogeneousMeanFieldSISSystem(BaseSystem):
    """The SIS epidemic on a power-law network, in heterogeneous mean field.

    The degrees run from `k_min` to `k_max` with `P(k) ~ k^-exponent`. The infection persists above the epidemic
    threshold `lam_c = <k> / <k^2>`, which vanishes on scale-free networks as `k_max` grows, and dies out below it. The
    system has the densities `network.rho` of the degree classes from `k_min` to `k_max`, members of the group
    `network`.

    Args:
        exponent:
            The exponent of the degree distribution.

        k_min:
            The smallest degree.

        k_max:
            The largest degree.

        lam:
            The spreading rate, the ratio of the infection and recovery rates.

        rho:
            The initial infected density of every class.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Pastor-Satorras and Vespignani 2001
        - Pastor-Satorras et al. 2015

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import HeterogeneousMeanFieldSISSystem
        >>> HeterogeneousMeanFieldSISSystem(k_min=2, k_max=5).prepare().system_.elements[0].n_members
        4
    """

    _topics = ('network', 'mean field', 'ode', 'epidemic threshold', 'scale-free')

    def __init__(
        self,
        *,
        exponent: float = 2.5,
        k_min: int = 3,
        k_max: int = 30,
        lam: float = 0.2,
        rho: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 50.0,
        dt: float | None = 0.5,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.exponent = exponent
        self.k_min = k_min
        self.k_max = k_max
        self.lam = lam
        self.rho = rho

    @staticmethod
    def _get_recovery(namespace: SimpleNamespace) -> Expression:
        """Return the recovery `-rho_k` of a degree class at rate 1."""
        return -namespace.target.rho

    def _build_system(self) -> System:
        """Return the system of the SIS epidemic on a network with power-law degrees."""
        degrees = np.arange(self.k_min, self.k_max + 1, dtype=float)
        weights = degrees**-self.exponent / np.sum(degrees**-self.exponent)
        classes = DegreeClassElement('network', rho=self.rho, n_members=len(degrees))
        interactions = [
            Interaction(
                'recovery',
                roles={'target': 'network'},
                laws=lambda s: [RateLaw(s.target.rho, -s.target.rho)],
            ),
            DegreeClassInfectionInteraction('infection', target='network', beta=self.lam, k=degrees, P=weights),
        ]
        return System(self.label, elements=[classes], interactions=interactions)


class MetapopulationSystem(NetworkDynamicalSystem):
    """SIR epidemics in subpopulations at the nodes of a network.

    Individuals who travel link the subpopulations.

    The infection starts in the first node and spreads to the others with the travellers. The total number of
    individuals stays constant. The system has the compartments `cities.S`, `cities.I`, and `cities.R`, one value per
    node.

    Args:
        graph:
            The NetworkX graph, or `None` for a Barabási-Albert graph of `n_nodes` nodes drawn from `random_state`.

        n_nodes:
            The number of nodes of the Barabási-Albert graph drawn when no graph is given.

        population:
            The initial number of individuals of every node.

        infected:
            The initial number of infected individuals in the first node.

        beta:
            The infection rate.

        gamma:
            The recovery rate.

        D:
            The rate at which an individual hops along one edge.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Colizza, Pastor-Satorras, and Vespignani 2007
        - Pastor-Satorras et al. 2015

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.biology.epidemiology import MetapopulationSystem
        >>> MetapopulationSystem(graph=nx.path_graph(4), until=0.0).prepare().simulate().get_values('cities.S').shape
        (1, 4)
    """

    _topics = ('network', 'metapopulation', 'reaction-diffusion', 'ode', 'field')

    def __init__(
        self,
        *,
        graph: object = None,
        n_nodes: int = 30,
        population: float = 1000.0,
        infected: float = 10.0,
        beta: float = 0.3,
        gamma: float = 0.1,
        D: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 150.0,
        dt: float | None = 1.0,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='cities',
            label=label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.graph = graph
        self.n_nodes = n_nodes
        self.population = population
        self.infected = infected
        self.beta = beta
        self.gamma = gamma
        self.D = D

    def _check(self) -> None:
        """Raise an error for a number of nodes the Barabási-Albert graph cannot take.

        Raises:
            ValidationError:
                No graph is given and the number of nodes is below 3.
        """
        super()._check()
        if self.graph is None and (not isinstance(self.n_nodes, int) or self.n_nodes < MIN_NODES):
            error_msg = (
                f'{type(self).__name__} {self.label!r}: n_nodes is {self.n_nodes!r}. Give an integer of at least 3.'
            )
            raise ValidationError(error_msg)

    def _get_graph(self) -> nx.Graph:
        """Return the given graph, or a Barabási-Albert graph of `n_nodes` nodes drawn from the random state."""
        if self.graph is None:
            return nx.barabasi_albert_graph(self.n_nodes, 2, seed=check_random_state(self.random_state))
        graph: nx.Graph = self.graph
        return graph

    def _get_states(self) -> dict[str, object]:
        """Return the compartments, the infected ones in the first node."""
        size = self.n_nodes if self.graph is None else nx.number_of_nodes(self.graph)
        sick = np.zeros(size)
        sick[0] = self.infected
        return {'S': np.full(size, self.population) - sick, 'I': sick, 'R': np.zeros(size)}

    def _get_parameters(self) -> dict[str, object]:
        """Return the rates."""
        return {'beta': self.beta, 'gamma': self.gamma, 'D': self.D}

    def _get_equations(self) -> Equations:
        """Return the infections, recoveries, and hops of every node."""
        return {
            'S': lambda s: -self._get_infections(s) + s.D * laplacian(s.target.S),
            'I': lambda s: (self._get_infections(s) - s.gamma * s.target.I + s.D * laplacian(s.target.I)),
            'R': lambda s: s.gamma * s.target.I + s.D * laplacian(s.target.R),
        }

    @staticmethod
    def _get_infections(s: SimpleNamespace) -> Expression:
        """Return the new infections per unit time of a node."""
        cities = s.target
        return s.beta * cities.S * cities.I / (cities.S + cities.I + cities.R)
