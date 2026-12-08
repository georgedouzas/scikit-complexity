"""Evolution systems on changing networks.

They cover autocatalytic sets and the extinctions of Solé and Manrubia.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import both, draw, mod, neighbors, reduction, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ..common.networks import EdgeDrawInteraction, WeightedEdgeElement

NETWORKS = ('evolving', 'fixed')


class ChemicalElement(Element):
    """Molecular species of a pool whose population grows with its catalysts.

    The relative population grows with the populations of its catalysts under an `AutocatalyticGrowthInteraction`.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The relative population.

        tie:
            The random key that breaks ties between the least populated species.

        fresh:
            Whether the species appeared at the previous graph update.

        space:
            The network whose nodes hold one species each, or `None` for one species.

    Examples:
        >>> from skcomplex.systems.biology.evolution import ChemicalElement
        >>> ChemicalElement('species').tie
        0.5
    """

    _visual = ('sites', {'states': ['x']})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        tie: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.5,
        fresh: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.tie = tie
        self.fresh = fresh


class AutocatalyticGrowthInteraction(Interaction):
    """Catalytic growth of the species of a pool and the replacement of the least populated one.

    The populations follow the catalytic network: every species gains `h` times the populations of the species that
    catalyse it, and the populations are normalised, so they approach the Perron eigenvector of the network. Every
    `period` steps the least populated species, with ties broken at random, is replaced by a new species with `k`
    random catalysts, and every species catalyses the new one with probability `p`. Without updates the network stays
    fixed, and only the populations change. The species are a `ChemicalElement`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species on the nodes.

        k:
            The number of catalysts of a new species.

        h:
            The growth of a step from the catalysts.

        p:
            The probability of every catalytic link of a new species.

        period:
            The number of steps between two graph updates.

        updates:
            Whether the least populated species is replaced every `period` steps, or the network stays fixed.

    Examples:
        >>> from skcomplex.systems.biology.evolution import AutocatalyticGrowthInteraction
        >>> AutocatalyticGrowthInteraction('growth', target='species', k=2).k
        2
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: int = 1,
        h: Annotated[float, RealSet.open(0, oo)] = 0.5,
        p: Annotated[float, RealSet.closed(0, 1)] = 0.02,
        period: Annotated[float, RealSet.open(0, oo)] = 10.0,
        updates: bool = True,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.h = h
        self.p = p
        self.period = period
        self.updates = updates

    @staticmethod
    def _get_fresh(node: SimpleNamespace) -> object:
        """Return the weight of a candidate catalysed species, 1 for the new species and 0 otherwise."""
        return node.fresh

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the catalytic growth and, with updates, the replacement of the least populated species.

        The replacement happens at every graph update.

        Args:
            context:
                The namespace of the group of species.
        """
        super()._prepare(context)
        s = context.target
        grown = s.x + context.h * neighbors(s.other.x) + 1e-6
        if not self.updates:
            self.laws_: list[BaseLaw] = [UpdateLaw(s.x, grown / reduction(grown))]
            return
        key = s.x + 1e-9 * s.tie
        update = mod(context.t, context.period) > context.period - 3 / 2
        least = where(both(key <= reduction(key, kind='min'), update), 1, 0)
        newcomer = where(reduction(s.fresh) > 1 / 2, 1, 0) * (1 - s.fresh)
        self.laws_ = [
            UpdateLaw(s.x, grown / reduction(grown)),
            UpdateLaw(s.tie, draw('tie', 'uniform')),
            UpdateLaw(s.fresh, 0),
            UpdateLaw(None, least, request='add-node', request_params={'edges': self.k}),
            UpdateLaw(None, least, request='remove-node'),
            UpdateLaw(None, context.p * newcomer, request='add-edge', request_params={'toward': self._get_fresh}),
        ]


class TaxonElement(Element):
    """Species of an ecosystem with its field and its age.

    The field is the sum of the couplings of the species it depends on.

    A species whose field is negative goes extinct, and a new species takes its niche.

    Args:
        label:
            The label of the species or of the group of species.

        h:
            The field, the sum of the couplings of its dependencies.

        age:
            The number of steps since the species appeared.

        space:
            The network whose nodes hold one species each, or `None` for one species.

    Examples:
        >>> from skcomplex.systems.biology.evolution import TaxonElement
        >>> TaxonElement('species').h
        1.0
    """

    _visual = ('sites', {'states': ['age']})

    def __init__(
        self,
        label: str,
        *,
        h: float | Array = 1.0,
        age: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.h = h
        self.age = age


class CouplingEdgeElement(WeightedEdgeElement):
    """Coupling of one species to another, hidden from the drawing."""

    _visual = ('sites', {'states': []})


class CatalyticLinkElement(Element):
    """Catalytic link from one species to another, hidden from the drawing."""

    _visual = ('sites', {'states': []})


class CompetingSpeciesView(AgentViewProtocol, Protocol):
    """View of a competing species, with its states as attributes.

    The rules of `CompetingSpeciesElement` read them with checked types.
    """

    x: float
    links: Array


class CompetingSpeciesElement(Element):
    """Species of the competitive Jain-Krishna model.

    It holds a relative population and the signed effects of all species on it.

    The links are the row of the interaction matrix of the species, `M_ij` for every species `j`, between -1 and 1, with
    the degradation `M_ii` between -1 and 0 on the diagonal.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The relative population.

        links:
            The effects of every species on this one, one row of the interaction matrix per member.

        n_members:
            The number of species, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.evolution import CompetingSpeciesElement
        >>> CompetingSpeciesElement('species', x=0.1).x
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        links: float | Array = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.links = links


class CompetitiveSelectionInteraction(Interaction):
    """Population dynamics of signed catalytic interactions.

    The least populated species is replaced at every step.

    Between replacements the relative populations follow Eq. (5.37) of Thurner et al. (2018), `dx_i/dt = f_i` with
    `f_i = sum_j M_ij x_j - x_i phi`, where `phi = sum_jk M_jk x_k` keeps the total at one, except that a species at
    zero stays there while `f_i < 0`. The rule integrates them for the time `duration` by Euler steps of `step`, then
    replaces the least populated species, ties broken at random, by a new one whose links to and from every other
    species are drawn from `[-1, 1]` with the probability `p`, whose degradation is drawn from `[-1, 0]`, and whose
    population starts at `1 / N`.

    Args:
        label:
            The label of the interaction.

        species:
            The path of the group of species.

        p:
            The probability of every link of a new species.

        duration:
            The time of the population dynamics between replacements.

        step:
            The Euler step of the population dynamics.

    Examples:
        >>> from skcomplex.systems.biology.evolution import CompetitiveSelectionInteraction
        >>> CompetitiveSelectionInteraction('selection', species='species', p=0.1).p
        0.1
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        species: Role,
        p: float = 0.05,
        duration: float = 20.0,
        step: float = 0.05,
    ) -> None:
        super().__init__(label)
        self.species = species
        self.p = p
        self.duration = duration
        self.step = step

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the selection, a rule of the whole system.

        Args:
            context:
                The namespace of the system.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._select)]

    def _select(self, system: SystemView) -> None:
        """Run the population dynamics, then replace the least populated species.

        Args:
            system:
                The system.
        """
        species = cast(list[CompetingSpeciesView], system.get_agents(self.species))
        matrix = np.array([np.asarray(item.links, dtype=float) for item in species])
        populations = self._relax(matrix, np.array([item.x for item in species]))
        size = len(species)
        weakest = np.flatnonzero(populations <= populations.min() + 1e-12)
        k = int(system.random_state.choice(weakest))
        drawn = system.random_state.uniform(-1, 1, (2, size)) * (
            system.random_state.random((2, size)) < system.get_parameter('p')
        )
        matrix[k, :], matrix[:, k] = drawn[0], drawn[1]
        matrix[k, k] = -system.random_state.random()
        populations[k] = 1 / size
        populations /= populations.sum()
        for index, item in enumerate(species):
            item.x = float(populations[index])
            item.links = matrix[index]

    def _relax(self, matrix: Array, populations: Array) -> Array:
        """Return the populations after the dynamics of Eq.

        (5.37) for the time `duration`.
        """
        x = populations.copy()
        for _ in range(round(self.duration / self.step)):
            drive = matrix @ x
            f = drive - x * drive.sum()
            f[(x <= 0) & (f < 0)] = 0.0
            x = np.clip(x + self.step * f, 0.0, None)
            total = x.sum()
            x = x / total if total > 0 else np.full_like(x, 1 / x.size)
        return x


class DependencyFieldInteraction(Interaction):
    """Field of every species.

    The field is the sum of the couplings `w` of its edges to the species it depends on.

    Args:
        label:
            The label of the interaction.

        species:
            The path of the group of species on the nodes.

        couplings:
            The path of the variable group on the edges.

    Examples:
        >>> from skcomplex.systems.biology.evolution import DependencyFieldInteraction
        >>> DependencyFieldInteraction('field', species='species', couplings='couplings').couplings
        'couplings'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        species: Role,
        couplings: Role,
    ) -> None:
        super().__init__(label)
        self.species = species
        self.couplings = couplings

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the field of every species.

        Args:
            context:
                The namespace with `context.species` and `context.couplings`.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.species.h, neighbors(1, weights=context.couplings.w))]


class SoleManrubiaSystem(BaseSystem):
    """The ecosystem of Solé and Manrubia.

    Its species go extinct when their dependencies turn against them.

    Every species depends on `k` species through couplings drawn from `[-1, 1]`, and its field is the sum of these
    couplings. The couplings drift at random. A species whose field turns negative goes extinct, the species that depend
    on it lose a coupling, and their fields may turn negative in turn, so extinctions come in avalanches with a broad
    distribution of sizes. A new species with `k` random dependencies replaces every extinct one. The system has the
    fields `species.h` and ages `species.age` of the variable group `species` and the couplings `couplings.w` of the
    variable group `couplings` on the edges.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        n_species:
            The number of species.

        k:
            The number of dependencies of every species.

        noise:
            The standard deviation of the drift of every coupling at a step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network and of the initial couplings.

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
        - Solé and Manrubia 1996
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.biology.evolution import SoleManrubiaSystem
        >>> system = SoleManrubiaSystem(n_species=20, random_state=1)
        >>> [component.label for component in system.prepare().system_.elements]
        ['species', 'couplings']
    """

    _horizon = np.arange(301.0)

    _topics = ('adaptive network', 'extinction', 'avalanches', 'coevolution', 'stochastic map')

    def __init__(
        self,
        *,
        n_species: int = 100,
        k: int = 5,
        noise: float = 0.05,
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
        self.n_species = n_species
        self.k = k
        self.noise = noise

    def _build_system(self) -> System:
        """Return the system of the ecosystem of Solé and Manrubia."""
        rng = check_random_state(self.random_state)
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.n_species))
        for node in range(self.n_species):
            others = rng.choice(np.delete(np.arange(self.n_species), node), size=self.k, replace=False)
            graph.add_edges_from((node, int(other)) for other in others)
        space = NetworkSpace(graph).prepare()
        edges = graph.number_of_edges()
        couplings = rng.uniform(-1, 1, edges)
        sources, _ = space.edges_[None]
        fields = np.bincount(sources, weights=couplings, minlength=self.n_species)
        species = TaxonElement('species', h=fields, space=space)
        edge_group = CouplingEdgeElement('couplings', w=couplings, fresh=np.zeros(edges), space=space, on='edges')
        return System(
            self.label,
            elements=[species, edge_group],
            interactions=[
                DependencyFieldInteraction('field', species='species', couplings='couplings'),
                EdgeDrawInteraction('drift', among='species', noise=self.noise),
                Interaction(
                    'ageing',
                    roles={'target': 'species'},
                    laws=lambda s: [UpdateLaw(s.target.age, s.target.age + 1, increment=True)],
                ),
                Interaction('extinction', roles={'nodes': 'species'}, laws=self._get_extinction, along='edges'),
            ],
        )

    def _get_extinction(self, s: SimpleNamespace) -> list[BaseLaw]:
        """Return the replacement of a species whose field turns negative by a new species."""
        return [UpdateLaw(None, where(s.source.h < 0, 1, 0), request='replace-node', request_params={'edges': self.k})]


class JainKrishnaSystem(BaseSystem):
    """The system of Jain and Krishna.

    Selection of the fittest builds autocatalytic sets of molecules.

    The populations of `n` molecular species approach the Perron eigenvector of their catalytic network between graph
    updates, every `period` steps. At every graph update the least populated species is replaced by a new one, linked to
    the others with probability `p`. Once a cycle of catalysts forms by chance, the species it supports win, and the
    autocatalytic set grows until it spans the network, so the number of links and the populated species jump. The
    system has the populations `species.x` of the variable group `species` on the nodes and the variable group `links`
    on the edges, where an edge from `i` to `j` means that `j` catalyses `i`. A given catalytic `matrix` replaces the
    random network, with an edge from `i` to `j` for every nonzero entry `(i, j)`, so its rows are the catalysed species
    and its columns their catalysts, the orientation of `networkx.from_numpy_array`. With `network='fixed'` the network
    keeps its links, and the populations approach the Perron eigenvector of the matrix, the attractor of the linear
    replicator flow of `LinearReplicatorSystem` on the same matrix.

    `simulate()` runs to time 1500 in frames 5 apart by default.

    Args:
        n_species:
            The number of species, which equals the size of a given matrix.

        matrix:
            The catalytic matrix of the initial network, nonzero at `(i, j)` when species `j` catalyses species `i`, or
            `None` to draw a random network with links of probability `p` from `random_state`.

        network:
            Whether the network changes: `'evolving'` to replace the least populated species every `period` steps, or
            `'fixed'` to keep the network and only update the populations.

        p:
            The probability of every catalytic link.

        h:
            The growth of a step from the catalysts.

        period:
            The number of steps between two graph updates.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial network.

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
        - Jain and Krishna 1998
        - Jain and Krishna 2001
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.biology.evolution import JainKrishnaSystem
        >>> round(float(JainKrishnaSystem(n_species=10, random_state=1).prepare().system_.elements[0].x.sum()), 6)
        1.0
        >>> fixed = JainKrishnaSystem(n_species=3, matrix=[[0, 1, 0], [1, 0, 0], [0, 1, 0]], network='fixed')
        >>> fixed.prepare().system_.elements[0].x.tolist()
        [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]
    """

    _horizon = np.arange(301) * 5.0

    _topics = ('adaptive network', 'autocatalytic set', 'Perron eigenvalue', 'origin of life', 'stochastic map')

    def __init__(
        self,
        *,
        n_species: int = 40,
        matrix: Sequence[Sequence[float]] | Array | None = None,
        network: str = 'evolving',
        p: float = 0.02,
        h: float = 0.5,
        period: int = 10,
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
        self.n_species = n_species
        self.matrix = matrix
        self.network = network
        self.p = p
        self.h = h
        self.period = period

    def _check(self) -> None:
        """Raise an error for an unknown network option or a matrix that is not square of size `n_species`.

        Raises:
            ValidationError:
                The network is not `'evolving'` or `'fixed'`, or the matrix is not square or its size differs from the
                number of species, named in the message.
        """
        super()._check()
        if self.network not in NETWORKS:
            error_msg = (
                f'The network of the system JainKrishnaSystem {self.label!r} must be one of '
                f'{", ".join(map(repr, NETWORKS))}, not {self.network!r}.'
            )
            raise ValidationError(error_msg)
        if self.matrix is None:
            return
        shape = np.shape(self.matrix)
        if shape != (self.n_species, self.n_species):
            error_msg = (
                f'The matrix of the system JainKrishnaSystem {self.label!r} must be square of the size n_species '
                f'{self.n_species}, not of shape {shape}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of Jain and Krishna."""
        rng = check_random_state(self.random_state)
        if self.matrix is None:
            graph = nx.gnp_random_graph(self.n_species, self.p, seed=int(rng.integers(2**31)), directed=True)
        else:
            graph = nx.DiGraph()
            graph.add_nodes_from(range(self.n_species))
            graph.add_edges_from(map(tuple, np.argwhere(np.asarray(self.matrix, dtype=float) != 0).tolist()))
        space = NetworkSpace(graph)
        species = ChemicalElement(
            'species',
            x=np.full(self.n_species, 1 / self.n_species),
            tie=rng.random(self.n_species),
            fresh=np.zeros(self.n_species),
            space=space,
        )
        links = CatalyticLinkElement('links', space=space, on='edges')
        growth = AutocatalyticGrowthInteraction(
            'growth',
            target='species',
            k=max(1, round(self.p * self.n_species)),
            h=self.h,
            p=self.p,
            period=float(self.period),
            updates=self.network == 'evolving',
        )
        return System(self.label, elements=[species, links], interactions=[growth])


class CompetitiveJainKrishnaSystem(BaseSystem):
    """The Jain-Krishna model with signed interactions.

    Its surviving species come to cooperate.

    Every link of the interaction matrix is present with the probability `p` and drawn from `[-1, 1]`, and every species
    degrades at a rate drawn from `[-1, 0]`. The populations follow the linear catalytic dynamics with a floor at zero,
    and at every step the least populated species is replaced by a new random one. Selection keeps the species that
    catalyse each other, so once an autocatalytic set forms the links among the surviving species turn mostly positive,
    the emergence of cooperation, and diversity grows until a keystone species is lost. The system has the populations
    `x` and the rows `links` of the interaction matrix of the group `species`.

    `simulate()` runs to time 400 by default, in frames at the default spacing of its form.

    Args:
        n_species:
            The number of species.

        p:
            The probability of every link.

        duration:
            The time of the population dynamics between replacements.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial matrix.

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
        - Jain and Krishna 2002
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.biology.evolution import CompetitiveJainKrishnaSystem
        >>> CompetitiveJainKrishnaSystem(n_species=10, random_state=1).prepare().system_.elements[0].n_members
        10
    """

    _horizon = 400

    _topics = ('autocatalytic set', 'competition', 'cooperation', 'punctuated equilibrium', 'agents')

    def __init__(
        self,
        *,
        n_species: int = 50,
        p: float = 0.05,
        duration: float = 20.0,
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
        self.n_species = n_species
        self.p = p
        self.duration = duration

    def _build_system(self) -> System:
        """Return the system of the Jain-Krishna model with signed interactions."""
        rng = check_random_state(self.random_state)
        matrix = rng.uniform(-1, 1, (self.n_species, self.n_species)) * (
            rng.random((self.n_species, self.n_species)) < self.p
        )
        np.fill_diagonal(matrix, -rng.random(self.n_species))
        species = CompetingSpeciesElement(
            'species',
            x=np.full(self.n_species, 1 / self.n_species),
            links=matrix,
            n_members=self.n_species,
        )
        selection = CompetitiveSelectionInteraction('selection', species='species', p=self.p, duration=self.duration)
        return System(self.label, elements=[species], interactions=[selection])
