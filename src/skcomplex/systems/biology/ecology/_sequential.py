"""A sequentially linear ecosystem.

It is linear between extinctions that rewrite its network.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import neighbors, reduction, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ..common.networks import EdgeDrawInteraction, WeightedEdgeElement


class AbundanceElement(Element):
    """Species of an ecosystem with its relative abundance and its age.

    The extinction of its system removes it below a threshold.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The relative abundance.

        age:
            The number of steps since the species appeared.

        space:
            The network whose nodes hold one species each, or `None` for one species.

    Examples:
        >>> from skcomplex.systems.biology.ecology import AbundanceElement
        >>> AbundanceElement('species').x
        0.01
    """

    _visual = ('sites', {'states': ['x']})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.01,
        age: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.age = age


class InfluenceEdgeElement(WeightedEdgeElement):
    """Influence of one species on another, hidden from the drawing."""

    _visual = ('sites', {'states': []})


class LinearGrowthInteraction(Interaction):
    """Linear growth of every species by the abundances of the species it reads.

    The abundances are normalised to one.

    Every species grows by `rate` times the sum of the abundances of the species it reads weighted by the strengths `w`
    of the influences, its abundance stays nonnegative, and the abundances are normalised to sum to one.

    Args:
        label:
            The label of the interaction.

        species:
            The path of the group of species on the nodes.

        influences:
            The path of the variable group on the edges.

        rate:
            The growth per step per unit of influence.

    Examples:
        >>> from skcomplex.systems.biology.ecology import LinearGrowthInteraction
        >>> LinearGrowthInteraction('growth', species='species', influences='influences').rate
        0.2
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        species: Role,
        influences: Role,
        rate: Annotated[float, RealSet.open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.species = species
        self.influences = influences
        self.rate = rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the linear growth and the normalisation of the abundances.

        Args:
            context:
                The namespace with `context.species` and `context.influences`.
        """
        super()._prepare(context)
        species = context.species
        grown = species.x + context.rate * neighbors(species.other.x, weights=context.influences.w)
        kept = where(grown > 0, grown, 0)
        self.laws_: list[BaseLaw] = [UpdateLaw(species.x, kept / reduction(kept))]


class SequentiallyLinearEcosystemSystem(BaseSystem):
    """An ecosystem with linear dynamics between extinctions that rewrite its network.

    Every species reads `k` random species through influences of random sign and strength, and grows linearly with their
    abundances. Between extinctions the dynamics is linear, so the abundances approach the dominant eigenvector of the
    current network. A species whose abundance falls below `threshold` goes extinct with its influences, and a new
    species with `k` random influences takes its place, which changes the network and starts a new linear stretch.
    Extinctions come in bursts separated by quiet periods. The system has the abundances `species.x` and ages
    `species.age` of the variable group `species` and the strengths `influences.w` of the variable group `influences` on
    the edges.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        n_species:
            The number of species.

        k:
            The number of species every species reads.

        rate:
            The growth per step per unit of influence.

        threshold:
            The abundance below which a species goes extinct.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network and of the initial strengths.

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
        - Thurner et al. 2018
        - Thurner, Klimek, and Hanel 2010

    Examples:
        >>> from skcomplex.systems.biology.ecology import SequentiallyLinearEcosystemSystem
        >>> system = SequentiallyLinearEcosystemSystem(n_species=10, random_state=1)
        >>> [component.label for component in system.prepare().system_.elements]
        ['species', 'influences']
    """

    _horizon = np.arange(301.0)

    _topics = ('adaptive network', 'extinction', 'diversity', 'linear dynamics', 'stochastic map')

    def __init__(
        self,
        *,
        n_species: int = 60,
        k: int = 4,
        rate: float = 0.2,
        threshold: float = 0.001,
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
        self.rate = rate
        self.threshold = threshold

    def _build_system(self) -> System:
        """Return the system of an ecosystem."""
        rng = check_random_state(self.random_state)
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.n_species))
        for node in range(self.n_species):
            others = rng.choice(np.delete(np.arange(self.n_species), node), size=self.k, replace=False)
            graph.add_edges_from((node, int(other)) for other in others)
        space = NetworkSpace(graph)
        edges = graph.number_of_edges()
        species = AbundanceElement(
            'species',
            x=np.full(self.n_species, 1 / self.n_species),
            space=space,
        )
        influences = InfluenceEdgeElement(
            'influences',
            w=rng.uniform(-1, 1, edges),
            fresh=np.zeros(edges),
            space=space,
            on='edges',
        )
        return System(
            self.label,
            elements=[species, influences],
            interactions=[
                LinearGrowthInteraction('growth', species='species', influences='influences', rate=self.rate),
                EdgeDrawInteraction('draw', among='species'),
                Interaction(
                    'ageing',
                    roles={'target': 'species'},
                    laws=lambda s: [UpdateLaw(s.target.age, s.target.age + 1, increment=True)],
                ),
                Interaction(
                    'extinction',
                    roles={'nodes': 'species'},
                    laws=self._get_extinction,
                    along='edges',
                    params={'threshold': self.threshold},
                ),
            ],
        )

    def _get_extinction(self, s: SimpleNamespace) -> list[BaseLaw]:
        """Return the replacement of a species whose abundance falls below `threshold` by a new species."""
        extinct = where(s.source.x < s.threshold, 1, 0)
        return [UpdateLaw(None, extinct, request='replace-node', request_params={'edges': self.k})]
