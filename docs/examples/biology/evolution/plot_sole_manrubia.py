"""
# Solé-Manrubia extinctions

Every species depends on a few others through couplings of random sign. When the couplings drift and the field of a
species turns negative it goes extinct, the species that depend on it lose a coupling, and extinctions spread in
avalanches. New species fill the empty niches, so the number of species stays constant while the network turns over.
"""

# %%
# The example builds `SoleManrubiaSystem` with 100 species of 5 dependencies each. The observer saves every step with
# the default blueprint, whose primary view is the network of the species, colored by their age, so recent replacements
# are dark.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.networks import EdgeDrawInteraction, WeightedEdgeElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge, neighbors, node, where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state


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
    """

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
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=context.get_value(f'{self.species}.h'),
                update=neighbors(1, weights=context.get_value(f'{self.couplings}.w')),
            ),
        ]


class SoleManrubiaSystem(BaseSystem):
    """The ecosystem of Solé and Manrubia.

    Its species go extinct when their dependencies turn against them.

    Every species depends on `k` species through couplings drawn from `[-1, 1]`, and its field is the sum of these
    couplings. The couplings drift at random. A species whose field turns negative goes extinct, the species that depend
    on it lose a coupling, and their fields may turn negative in turn, so extinctions come in avalanches with a broad
    distribution of sizes. A new species with `k` random dependencies replaces every extinct one. The system has the
    fields `species.h` and ages `species.age` of the variable group `species` and the couplings `couplings.w` of the
    variable group `couplings` on the edges.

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
    """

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
        for species in range(self.n_species):
            others = rng.choice(np.delete(np.arange(self.n_species), species), size=self.k, replace=False)
            graph.add_edges_from((species, int(other)) for other in others)
        space = NetworkSpace(graph).prepare()
        edges = graph.number_of_edges()
        couplings = rng.uniform(-1, 1, edges)
        sources, _ = space.edges_[None]
        fields = np.bincount(sources, weights=couplings, minlength=self.n_species)
        species = TaxonElement('species', h=fields, space=space)
        edge_group = CouplingEdgeElement(
            'couplings',
            w=couplings,
            fresh=np.zeros(edges),
            space=space.get_cells('edges'),
        )
        return System(
            self.label,
            components=[
                species,
                edge_group,
                DependencyFieldInteraction('field', species='species', couplings='couplings'),
                EdgeDrawInteraction('drift', among='species', noise=self.noise),
                Interaction(
                    'ageing',
                    laws=lambda s: [
                        DynamicLaw(target=s.get_value('species.age'), increment=s.get_value('species.age') + 1),
                    ],
                ),
                Interaction(
                    'extinction',
                    space=CellSpace(kind='pairs'),
                    roles={'created': 'species'},
                    laws=self._get_extinction,
                ),
            ],
        )

    def _get_extinction(self, s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the replacement of a species whose field turns negative by a new species."""
        replace = {
            'probability': where(s.get_value('species.h', at='i') < 0, 1, 0),
            'change': {
                node(s.get_value('species', at='i')): -1,
                edge(s.get_value('species', at='created'), s.get_value('species', at='j')): self.k,
            },
        }
        return [DynamicLaw(jumps={'replace': replace})]


SYSTEM = 'sole_manrubia'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SoleManrubiaSystem(random_state=1).prepare().simulate(observers=[observer], horizon=299)

# %%
# Sizes of the extinction avalanches
# ----------------------------------
# A new species has age 0, so the species of age 0 count the extinctions of the previous step. After the first
# collapse of the random initial ecosystem, quiet steps should alternate with avalanches of several species, with a
# broad distribution of sizes.

sizes = np.nansum(trajectory.get_values('species.age')[1:] == 0, axis=1)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.bar(trajectory.times[1:], sizes, width=1.0)
left.set_xlabel('step')
left.set_ylabel('extinctions')
left.set_title('Quiet steps and avalanches')
values, counts = np.unique(sizes[50:][sizes[50:] > 0], return_counts=True)
right.loglog(values, counts / counts.sum(), 'o')
right.set_xlabel('avalanche size')
right.set_ylabel('frequency')
right.set_title(f'{np.count_nonzero(sizes[50:] == 0)} quiet steps after step 50')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and extinct species are replaced while extinctions come in
# avalanches of several species.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt):
    """Return the trajectory of a system run with its tuned solver and a fixed seed it does not hold."""
    params = system.get_params(deep=False)
    if 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=1)
    return system.prepare().simulate(_frames(until, dt))


check_system(SoleManrubiaSystem(random_state=1))
assert '\nReferences:\n' in str(SoleManrubiaSystem.__doc__)
run = _run(SoleManrubiaSystem(random_state=1), 200, 1.0)
sizes = np.nansum(run.get_values('species.age')[1:] == 0, axis=1)
assert all(run.get_network(frame).nodes.size == 100 for frame in (0, 100, 200))
assert sizes.sum() > 50
assert sizes[100:].max() > 1
assert np.count_nonzero(sizes[100:] == 0) > 10
