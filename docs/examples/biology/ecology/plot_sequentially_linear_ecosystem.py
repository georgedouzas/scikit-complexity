"""
# Sequentially linear ecosystem

Between extinctions the abundances follow linear dynamics on the network of influences, and approach its dominant
eigenvector. When a species falls below the extinction threshold it is replaced by a species with random influences,
which changes the network and starts a new linear stretch. Bursts of extinctions give way to long quiet periods.
"""

# %%
# The example builds `SequentiallyLinearEcosystemSystem` with 60 species that read 4 species each. The observer saves
# every step with the default blueprint, whose primary view is the network of influences colored by the abundances.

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
from skcomplex.components.laws.utils import edge, neighbors, node, reduction, where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state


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
    """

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
        species = context.get_value(self.species)
        grown = species.x + context.get_value('rate') * neighbors(
            species.other.x,
            weights=context.get_value(f'{self.influences}.w'),
        )
        kept = where(grown > 0, grown, 0)
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=species.x, update=kept / reduction(kept))]


class SequentiallyLinearEcosystemSystem(BaseSystem):
    """An ecosystem with linear dynamics between extinctions that rewrite its network.

    Every species reads `k` random species through influences of random sign and strength, and grows linearly with their
    abundances. Between extinctions the dynamics is linear, so the abundances approach the dominant eigenvector of the
    current network. A species whose abundance falls below `threshold` goes extinct with its influences, and a new
    species with `k` random influences takes its place, which changes the network and starts a new linear stretch.
    Extinctions come in bursts separated by quiet periods. The system has the abundances `species.x` and ages
    `species.age` of the variable group `species` and the strengths `influences.w` of the variable group `influences` on
    the edges.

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
    """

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
        for species in range(self.n_species):
            others = rng.choice(np.delete(np.arange(self.n_species), species), size=self.k, replace=False)
            graph.add_edges_from((species, int(other)) for other in others)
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
            space=space.get_cells('edges'),
        )
        return System(
            self.label,
            components=[
                species,
                influences,
                LinearGrowthInteraction('growth', species='species', influences='influences', rate=self.rate),
                EdgeDrawInteraction('draw', among='species'),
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
                    constants={'threshold': self.threshold},
                ),
            ],
        )

    def _get_extinction(self, s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the replacement of a species whose abundance falls below `threshold` by a new species."""
        replace = {
            'probability': where(s.get_value('species.x', at='i') < s.get_value('threshold'), 1, 0),
            'change': {
                node(s.get_value('species', at='i')): -1,
                edge(s.get_value('species', at='created'), s.get_value('species', at='j')): self.k,
            },
        }
        return [DynamicLaw(jumps={'replace': replace})]


SYSTEM = 'sequentially_linear_ecosystem'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SequentiallyLinearEcosystemSystem(random_state=1).prepare().simulate(observers=[observer], horizon=299)

# %%
# Extinctions and the turnover of the network
# -------------------------------------------
# The species of age 0 count the extinctions of the previous step. Their cumulative number should rise in steps,
# steep early and flatter later, while the abundances stay normalised and dominated by a few species.

extinctions = np.nansum(trajectory.get_values('species.age')[1:] == 0, axis=1)
abundances = np.sort(np.nan_to_num(trajectory.get_values('species.x')[-1]))[::-1]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.step(trajectory.times[1:], np.cumsum(extinctions))
left.set_xlabel('step')
left.set_ylabel('cumulative extinctions')
left.set_title(f'{extinctions[:100].sum()} early and {extinctions[200:].sum()} late extinctions')
right.semilogy(abundances[abundances > 0], 'o')
right.set_xlabel('rank')
right.set_ylabel('abundance')
right.set_title(f'Abundances sum to {abundances.sum():.3f}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the ecosystem settles after bursts of extinctions.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run(system, until, dt):
    """Return the trajectory of a system run with its tuned solver and a fixed seed."""
    return _simulate(system, until=until, dt=dt, random_state=1)


check_system(SequentiallyLinearEcosystemSystem(random_state=1))

# Check that abundances stay normalised and extinctions grow rarer as the network settles.
trajectory = _run(SequentiallyLinearEcosystemSystem(random_state=1), 300, 1.0)
extinctions = np.nansum(trajectory.get_values('species.age')[1:] == 0, axis=1)
assert np.allclose(np.nansum(trajectory.get_values('species.x')[-1]), 1.0, atol=0.05)
assert extinctions[:100].sum() > extinctions[200:].sum()
assert all(trajectory.get_network(frame).nodes.size == 60 for frame in (0, 150, 300))
assert '\nReferences:\n' in str(SequentiallyLinearEcosystemSystem.__doc__)
