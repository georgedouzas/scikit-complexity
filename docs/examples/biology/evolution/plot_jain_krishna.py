"""
# Jain-Krishna autocatalytic networks

Molecular species catalyse each other, and the least populated species is replaced at every graph update by a new one
with random links. For a long time the network stays sparse and few species hold the population. Once a cycle of
catalysts forms by chance it wins the selection, and the autocatalytic set grows until it spans nearly every species.
"""

# %%
# The example builds `JainKrishnaSystem` with 40 species, links of probability 0.02, and a graph update every 10 steps,
# saved every fifth step in 299 frames. The observer uses the default blueprint, whose primary view is the catalytic
# network colored by the population of every species.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, draw, edge, mod, neighbors, node, reduction, where
from skcomplex.components.spaces import BaseSpace, CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state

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
    """

    _draws = True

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

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the catalytic growth and, with updates, the replacement of the least populated species.

        The replacement happens at every graph update.

        Args:
            context:
                The namespace of the group of species.
        """
        super()._prepare(context)
        x, tie = context.get_value(f'{self.target}.x'), context.get_value(f'{self.target}.tie')
        grown = x + context.get_value('h') * neighbors(context.get_value(f'{self.target}.other').x) + 1e-6
        if not self.updates:
            self.laws_: list[DynamicLaw] = [DynamicLaw(target=x, update=grown / reduction(grown))]
            return
        key = x + 1e-9 * tie
        update = mod(context.get_value('time'), context.get_value('period')) > context.get_value('period') - 3 / 2
        least = where(both(key <= reduction(key, kind='min'), update), 1, 0)
        self.laws_ = [
            DynamicLaw(target=x, update=grown / reduction(grown)),
            DynamicLaw(target=tie, update=draw('tie', 'uniform')),
            DynamicLaw(target=context.get_value(f'{self.target}.fresh'), update=0),
            DynamicLaw(jumps={'remove': {'probability': least, 'change': {node(context.get_value(self.target)): -1}}}),
        ]

    def _get_arrival(self, s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the arrival of a new species with `k` random catalysts at every graph update."""
        update = where(mod(s.get_value('time'), self.period) > self.period - 3 / 2, 1, 0)
        new, drawn = s.get_value(self.target, at='created'), s.get_value(self.target, at='j')
        return [DynamicLaw(jumps={'arrive': {'probability': update, 'change': {edge(new, drawn): self.k}}})]

    def _get_catalysis(self, s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the catalytic link of every species to the new species with probability `p`."""
        start, end = s.get_value(self.target, at='i'), s.get_value(self.target, at='j')
        newcomer = where(reduction(start.fresh) > 1 / 2, 1, 0) * (1 - start.fresh)
        link = {'probability': self.p * newcomer, 'change': {edge(start, end): 1}, 'weight': end.fresh}
        return [DynamicLaw(jumps={'link': link})]

    def _get_interactions(self) -> list[Interaction]:
        """Return the interactions that add new species and their catalytic links, with updates."""
        if not self.updates:
            return []
        return [
            Interaction(f'{self.label}_arrival', space=CellSpace(kind='pairs'), laws=self._get_arrival),
            Interaction(f'{self.label}_catalysis', space=CellSpace(kind='pairs'), laws=self._get_catalysis),
        ]


class CatalyticLinkElement(Element):
    """Catalytic link from one species to another, hidden from the drawing."""

    _visual = ('sites', {'states': []})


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
    """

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
        links = CatalyticLinkElement('links', space=space.get_cells('edges'))
        growth = AutocatalyticGrowthInteraction(
            'growth',
            target='species',
            k=max(1, round(self.p * self.n_species)),
            h=self.h,
            p=self.p,
            period=float(self.period),
            updates=self.network == 'evolving',
        )
        return System(self.label, components=[species, links, *growth._get_interactions(), growth])


SYSTEM = 'jain_krishna'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = JainKrishnaSystem(random_state=1).prepare().simulate(observers=[observer], horizon=np.arange(299) * 5.0)

# %%
# The rise of the autocatalytic set
# ---------------------------------
# The Perron eigenvalue of the catalytic network is 0 without cycles and at least 1 with an autocatalytic set. It
# should jump to 1 when the populated species rise from a few to nearly all, and the number of links should grow
# afterwards.

populated = np.nansum(trajectory.get_values('species.x') > 1e-3, axis=1)
eigenvalues, links = [], []
for frame in range(len(trajectory.times)):
    snapshot = trajectory.get_network(frame)
    graph = nx.DiGraph()
    graph.add_nodes_from(snapshot.nodes.tolist())
    graph.add_edges_from(zip(snapshot.sources.tolist(), snapshot.targets.tolist(), strict=True))
    adjacency = nx.to_numpy_array(graph, nodelist=snapshot.nodes.tolist())
    eigenvalues.append(max(abs(np.linalg.eigvals(adjacency))))
    links.append(snapshot.sources.size)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(trajectory.times, populated, label='populated species')
ax.plot(trajectory.times, links, label='links')
ax.plot(trajectory.times, 10 * np.asarray(eigenvalues), label='10 x Perron eigenvalue')
ax.set_xlabel('step')
ax.set_title('An autocatalytic set forms and spans the network')
ax.legend()
plt.show()

# %%
# A given fixed network
# ---------------------
# A catalytic matrix `M`, nonzero at `(i, j)` when species `j` catalyses species `i`, replaces the random network, and
# `network='fixed'` keeps it. Species 0 and 1 catalyse each other, species 1 catalyses species 2, and species 3 has no
# catalyst. Without graph updates the populations should approach the Perron eigenvector of `M`, `(1/3, 1/3, 1/3, 0)`,
# so the species outside the autocatalytic set die out.

catalysis = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=float)
fixed = JainKrishnaSystem(n_species=4, matrix=catalysis, network='fixed').prepare().simulate(horizon=np.arange(31.0))
eigenvalues, eigenvectors = np.linalg.eig(catalysis)
perron = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
fig, ax = plt.subplots(figsize=(8, 4))
for index in range(4):
    ax.plot(fixed.times, fixed.get_values('species.x')[:, index], label=f'species {index}')
ax.scatter(np.full(4, fixed.times[-1]), perron / perron.sum(), color='black', zorder=3, label='Perron eigenvector')
ax.set_xlabel('step')
ax.set_title('On a fixed network the populations reach the Perron eigenvector')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. An autocatalytic set forms and spans the species, a fixed
# network keeps its links and reaches the Perron vector, a given matrix evolves, bad settings are rejected, and a seeded
# run keeps its trajectory.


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


def _links(trajectory, frame):
    """Return the sorted links of the network of a frame."""
    snapshot = trajectory.get_network(frame)
    return sorted(zip(snapshot.sources.tolist(), snapshot.targets.tolist(), strict=True))


CATALYSIS = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=float)


check_system(JainKrishnaSystem(random_state=1))
assert '\nReferences:\n' in str(JainKrishnaSystem.__doc__)
run = _run(JainKrishnaSystem(random_state=1), 1500, 5.0)
populated = np.nansum(run.get_values('species.x') > 1e-3, axis=1)
links = [run.get_network(frame).sources.size for frame in (1, len(run.times) - 1)]
assert populated[1:40].min() < 20
assert populated[-1] >= 35
assert links[1] > links[0]

system = JainKrishnaSystem(n_species=10, p=0.2, network='fixed', random_state=0)
links = sorted(system.prepare().system_.components[0].space.graph.edges)
run = _run(system, 100, 1.0)
assert run.problem.topology is None
assert sorted(system.system_.components[0].space.graph.edges) == links
assert not np.isnan(run.get_values('species.x')).any()
assert run.get_values('species.x').shape == (101, 10)

system = JainKrishnaSystem(n_species=4, matrix=CATALYSIS, network='fixed', random_state=0)
run = _run(system, 100, 5.0)
eigenvalues, eigenvectors = np.linalg.eig(CATALYSIS)
perron = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
assert np.abs(run.get_values('species.x')[-1] - perron / perron.sum()).max() < 1e-3
assert run.problem.topology is None
assert sorted(system.prepare().system_.components[0].space.graph.edges) == [(0, 1), (1, 0), (2, 1)]

run = _run(JainKrishnaSystem(n_species=4, matrix=CATALYSIS, random_state=0), 30, 1.0)
assert _links(run, 0) == [(0, 1), (1, 0), (2, 1)]
assert run.get_network(len(run.times) - 1).nodes.size == 4
assert max(run.get_network(len(run.times) - 1).nodes.tolist()) >= 4

for params, name in [
    ({'n_species': 4, 'matrix': np.ones((4, 3))}, 'matrix'),
    ({'n_species': 5, 'matrix': CATALYSIS}, 'matrix'),
    ({'network': 'static'}, 'network'),
]:
    with expect_error(ValidationError, f'{name} of the system JainKrishnaSystem'):
        JainKrishnaSystem(**params).prepare()

x = _run(JainKrishnaSystem(n_species=10, random_state=1), 200, 5.0)
run, x = x, x.get_values('species.x')
expected = {
    10: [
        0.499989021628,
        2.00077593549e-06,
        2.00077593549e-06,
        2.00077593549e-06,
        2.00077593549e-06,
        0.0,
        0.499989021628,
        4.01171813604e-06,
        3.93453147475e-06,
        np.nan,
        4.00661491835e-06,
    ],
    40: [
        0.125270854205,
        0.125270854202,
        4.08773463725e-06,
        0.125270854205,
        0.125270854205,
        0.0,
        0.125270854205,
        0.125270200948,
        0.125270854205,
        np.nan,
        0.123098577527,
    ],
}
for frame, values in expected.items():
    np.testing.assert_allclose(x[frame, :11], values, atol=1e-9)
assert np.isnan(x[:, 11:]).all()
assert run.get_network(40).sources.tolist() == [0, 6, 3, 4, 7, 8, 5, 1, 10]
assert run.get_network(40).targets.tolist() == [6, 0, 6, 0, 1, 0, 3, 6, 4]
