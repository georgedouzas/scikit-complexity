"""
# Bak-Sneppen

The least fit species of a ring and its two neighbours are replaced, one extinction per step, by species of random
fitness. The fitnesses self-organise above a critical value close to 0.667, and the replacements come in avalanches of
every size. The view shows the space-time history of the fitnesses of the ring, the latest step at the bottom.
"""

# %%
# The example builds `BakSneppenSystem` on a ring of 200 species and runs 400000 extinctions. The observer saves every
# 2000th step with the default blueprint, whose primary view is the space-time image of the fitnesses.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import draw, minimum, neighbors, reduction, where
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

SPECIES_NEIGHBORHOODS: dict[str, Neighborhood] = {
    'ring': Neighborhood('lattice', {'offsets': ((-1,), (1,))}),
    'graph': Neighborhood('adjacency'),
}


EXTINCTION_NEIGHBORS = ('ring', 'graph', 'random')


SPECIES_NEIGHBORS = ('fixed', 'random')


class SpeciesElement(Element):
    """Species with a fitness in the unit interval, one per site of a space.

    Args:
        label:
            The label of the species.

        fitness:
            The initial fitness, one per species or shared.

        space:
            The ring or the graph whose sites hold one species each, or `None` for one species.
    """

    _visual = ('image', {'states': ('fitness',), 'low': 0.0, 'high': 1.0, 'history': 256})

    def __init__(
        self,
        label: str,
        *,
        fitness: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.5,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.fitness = fitness


class ExtinctionInteraction(Interaction):
    """Extinctions of the Bak-Sneppen system, which renew the least fit species and its neighbours.

    Every step is one extinction. The least fit species of the group and its neighbours take new fitnesses, drawn
    uniformly from the unit interval, and every other species keeps its fitness. A species renews when the smallest
    fitness of the group lies in its neighbourhood or is its own, so the update needs no index of the least fit species.
    Ties of the smallest fitness, which uniform draws make vanishingly rare, renew every tied species with its
    neighbours. With `neighbors='random'` the neighbours are drawn afresh at every extinction: the least fit species
    and `k - 1` distinct other species drawn uniformly take new fitnesses, the random neighbour model whose fitnesses
    gather above `1 / k`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the species, whose value is `fitness`.

        neighbors:
            `'ring'` for the two neighbours on a ring, `'graph'` for the neighbours of a node, or `'random'` for species
            drawn afresh at every extinction.

        k:
            The number of species renewed at every extinction with random neighbours, the least fit one included,
            unused otherwise.

    Raises:
        ValidationError:
            The neighbours are unknown, or `k` is no whole number of at least 1.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role, neighbors: str = 'ring', k: int = 3) -> None:
        super().__init__(label)
        self.target = target
        self.neighbors = neighbors
        self.k = k

    def _renew_random(self, fitness: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
        """Return the fitnesses after the least fit species and `k - 1` others drawn uniformly are renewed."""
        following = np.array(fitness, dtype=float)
        flat = following.reshape(-1)
        least = int(np.argmin(flat))
        generator = random
        others = generator.choice(flat.size - 1, size=min(self.k - 1, flat.size - 1), replace=False)
        renewed = np.append(others + (others >= least), least)
        flat[renewed] = generator.random(renewed.size)
        return following

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update that renews the least fit species and its neighbours.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.

        Raises:
            ValidationError:
                The neighbours are unknown, or `k` is no whole number of at least 1.
        """
        super()._prepare(context)
        if self.neighbors not in EXTINCTION_NEIGHBORS:
            error_msg = f'Unknown neighbors {self.neighbors!r}. Use one of {", ".join(EXTINCTION_NEIGHBORS)}.'
            raise ValidationError(error_msg)
        if self.neighbors == 'random' and (int(self.k) != self.k or self.k < 1):
            error_msg = f'The extinction renews k={self.k!r} species. Give a whole number of at least 1.'
            raise ValidationError(error_msg)
        fitness = context.target.fitness
        if self.neighbors == 'random':
            self.laws_ = [
                DynamicLaw(
                    target=fitness,
                    update=self._renew_random,
                    update_params={'arrays': True, 'stochastic': True},
                    label='extinction',
                ),
            ]
            return
        around = neighbors(context.target.other.fitness, kind='min', neighborhood=SPECIES_NEIGHBORHOODS[self.neighbors])
        renewed = minimum(fitness, around) == reduction(fitness, kind='min')
        self.laws_ = [
            DynamicLaw(target=fitness, update=where(renewed, draw('fitness', 'uniform'), fitness), label='extinction'),
        ]


class BakSneppenSystem(BaseSystem):
    """The Bak-Sneppen system of punctuated equilibrium.

    Its fitnesses self-organise above a critical value in avalanches of extinction.

    On a ring the fitnesses gather above the critical value 0.667, and the minimum fitness rises towards it through
    avalanches of every size. With `neighbors='random'` every extinction renews the least fit species and `k - 1`
    species drawn afresh, the random neighbour model of the mean field, whose fitnesses gather above `1 / k`. Every step
    is one extinction, so time counts the extinctions. The system has the fitnesses `species.fitness`.

    Args:
        n_species:
            The number of species on the ring, unused on a graph.

        graph:
            The graph whose nodes are the species, or `None` for a ring.

        neighbors:
            `'fixed'` for the neighbours on the ring or the graph, or `'random'` for species drawn afresh at every
            extinction.

        k:
            The number of species renewed at every extinction with random neighbours, the least fit one included,
            unused with fixed neighbours.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial fitnesses.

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
        - Bak and Sneppen 1993
        - Gros 2015
        - Jensen 2023
    """

    _topics = ('lattice', 'network', 'self-organized criticality', 'extremal dynamics', 'stochastic')

    def __init__(
        self,
        *,
        n_species: int = 200,
        graph: nx.Graph | None = None,
        neighbors: str = 'fixed',
        k: int = 3,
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
        self.graph = graph
        self.neighbors = neighbors
        self.k = k

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.neighbors not in SPECIES_NEIGHBORS:
            error_msg = (
                f'BakSneppenSystem {self.label!r}: bakSneppenSystem has the neighbours {self.neighbors!r}. Use one '
                f'of {", ".join(SPECIES_NEIGHBORS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Bak-Sneppen system.

        Returns:
            system:
                The Bak-Sneppen system.

        Raises:
            ValidationError:
                The neighbours are neither `'fixed'` nor `'random'`.
        """
        space = (LatticeSpace(self.n_species) if self.graph is None else NetworkSpace(self.graph)).prepare()
        count = int(space.size_ or 0)
        fitness = check_random_state(self.random_state).random(count)
        species = SpeciesElement('species', fitness=fitness, space=space)
        extinction = ExtinctionInteraction(
            'extinction',
            target='species',
            neighbors=self.neighbors if self.neighbors == 'random' else 'ring' if self.graph is None else 'graph',
            k=self.k,
        )
        backend = NumbaBackend() if self.neighbors == 'fixed' else 'auto'
        return System(self.label, elements=[species], interactions=[extinction], backend=backend)


SYSTEM = 'bak_sneppen'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = BakSneppenSystem(n_species=200, random_state=0).prepare()
trajectory = system.simulate(observers=[observer], horizon=np.arange(201) * 2000.0)

# %%
# The gap and the distribution of fitnesses
# -----------------------------------------
# The smallest fitness of every saved frame is the fitness the next extinction replaces. The gap, the largest of these
# minima so far, should rise towards the critical value `f_c = 0.667` of the one-dimensional system, and at the end the
# fitnesses should be spread uniformly above `f_c`, with few species below it.

fitnesses = trajectory.get_values('species.fitness')
minima = fitnesses.min(axis=1)
gap = np.maximum.accumulate(minima)
fig, (rise, spread) = plt.subplots(1, 2, figsize=(10, 4))
rise.semilogx(trajectory.times[1:], gap[1:], label='gap')
rise.axhline(0.667, color='black', linestyle='--', label='f_c = 0.667')
rise.set_xlabel('extinctions')
rise.set_ylabel('largest minimum fitness so far')
rise.set_title('The gap rises towards f_c')
rise.legend()
spread.hist(fitnesses[-1], bins=20, range=(0, 1), density=True)
spread.axvline(0.667, color='black', linestyle='--', label='f_c = 0.667')
spread.set_xlabel('fitness')
spread.set_ylabel('density')
spread.set_title('Fitnesses gather above f_c')
spread.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Every step renews the least fit species and its neighbours only,
# and the fitnesses gather above the threshold of the ring and of random neighbours.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(BakSneppenSystem(n_species=200, random_state=0))
for backend in (NumpyBackend(), NumbaBackend()):
    states = np.asarray(
        BakSneppenSystem(n_species=10, backend=backend, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(6.0))
        .states,
    )
    for before, after in itertools.pairwise(states):
        least = int(np.argmin(before))
        assert set(np.flatnonzero(before != after).tolist()) == {(least - 1) % 10, least, (least + 1) % 10}

graph = nx.path_graph(6)
graph.add_node(6)
states = np.asarray(BakSneppenSystem(graph=graph, random_state=0).prepare().simulate(horizon=np.arange(4.0)).states)
for before, after in itertools.pairwise(states):
    least = int(np.argmin(before))
    assert set(np.flatnonzero(before != after).tolist()) == {least, *graph.neighbors(least)}

system = BakSneppenSystem(n_species=200, backend=NumbaBackend(), random_state=0).prepare()
states = np.asarray(system.simulate(horizon=_frames(2000000, 100000)).states)
late = states[11:].ravel()
assert np.median(states[-1]) > 0.75
assert 0.6 < np.quantile(late, 0.1) < 0.72

system = BakSneppenSystem(n_species=20, neighbors='random', k=3, random_state=0).prepare()
states = np.asarray(system.simulate(horizon=np.arange(11.0)).states)
for before, after in itertools.pairwise(states):
    changed = np.flatnonzero(before != after)
    assert changed.size == 3
    assert int(np.argmin(before)) in changed

system = BakSneppenSystem(n_species=1000, neighbors='random', k=3, random_state=0).prepare()
late = np.asarray(system.simulate(horizon=_frames(200000, 2000)).states)[50:].ravel()
counts, _ = np.histogram(late, bins=6, range=(0.4, 1.0))
assert np.mean(late < 1 / 3) < 0.05
assert np.all(np.abs(counts / counts.mean() - 1) < 0.1)
