"""
# DNA computation

In 1994 Adleman solved a Hamiltonian path problem in a test tube. Every node of a directed graph was an oligonucleotide
and every link an oligo that joins the end of one node to the start of the next, so ligation built random paths in
massive parallel. Filters kept the strands that start and end at the right nodes, have the right length, and visit
every node, and what was left was the solution.
"""

# %%
# The tube holds 2000 strands, which start as edge oligos of Adleman's seven-node graph and meet in random pairs for
# 60 steps. The default blueprint shows the number of strands that pass every filter.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Protocol, cast

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ParameterError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, IntArray, Observable, Role, check_random_state

ADLEMAN_EDGES = (
    (0, 1),
    (0, 3),
    (0, 6),
    (1, 2),
    (1, 3),
    (2, 1),
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 1),
    (4, 5),
    (5, 1),
    (5, 2),
    (5, 6),
)
EMPTY = -1


class StrandView(AgentViewProtocol, Protocol):
    """View of a strand of DNA, with its path as an attribute."""

    path: IntArray


class StrandElement(Element):
    """Strand of DNA in the test tube.

    It holds the path of nodes its ligated edge oligos spell, padded with -1.

    Args:
        label:
            The label of the strand or the group.

        path:
            The initial nodes of the path, padded with -1 to the longest path the tube holds, one row per strand.

        n_members:
            The number of strands, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        path: object = EMPTY,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.path = path


class LigationInteraction(Interaction):
    """Random ligation of the strands of a test tube.

    It joins a strand that ends at a node to one that starts there. Every step the strands meet in random pairs. The
    oligo of the node that the first strand ends at and the second starts at holds their ends together, and the ligase
    joins them into one strand, as long as the joined path fits the longest path the tube holds. The second strand is
    consumed, and an edge oligo drawn uniformly from the links of the graph takes its place, since the tube holds a vast
    excess of oligos.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of strands.

        edges:
            The directed links of the graph, one edge oligo each.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        edges: Sequence[tuple[int, int]] = ADLEMAN_EDGES,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.edges = edges

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the ligations of a step, once for the whole tube.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._ligate)]

    def _ligate(self, system: SystemView) -> None:
        """Join the strands of random pairs whose ends meet.

        Every consumed strand is replaced with a fresh oligo.
        """
        strands = cast(list[StrandView], system.get_agents('target'))
        rng = system.random_state
        order = rng.permutation(len(strands))
        for first, second in zip(order[::2], order[1::2], strict=False):
            head, tail = np.asarray(strands[first].path), np.asarray(strands[second].path)
            head_length, tail_length = int((head >= 0).sum()), int((tail >= 0).sum())
            if head[head_length - 1] != tail[0] or head_length + tail_length - 1 > head.size:
                continue
            joined = head.copy()
            joined[head_length : head_length + tail_length - 1] = tail[1:tail_length]
            strands[first].path = joined
            strands[second].path = self._get_oligo(head.size, rng)

    def _get_oligo(self, size: int, rng: np.random.Generator) -> IntArray:
        """Return a fresh edge oligo drawn uniformly from the links.

        It is a path of two nodes padded to the size.
        """
        path = np.full(size, EMPTY)
        path[:2] = self.edges[int(rng.integers(len(self.edges)))]
        return path


def _get_adleman_solutions(paths: AnyArray) -> float:
    """Return the number of strands that are the Hamiltonian path of Adleman's graph.

    The path goes from node 0 to node 6.
    """
    return float(_get_solutions(paths, 0, 6, 7).sum())


def _get_solutions(paths: AnyArray, start: int, end: int, n_nodes: int) -> IntArray:
    """Return the mask of the strands that pass Adleman's filters.

    They are the Hamiltonian paths from the start to the end.
    """
    nodes: IntArray = np.asarray(paths, dtype=np.int64)
    lengths = (nodes >= 0).sum(axis=1)
    rows = np.arange(len(nodes))
    starting = nodes[:, 0] == start
    ending = nodes[rows, np.maximum(lengths - 1, 0)] == end
    sized = lengths == n_nodes
    covered = np.array([np.unique(path[path >= 0]).size == n_nodes for path in nodes])
    return starting & ending & sized & covered


class DNAComputationSystem(BaseSystem):
    """Adleman's DNA computation of a Hamiltonian path.

    It runs by random ligation of edge oligos in a test tube. Every node of a directed graph is an oligonucleotide, and
    every link an oligo that joins the end of one node to the start of the next, so ligation builds strands that spell
    random paths of the graph. The tube starts with edge oligos drawn uniformly from the links, which meet in random
    pairs and join when the end of one is the start of the other. Adleman's filters then keep the strands that start at
    `start` and end at `end`, that pass through as many nodes as the graph has, and that visit every node, and any
    strand left is a Hamiltonian path. On the graph of Adleman's experiment, with seven nodes and fourteen links,
    solutions appear after some steps and every one of them is the path 0, 1, 2, 3, 4, 5, 6, while a graph without a
    Hamiltonian path leaves no strand. The system has the group `strands` of paths `path`, padded with -1. Its standard
    observable `solutions` is the number of strands that pass the filters for the default nodes of Adleman's graph.

    Args:
        n_strands:
            The number of strands in the tube.

        edges:
            The directed links of the graph, with the nodes numbered from 0.

        start:
            The node the paths start at.

        end:
            The node the paths end at.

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

    Raises:
        ParameterError:
            The graph has no links, or the start or the end is not a node of it.

    References:
        - Adleman 1994
        - Raman 2021
    """

    _topics = ('dna computing', 'molecular computation', 'hamiltonian path', 'agents', 'stochastic')
    _observables = (Observable('solutions', group='strands', variable='path', kind=_get_adleman_solutions),)

    def __init__(
        self,
        *,
        n_strands: int = 2000,
        edges: Sequence[tuple[int, int]] = ADLEMAN_EDGES,
        start: int = 0,
        end: int = 6,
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
        self.n_strands = n_strands
        self.edges = edges
        self.start = start
        self.end = end

    def _build_system(self) -> System:
        """Return the system of a tube of random edge oligos and their ligation."""
        nodes = {node for edge in self.edges for node in edge}
        if not self.edges or self.start not in nodes or self.end not in nodes:
            error_msg = f'The start {self.start!r} and the end {self.end!r} need to be nodes of a graph with links.'
            raise ParameterError(error_msg)
        rng = check_random_state(self.random_state)
        paths = np.full((self.n_strands, len(nodes)), EMPTY)
        paths[:, :2] = np.asarray(self.edges)[rng.integers(len(self.edges), size=self.n_strands)]
        strands = StrandElement('strands', path=paths, n_members=self.n_strands)
        return System(
            self.label,
            elements=[strands],
            interactions=[LigationInteraction('ligation', target='strands', edges=self.edges)],
        )


SYSTEM = 'dna_computation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = DNAComputationSystem(random_state=0).prepare().simulate(horizon=60, observers=[observer])

# %%
# The filters
# -----------
# Each filter should leave fewer strands: those from node 0 to node 6, those of seven nodes among them, and those that
# visit every node. The last ones should all spell the only Hamiltonian path, 0, 1, 2, 3, 4, 5, 6.

counts = []
for frame in range(len(trajectory.times)):
    paths = np.asarray(trajectory.get_agents('strands', frame).values['path'], dtype=int)
    lengths = (paths >= 0).sum(axis=1)
    ends = (paths[:, 0] == 0) & (paths[np.arange(len(paths)), lengths - 1] == 6)
    sized = ends & (lengths == 7)
    covered = sized & np.array([np.unique(path[path >= 0]).size == 7 for path in paths])
    counts.append((ends.sum(), sized.sum(), covered.sum()))
counts = np.array(counts)
fig, ax = plt.subplots(figsize=(7, 4))
for column, label in enumerate(('start at 0 and end at 6', 'and pass 7 nodes', 'and visit every node')):
    ax.plot(trajectory.times, counts[:, column], label=label)
ax.set_yscale('symlog')
ax.set_xlabel('step')
ax.set_ylabel('strands left')
final = np.asarray(trajectory.get_agents('strands', len(trajectory.times) - 1).values['path'], dtype=int)
solved = {tuple(path) for path, ok in zip(final, covered, strict=True) if ok}
ax.set_title(f'Solutions: {sorted(solved)}')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the strands left by Adleman's filters are all the
# Hamiltonian path 0 to 6, removing the link from 3 to 4 leaves no strand, and a start outside the graph is rejected.

check_system(DNAComputationSystem(random_state=0))

run = DNAComputationSystem(random_state=0).prepare().simulate(horizon=60)
paths = run.get_agents('strands', 60).values['path']
solved = paths[_get_solutions(paths, 0, 6, 7)]
assert len(solved) >= 1
assert np.all(solved == np.arange(7))
assert run.get_values('solutions')[-1] == len(solved)

edges = [edge for edge in ADLEMAN_EDGES if edge != (3, 4)]
run = DNAComputationSystem(edges=edges, random_state=0).prepare().simulate(horizon=60)
assert not _get_solutions(run.get_agents('strands', 60).values['path'], 0, 6, 7).any()

with expect_error(ParameterError, 'start'):
    DNAComputationSystem(start=9, random_state=0).prepare()
