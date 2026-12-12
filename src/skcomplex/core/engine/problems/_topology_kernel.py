"""Apply the topology requests of laws to the capacity rows of network groups."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Self

import numpy as np
import numpy.typing as npt

from ...components.laws import JumpLaw, UpdateLaw
from ...components.laws._base import REQUEST_PARAMS
from ...enums import TopologyKind
from ...errors import CapacityError, ValidationError
from ...types import Array, Indices, Pair
from ._base import BaseKernel
from ._entry import Entry
from ._law_kernel import LawKernel
from ._neighbor_search import ACTIVE_THRESHOLD
from ._neighborhood_kernel import _ReductionSchedule
from ._network_snapshot_result import NetworkSnapshotResult
from ._run_state import RunState

NO_REDUCTIONS = _ReductionSchedule()
MIN_EDGE_HYPEREDGE = 2
EDGE_KINDS = frozenset(
    {
        TopologyKind.ADD_EDGE,
        TopologyKind.REMOVE_EDGE,
        TopologyKind.REWIRE,
        TopologyKind.CLOSE_TRIANGLE,
        TopologyKind.CONTRACT_EDGE,
        TopologyKind.DUPLICATE_NODE,
    },
)


type Fired = tuple[int, int, Mapping[str, object] | None, Array | None]


@dataclass(frozen=True, eq=False)
class _TopologyRequest:
    """The kind and the settings of a change of a network that a law requests.

    The engine builds it from `request` and `request_params` of an update law or a jump law, such as `UpdateLaw(None,
    0.1, request='rewire', request_params={'keep': 'target'})`, and the topology kernel reads it. `UpdateLaw` lists the
    meaning of every setting and `REQUEST_PARAMS` their defaults.
    """

    kind: str
    edges: int
    toward: Callable[[SimpleNamespace], object] | None
    keep: str
    layer: str | None
    values: tuple[tuple[str, object], ...]
    hyperedge: int | None
    independent: bool
    direction: str
    candidates: int
    score: Callable[[SimpleNamespace], object] | None
    one: bool
    inherit: float
    parent: float
    further: int
    closing: float
    mark: str | None

    @classmethod
    def _get_request_of(cls, law: object) -> Self | None:
        """Return the request of an update or jump law, or `None` for none."""
        if not isinstance(law, UpdateLaw | JumpLaw) or law.request is None:
            return None
        settings = SimpleNamespace(**{**REQUEST_PARAMS, **dict(law.request_params or {})})
        return cls(law.request, **vars(settings))

    def _is_edge_change(self) -> bool:
        """Return whether the request changes edges, such as a rewiring, rather than nodes."""
        return self.kind in EDGE_KINDS


@dataclass(frozen=True)
class _CapacityRows:
    """A record of the rows of a variable group on a network and a new member.

    The group is on the nodes, edges, or hyperedges of the network.

    Args:
        path:
            The path of the group.

        variables:
            The entry of every state and parameter of the members by name, with whether it is a state.

        defaults:
            The flat values of one new member of every variable by name.

        active:
            The parameter entry of the activity of every row.

        source:
            The parameter entry of the source node of every edge row, or `None` for a group on the nodes.

        target:
            The parameter entry of the target node of every edge row, or `None` for a group on the nodes.

        members:
            The parameter entry of the member nodes of every hyperedge row, one column per member, or `None` for a
            group on the nodes or edges.
    """

    path: str
    variables: Mapping[str, tuple[Entry, bool]]
    defaults: Mapping[str, Array]
    active: Entry
    source: Entry | None = None
    target: Entry | None = None
    members: Entry | None = None

    def get_present(self, p: Array) -> npt.NDArray[np.bool_]:
        """Return whether every row holds a member.

        Args:
            p:
                The parameter vector.

        Returns:
            present:
                One flag per row.
        """
        return self.active.get_view(p)[:, 0] > ACTIVE_THRESHOLD

    def take_row(self, p: Array) -> int:
        """Return the first free row.

        Args:
            p:
                The parameter vector.

        Returns:
            row:
                The row.

        Raises:
            CapacityError:
                Every row holds a member.
        """
        present = self.get_present(p)
        row = int(np.argmin(present)) if present.size else 0
        if not present.size or present[row]:
            error_msg = (
                f'The group {self.path} holds {self.active.rows} members, its capacity, and a topology request adds '
                'another. Give the element room for more members.'
            )
            raise CapacityError(error_msg, path=self.path, rows=self.active.rows)
        return row

    def get_ends(self, p: Array) -> tuple[Indices, Indices]:
        """Return the source and target node of every edge row.

        Args:
            p:
                The parameter vector.

        Returns:
            ends:
                The source and target node rows.
        """
        assert self.source is not None
        assert self.target is not None
        return self.source.get_view(p)[:, 0].astype(np.intp), self.target.get_view(p)[:, 0].astype(np.intp)

    def get_hyperedges(self, p: Array) -> Indices:
        """Return the member nodes of every hyperedge row.

        Args:
            p:
                The parameter vector.

        Returns:
            members:
                One row of member nodes per hyperedge row.
        """
        assert self.members is not None
        return self.members.get_view(p).astype(np.intp)


@dataclass(frozen=True)
class _NetworkRows:
    """A record of the variable groups of one network.

    They are the groups on its nodes, the edge group of every changing layer, and hyperedges.

    Args:
        nodes:
            The groups on the nodes, which share their rows.

        edges:
            The variable edge group of every layer by label, `None` for the graph of the network.

        directed:
            Whether the edges of every layer are directed.

        hyperedges:
            The variable group on the hyperedges of the network, or `None` for hyperedges that do not change.
    """

    nodes: tuple[_CapacityRows, ...]
    edges: Mapping[str | None, _CapacityRows]
    directed: Mapping[str | None, bool]
    hyperedges: _CapacityRows | None = None

    def get_present(self, p: Array) -> npt.NDArray[np.bool_]:
        """Return whether every node row holds a node.

        Args:
            p:
                The parameter vector.

        Returns:
            present:
                One flag per node row.
        """
        return self.nodes[0].get_present(p)

    def get_order_ends(self, layer: str | None, first: int, second: int) -> Pair:
        """Return the ends of an edge, in node order on an undirected layer.

        Args:
            layer:
                The layer.

            first:
                The node row of one end.

            second:
                The node row of the other end.

        Returns:
            ends:
                The source and target node rows.
        """
        return (first, second) if self.directed[layer] else (min(first, second), max(first, second))

    def get_neighbours(self, layer: str | None, node: int, p: Array) -> Indices:
        """Return the node rows a node joins in a layer.

        On a directed layer they are its successors.

        Args:
            layer:
                The layer.

            node:
                The node row.

            p:
                The parameter vector.

        Returns:
            neighbours:
                The node rows.
        """
        edges = self.edges[layer]
        sources, targets = edges.get_ends(p)
        present = edges.get_present(p)
        found = targets[present & (sources == node)]
        if self.directed[layer]:
            return found
        return np.concatenate([found, sources[present & (targets == node)]])

    def get_snapshot(self, p: Array, layer: str | None) -> NetworkSnapshotResult:
        """Return the nodes and the edges of a layer present at the parameters of a frame.

        Args:
            p:
                The parameter vector of the frame.

            layer:
                The layer.

        Returns:
            snapshot:
                The nodes and edges present.
        """
        edges = self.edges[layer]
        present = edges.get_present(p)
        sources, targets = edges.get_ends(p)
        hyperedges = None
        if self.hyperedges is not None:
            hyperedges = self.hyperedges.get_hyperedges(p)[self.hyperedges.get_present(p)]
        return NetworkSnapshotResult(
            np.flatnonzero(self.get_present(p)).astype(np.intp),
            sources[present],
            targets[present],
            np.flatnonzero(present).astype(np.intp),
            hyperedges,
        )


@dataclass(frozen=True)
class _CompiledRequest:
    """A record of a request to change a network, with the kernels that decide it.

    A law may ask to add or remove a node or an edge, such as a new node that joins old nodes in proportion to their
    degree. The record holds that request, the rows of the network it runs for, and the compiled kernels of its
    probability, of the weight of every candidate end, and of the score of every candidate edge. It grows the web of
    citations, the friendships of a school, and the trade links of countries.

    Read more in the user guide, under Extend the library.

    Args:
        request:
            The request.

        owner:
            The path of the component whose law requests it.

        network:
            The variable groups of the network it changes.

        rows:
            `'node'` for a law of the nodes, `'edge'` for a law of the edges of a layer, `'hyperedge'` for a law of the
            hyperedges, or `'single'` for a law that runs once.

        condition:
            The kernel of the probability that an update law fires the request for every row, or `None` for a jump.

        toward:
            The kernel of the weight of every node row as a new end, or `None` for equal weights.

        score:
            The kernel of the score of every node row as the end of a candidate edge, or `None` for none.

    See Also:
        TopologyKernel: Applies the requests between steps.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> request = BarabasiAlbertSystem(random_state=0).prepare().simulate(horizon=0).problem.topology.requests[0]
        >>> request.owner, request.rows
        ('growth', 'single')
    """

    request: _TopologyRequest
    owner: str
    network: _NetworkRows
    rows: str
    condition: LawKernel | None = None
    toward: LawKernel | None = None
    score: LawKernel | None = None


class TopologyKernel(BaseKernel):
    """A kernel of the requests that add or remove nodes and edges between steps.

    Between steps it fires the requests of update laws and applies the requests of jump laws that fire, changing the
    rows of the groups that hold the nodes, edges, and hyperedges of a network, such as a new node that joins old nodes
    in proportion to their degree. The weights of a request choose the new ends, and further requests replace a node,
    close a triangle, contract an edge, or duplicate a node. It grows the web of citations, rewires the friendships of a
    school, and removes the failed lines of a power grid.

    Read more in the user guide, under Extend the library.

    Args:
        networks:
            The variable groups of every changing network.

        requests:
            The requests of update laws, in the order they fire.

        channels:
            The requests of jump laws by the index of their jump channels.

        reductions:
            The reductions the kernels of the requests read.

    Attributes:
        values_:
            The state vector after the requests of the last run.

    See Also:
        UpdateLaw: Requests a change of the network with a chance at every step.

    Examples:
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> kernel = BarabasiAlbertSystem(random_state=0).prepare().simulate(horizon=0).problem.topology
        >>> type(kernel).__name__, kernel.requests[0].owner
        ('TopologyKernel', 'growth')
    """

    values_: Array

    def __init__(
        self,
        networks: tuple[_NetworkRows, ...],
        requests: tuple[_CompiledRequest, ...] = (),
        channels: Mapping[int, _CompiledRequest] | None = None,
        reductions: _ReductionSchedule = NO_REDUCTIONS,
    ) -> None:
        self.networks = networks
        self.requests = requests
        self.channels = channels
        self.reductions = reductions

    def _prepare(self, context: object | None) -> None:
        """Raise an error for a mark that names no variable of the rows of its request.

        Args:
            context:
                Unused.

        Raises:
            ValidationError:
                A request marks a variable that no group of its nodes, edges, or hyperedges holds.
        """
        for item in (*self.requests, *(self.channels or {}).values()):
            if item.request.mark is not None and not self._get_marked(item):
                error_msg = (
                    f'{item.owner} marks {item.request.mark!r} when its request fires, but the {item.rows} rows it '
                    'runs for have no variable of that name. Give the element of those rows the variable.'
                )
                raise ValidationError(error_msg)

    @property
    def layers(self) -> tuple[tuple[str, str | None], ...]:
        """Path of the first group on the nodes and the layer of every network layer.

        Only layers with a variable edge group are listed.
        """
        return tuple((network.nodes[0].path, layer) for network in self.networks for layer in network.edges)

    def _decide(self, t: float, x: Array, p: Array, rng: np.random.Generator) -> list[Fired]:
        """Return the requests of update laws that fire at a state.

        Each comes as an index, a row, and values drawn to decide.

        Args:
            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector.

            rng:
                The random number generator.

        Returns:
            fired:
                The index of every fired request with its row, in the order of the requests and the rows, the values
                of the new node when the condition read them, or else `None`, and for a request with `one` the
                probability of every row, whose row `-1` is drawn when the request applies, or else `None`.
        """
        if not self.requests:
            return []
        conditions = [item.condition for item in self.requests if item.condition is not None]
        if len(conditions) != len(self.requests):
            error_msg = 'Every update request of a topology kernel carries its condition.'
            raise ValidationError(error_msg)
        q = self.reductions.extend(t, x, p) if any(item.reads_reductions for item in conditions) else p
        fired: list[Fired] = []
        for index, condition in enumerate(conditions):
            item = self.requests[index]
            drawn = self._get_initial_values(item.request, rng) if condition.reads_source else None
            source = None if drawn is None else self._get_new_values(item.network.nodes[0], drawn)
            _, _, values = condition.apply(RunState(t, x, q, source=source)).values_
            chances = np.clip(np.asarray(values[0], dtype=float), 0.0, 1.0)
            if item.request.one:
                fired.append((index, -1, drawn, chances))
                continue
            rows = np.flatnonzero(rng.random(chances.size) < chances)
            fired += [(index, int(row), drawn, None) for row in rows]
        return fired

    @staticmethod
    def _draw_one(item: _CompiledRequest, chances: Array, p: Array, rng: np.random.Generator) -> list[int]:
        """Return the row drawn uniformly among the rows present of a request.

        No row is returned if the request does not fire there. The row is drawn among the rows present when the request
        applies, after the requests before it, with the probability of the law at the start of the step.

        Args:
            item:
                The compiled request.

            chances:
                The probability that the request fires for every row, or one probability for every row.

            p:
                The parameter vector.

            rng:
                The random number generator.

        Returns:
            rows:
                The drawn row if the request fires for it, or an empty list.
        """
        network = item.network
        if item.rows == 'edge':
            present = network.edges[item.request.layer].get_present(p)
        elif item.rows == 'node':
            present = network.get_present(p)
        elif item.rows == 'hyperedge' and network.hyperedges is not None:
            present = network.hyperedges.get_present(p)
        else:
            present = np.ones(1, dtype=bool)
        rows = np.flatnonzero(present)
        if not rows.size:
            return []
        row = int(rng.choice(rows))
        chance = chances[row] if chances.size > 1 else chances.reshape(-1)[0]
        return [row] if rng.random() < chance else []

    def _apply(self, inputs: RunState | None) -> None:
        """Fire the requests of update laws at the state and apply them.

        The state after them is set. The requests decide at the state which rows fire, and the fired requests change a
        copy of the state vector and the parameter vector of the state in place.
        """
        state = self._get_state_of(inputs)
        t, x, p, rng = state.t, state.x, state.p, self._get_generator_of(state)
        self.values_ = self._apply_fired(self._decide(t, x, p, rng), t, x, p, rng)

    def _apply_fired(self, fired: list[Fired], t: float, x: Array, p: Array, rng: np.random.Generator) -> Array:
        """Apply fired requests of update laws to a copy of a state.

        The parameters change in place.
        """
        state = x.copy()
        for index, row, drawn, chances in fired:
            item = self.requests[index]
            rows = [row] if chances is None else self._draw_one(item, chances, p, rng)
            for found in rows:
                self._execute(item, found, t, state, p, rng=rng, drawn=drawn)
        return state

    def _fire(self, channel: int, row: int, t: float, x: Array, p: Array, *, rng: np.random.Generator) -> Array:
        """Apply the request of a jump channel for a row, and return the state.

        Args:
            channel:
                The index of the jump channel.

            row:
                The row the jump fires for.

            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.

        Returns:
            state:
                The state after the request.
        """
        state = x.copy()
        self._execute((self.channels or {})[channel], row, t, state, p, rng=rng)
        return state

    def read_network(self, p: Array, nodes: str | None = None, layer: str | None = None) -> NetworkSnapshotResult:
        """Return the nodes and edges of a layer of a network at the parameters of a frame.

        Args:
            p:
                The parameter vector of the frame.

            nodes:
                The path of a group on the nodes of the network, or `None` for the first network.

            layer:
                The layer.

        Returns:
            snapshot:
                The nodes and edges present.
        """
        network = next(
            (item for item in self.networks if nodes is None or nodes in {group.path for group in item.nodes}),
            self.networks[0],
        )
        return network.get_snapshot(p, layer)

    @property
    def variable_names(self) -> frozenset[str]:
        """Dotted names of the states and parameters of the variable groups.

        The rows of variable groups hold no fixed member.
        """
        return frozenset(
            entry.name
            for network in self.networks
            for group in (
                *network.nodes,
                *network.edges.values(),
                *(() if network.hyperedges is None else (network.hyperedges,)),
            )
            for entry, _ in group.variables.values()
        )

    def get_presence(self, name: str, p: Array) -> npt.NDArray[np.bool_] | None:
        """Return whether every row of the group of a variable holds a member.

        A fixed group returns `None`.

        Args:
            name:
                The dotted name of a state or parameter.

            p:
                The parameter vector of a frame.

        Returns:
            present:
                One flag per row of the group, or `None`.
        """
        for network in self.networks:
            hyperedges = () if network.hyperedges is None else (network.hyperedges,)
            for group in (*network.nodes, *network.edges.values(), *hyperedges):
                if any(entry.name == name for entry, _ in group.variables.values()):
                    return group.get_present(p)
        return None

    def _get_weights(self, item: _CompiledRequest, end: int, t: float, x: Array, p: Array) -> Array:
        """Return the weight of every node row as a new end of a request.

        The request has edges that start from a node row.
        """
        nodes = item.network.nodes[0]
        size = nodes.active.rows
        if item.toward is None:
            return np.ones(size)
        source = self._get_row_values(nodes, end, x, p)
        _, _, values = item.toward.apply(RunState(t, x, self.reductions.extend(t, x, p), source=source)).values_
        weights = np.broadcast_to(np.asarray(values[0], dtype=float), (size,))
        return np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)

    def _get_scores(self, item: _CompiledRequest, end: int, t: float, x: Array, p: Array) -> Array:
        """Return the score of every node row as the other end of a candidate edge.

        The candidate edge starts from a node row.
        """
        nodes = item.network.nodes[0]
        size = nodes.active.rows
        if item.score is None:
            return np.zeros(size)
        source = self._get_row_values(nodes, end, x, p)
        _, _, values = item.score.apply(RunState(t, x, self.reductions.extend(t, x, p), source=source)).values_
        return np.broadcast_to(np.asarray(values[0], dtype=float), (size,))

    @staticmethod
    def _draw(weights: Array, allowed: npt.NDArray[np.bool_], count: int, rng: np.random.Generator) -> list[int]:
        """Return up to `count` distinct allowed rows drawn by weight.

        Probabilities are proportional to the weights.
        """
        candidates = np.flatnonzero(allowed)
        if not candidates.size or count <= 0:
            return []
        chances = weights[candidates]
        chances = chances / chances.sum() if chances.sum() > 0 else np.full(candidates.size, 1 / candidates.size)
        positive = int(np.count_nonzero(chances))
        if positive < min(count, candidates.size):
            chances = np.full(candidates.size, 1 / candidates.size)
        chosen = rng.choice(candidates, size=min(count, candidates.size), replace=False, p=chances)
        return [int(item) for item in np.atleast_1d(chosen)]

    @staticmethod
    def _get_allowed(
        item: _CompiledRequest,
        end: int,
        p: Array,
        *,
        incoming: bool = False,
        excluded: tuple[int, ...] = (),
    ) -> npt.NDArray[np.bool_]:
        """Return the node rows present that a node may join.

        Itself, its neighbours, and excluded rows are left out. On a directed layer the neighbours are the successors of
        the node, or its predecessors for edges into it.
        """
        network, layer = item.network, item.request.layer
        allowed = network.get_present(p).copy()
        allowed[[end, *excluded]] = False
        if incoming and network.directed[layer]:
            edges = network.edges[layer]
            sources, targets = edges.get_ends(p)
            allowed[sources[edges.get_present(p) & (targets == end)]] = False
        else:
            allowed[network.get_neighbours(layer, end, p)] = False
        return allowed

    @staticmethod
    def _get_independent(weights: Array, allowed: npt.NDArray[np.bool_], rng: np.random.Generator) -> list[int]:
        """Return the allowed rows that each join on their own with their weight.

        The weight is clipped to `[0, 1]` and taken as probability.

        Args:
            weights:
                The weight of every node row.

            allowed:
                Whether every node row may join.

            rng:
                The random number generator.

        Returns:
            rows:
                The rows that join, in increasing order.
        """
        candidates = np.flatnonzero(allowed)
        chances = np.clip(weights[candidates], 0.0, 1.0)
        return [int(row) for row in candidates[rng.random(candidates.size) < chances]]

    def _join(
        self,
        item: _CompiledRequest,
        end: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
        excluded: tuple[int, ...] = (),
    ) -> None:
        """Join a node to new ends drawn by the weights of a request.

        An edge request gives the values of the new edges. The new edges leave the node, enter it, or go both ways on a
        directed layer, by the direction of the request. Independent ends join every candidate on its own, apart for
        each way. With candidates or a score, every new end is the candidate of the smallest score among the candidates
        drawn by the weights.
        """
        request, network = item.request, item.network
        weights = self._get_weights(item, end, t, x, p)
        directions = ['out', 'in'] if request.direction == 'both' else [request.direction]
        if request.independent:
            pairs = [
                (end, other) if direction == 'out' else (other, end)
                for direction in directions
                for other in self._get_independent(
                    weights,
                    self._get_allowed(item, end, p, incoming=direction == 'in', excluded=excluded),
                    rng,
                )
            ]
        else:
            allowed = self._get_allowed(item, end, p, incoming=request.direction == 'in', excluded=excluded)
            if request.candidates > 1 or request.score is not None:
                drawn = self._choose(item, end, t, x, p, weights=weights, allowed=allowed, rng=rng)
            else:
                drawn = self._draw(weights, allowed, request.edges, rng)
            pairs = [
                (end, other) if direction == 'out' else (other, end) for other in drawn for direction in directions
            ]
        for ends in pairs:
            values = self._get_initial_values(request, rng) if request.kind == 'add-edge' else {}
            self._add_edge(network, request.layer, ends, x, p, values=values)

    def _join_further(
        self,
        item: _CompiledRequest,
        node: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Join a new node to further ends after its first ones, one at a time.

        Each further end is, with the probability `closing` of the request, a neighbour of a first contact of the node
        drawn uniformly, which closes a triangle, and otherwise a node drawn by the weights of the request at the
        network with the edges added so far. Without a free neighbour of a first contact the end is drawn by the
        weights.

        Args:
            item:
                The compiled request, an `'add-node'` request with further edges.

            node:
                The row of the new node, joined to its first contacts.

            t:
                The time.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.
        """
        request, network = item.request, item.network
        around = np.zeros_like(network.get_present(p))
        for contact in self._get_adjacent(network, request.layer, node, p):
            around[self._get_adjacent(network, request.layer, int(contact), p)] = True
        directions = ['out', 'in'] if request.direction == 'both' else [request.direction]
        for _ in range(request.further):
            allowed = self._get_allowed(item, node, p, incoming=request.direction == 'in')
            closing = allowed & around
            if closing.any() and rng.random() < request.closing:
                drawn = self._draw(np.ones(closing.size), closing, 1, rng)
            else:
                drawn = self._draw(self._get_weights(item, node, t, x, p), allowed, 1, rng)
            for other in drawn:
                for direction in directions:
                    ends = (node, other) if direction == 'out' else (other, node)
                    self._add_edge(network, request.layer, ends, x, p, values={})

    def _choose(
        self,
        item: _CompiledRequest,
        end: int,
        t: float,
        x: Array,
        p: Array,
        *,
        weights: Array,
        allowed: npt.NDArray[np.bool_],
        rng: np.random.Generator,
    ) -> list[int]:
        """Return the new ends of a node.

        Each is the candidate of the smallest score among candidates drawn by weight.

        Args:
            item:
                The compiled request, with its number of candidates and its score.

            end:
                The node row the new edges start from.

            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector.

            weights:
                The weight of every node row.

            allowed:
                Whether every node row may join the node.

            rng:
                The random number generator.

        Returns:
            ends:
                The chosen node rows, one per new edge while candidates remain.
        """
        request = item.request
        scores = self._get_scores(item, end, t, x, p)
        allowed = allowed.copy()
        chosen = []
        for _ in range(request.edges):
            candidates = self._draw(weights, allowed, request.candidates, rng)
            if not candidates:
                break
            best = min(candidates, key=lambda row: scores[row])
            chosen.append(best)
            allowed[best] = False
        return chosen

    def _join_pairs(self, item: _CompiledRequest, t: float, x: Array, p: Array, *, rng: np.random.Generator) -> None:
        """Add the edges of a request that runs once per step.

        Each edge is the candidate pair of the smallest score. Every candidate joins two distinct nodes not yet joined,
        drawn uniformly by rejection, and the score of a pair is the score of its second node read from the first. A
        network where no unjoined pair turns up in a bounded number of draws gets no edge.

        Args:
            item:
                The compiled request.

            t:
                The time.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.
        """
        request, network = item.request, item.network
        for _ in range(request.edges):
            pairs = [
                pair for pair in (self._get_pair(item, p, rng) for _ in range(request.candidates)) if pair is not None
            ]
            if not pairs:
                return
            best = (
                min(pairs, key=lambda pair: self._get_scores(item, pair[0], t, x, p)[pair[1]])
                if item.score
                else pairs[0]
            )
            self._add_edge(network, request.layer, best, x, p, values=self._get_initial_values(request, rng))

    @staticmethod
    def _get_pair(item: _CompiledRequest, p: Array, rng: np.random.Generator, tries: int = 100) -> Pair | None:
        """Return two distinct present nodes not yet joined in the layer of a request.

        They are drawn uniformly, and `None` is returned when there are none.

        Args:
            item:
                The compiled request.

            p:
                The parameter vector.

            rng:
                The random number generator.

            tries:
                The number of draws before giving up.

        Returns:
            pair:
                The source and target node rows, or `None` when every draw met joined nodes.
        """
        network, layer = item.network, item.request.layer
        nodes = np.flatnonzero(network.get_present(p))
        if nodes.size < MIN_EDGE_HYPEREDGE:
            return None
        for _ in range(tries):
            first, second = (int(node) for node in rng.choice(nodes, size=2, replace=False))
            if second not in network.get_neighbours(layer, first, p):
                return first, second
        return None

    def _close(
        self,
        item: _CompiledRequest,
        node: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Join two neighbours of a node that are not yet joined.

        Without such a pair, the node joins new ends. The pair is drawn uniformly by rejection among the pairs of
        neighbours, after counting the pairs already joined. A node with fewer than two neighbours, or whose neighbours
        are all joined, joins new ends instead.

        Args:
            item:
                The compiled request.

            node:
                The node row.

            t:
                The time.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.
        """
        request, network = item.request, item.network
        neighbours = np.unique(network.get_neighbours(request.layer, node, p))
        edges = network.edges[request.layer]
        sources, targets = edges.get_ends(p)
        inside = edges.get_present(p) & np.isin(sources, neighbours) & np.isin(targets, neighbours)
        joined = {
            network.get_order_ends(None, int(a), int(b)) for a, b in zip(sources[inside], targets[inside], strict=True)
        }
        if len(joined) >= neighbours.size * (neighbours.size - 1) // 2:
            self._join(item, node, t, x, p, rng=rng)
            return
        while True:
            first, second = (int(other) for other in rng.choice(neighbours, size=2, replace=False))
            if network.get_order_ends(None, first, second) not in joined:
                values = self._get_initial_values(request, rng)
                self._add_edge(network, request.layer, (first, second), x, p, values=values)
                return

    @staticmethod
    def _get_adjacent(network: _NetworkRows, layer: str | None, node: int, p: Array) -> Indices:
        """Return the node rows joined to a node in a layer in either direction."""
        edges = network.edges[layer]
        sources, targets = edges.get_ends(p)
        present = edges.get_present(p)
        return np.unique(np.concatenate([targets[present & (sources == node)], sources[present & (targets == node)]]))

    def _contract(
        self,
        item: _CompiledRequest,
        node: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Merge a neighbour drawn by the weights of a request into a node.

        The node keeps the union of their links. The edges of the neighbour move to the node on every layer, an edge
        that would join the node to itself or repeat one of its links is freed, and the neighbour then leaves with its
        hyperedges.

        Args:
            item:
                The compiled request.

            node:
                The node row that keeps the links.

            t:
                The time.

            x:
                The state vector.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.
        """
        network = item.network
        allowed = np.zeros(network.nodes[0].active.rows, dtype=bool)
        allowed[self._get_adjacent(network, item.request.layer, node, p)] = True
        allowed[node] = False
        drawn = self._draw(self._get_weights(item, node, t, x, p), allowed, 1, rng)
        if not drawn:
            return
        other = drawn[0]
        for layer, edges in network.edges.items():
            sources, targets = edges.get_ends(p)
            present = edges.get_present(p)
            links = {(int(a), int(b)) for a, b in zip(sources[present], targets[present], strict=True)}
            for row in np.flatnonzero(present & ((sources == other) | (targets == other))):
                first, second = (node if end == other else int(end) for end in (sources[row], targets[row]))
                ends = network.get_order_ends(layer, first, second)
                if first == second or ends in links:
                    self._clear(edges, int(row), p)
                    continue
                links.add(ends)
                self._set_ends(edges, int(row), ends, p)
        self._remove_node(network, other, p)

    def _duplicate(
        self,
        item: _CompiledRequest,
        node: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Add a copy of a node.

        The copy inherits its links with a probability, may join it, and joins new ends. The copy takes the values of
        the node, overridden by the values of the request, and every inherited edge takes the values of the edge it
        copies. New ends are drawn among the nodes joined to neither.

        Args:
            item:
                The compiled request.

            node:
                The node row to duplicate.

            t:
                The time.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.
        """
        request, network, layer = item.request, item.network, item.request.layer
        drawn = self._get_initial_values(request, rng)
        copy = network.nodes[0].take_row(p)
        for group in network.nodes:
            values = {
                name: self._get_row_slice(entry, node, x if is_state else p)
                for name, (entry, is_state) in group.variables.items()
            }
            self._write(group, copy, x, p, {**values, **drawn})
        edges = network.edges[layer]
        sources, targets = edges.get_ends(p)
        parents = self._get_adjacent(network, layer, node, p)
        for row in np.flatnonzero(edges.get_present(p) & ((sources == node) | (targets == node))):
            if rng.random() >= request.inherit:
                continue
            ends = tuple(copy if end == node else int(end) for end in (sources[row], targets[row]))
            values = {
                name: self._get_row_slice(entry, int(row), x if is_state else p)
                for name, (entry, is_state) in edges.variables.items()
            }
            self._add_edge(network, layer, (ends[0], ends[1]), x, p, values=values)
        if rng.random() < request.parent:
            self._add_edge(network, layer, (node, copy), x, p, values={})
        if request.edges > 0 or request.independent:
            self._join(item, copy, t, x, p, rng=rng, excluded=(node, *(int(row) for row in parents)))

    @staticmethod
    def _get_row_slice(entry: Entry, row: int, vector: Array) -> Array:
        """Return a copy of the values of a variable in a row of its group."""
        start = entry.start + row * entry.columns
        return vector[start : start + entry.columns].copy()

    def _attach(
        self,
        item: _CompiledRequest,
        node: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Form a hyperedge of a node with other nodes drawn by the weights of a request.

        The hyperedge is formed after the ends of an edge. A new node with edges to draw and no independent ends joins
        every other member of the hyperedge by an edge, and the hyperedge lists the ends of a drawn edge first and the
        new node last, so an edge joins its first two members. Otherwise every other member is drawn by the weights, the
        node is the last member, and a new node draws its edges apart. A network with too few nodes for the hyperedge
        forms none.

        Args:
            item:
                The compiled request, whose request has a hyperedge.

            node:
                The node row of the new node or of the node that forms the hyperedge.

            t:
                The time.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            rng:
                The random number generator.
        """
        request, network = item.request, item.network
        size = int(request.hyperedge or 0)
        anchored = request.kind == 'add-node' and request.edges > 0 and not request.independent
        members: list[int] = []
        if anchored and size > MIN_EDGE_HYPEREDGE:
            edges = network.edges[request.layer]
            present = np.flatnonzero(edges.get_present(p))
            if present.size:
                sources, targets = edges.get_ends(p)
                row = int(rng.choice(present))
                members = [int(sources[row]), int(targets[row])]
        allowed = network.get_present(p).copy()
        allowed[[node, *members]] = False
        members += self._draw(self._get_weights(item, node, t, x, p), allowed, size - 1 - len(members), rng)
        if len(members) == size - 1:
            if anchored:
                for other in members:
                    self._add_edge(network, request.layer, (other, node), x, p, values={})
            self._add_hyperedge(item, [*members, node], x, p)
        if request.kind == 'add-node' and not anchored:
            self._join(item, node, t, x, p, rng=rng)

    def _add_hyperedge(self, item: _CompiledRequest, members: list[int], x: Array, p: Array) -> None:
        """Write a new hyperedge of member node rows into the variable group on hyperedges.

        It goes into the first free row of the group.

        Args:
            item:
                The compiled request.

            members:
                The node rows of the members, in hyperedge order.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

        Raises:
            ValidationError:
                The network has no variable group on its hyperedges, or the hyperedge holds more members than its
                rows have columns.
        """
        hyperedges = item.network.hyperedges
        if hyperedges is None or hyperedges.members is None:
            error_msg = f'{item.owner} forms hyperedges on a network without a variable group on its hyperedges.'
            raise ValidationError(error_msg)
        width = hyperedges.members.columns
        if len(members) > width:
            error_msg = f'{item.owner} forms a hyperedge of {len(members)} members, but the rows hold {width}.'
            raise ValidationError(error_msg)
        row = hyperedges.take_row(p)
        self._write(hyperedges, row, x, p, {})
        start = hyperedges.members.start + row * width
        p[start : start + width] = [*members, *([-1] * (width - len(members)))]

    @staticmethod
    def _get_kept(item: _CompiledRequest, row: int, p: Array) -> int:
        """Return the node row of the end of an edge row that a request keeps.

        It is the source or the target of the edge by `keep`, and the source of an undirected edge is its first end in
        node order.

        Args:
            item:
                The compiled request, which runs for every edge of its layer.

            row:
                The edge row.

            p:
                The parameter vector.

        Returns:
            node:
                The node row of the kept end.
        """
        sources, targets = item.network.edges[item.request.layer].get_ends(p)
        return int(sources[row] if item.request.keep == 'source' else targets[row])

    def _rewire(
        self,
        item: _CompiledRequest,
        row: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
    ) -> None:
        """Move the free end of an edge row to a node drawn by the weights of a request."""
        request, network = item.request, item.network
        edges = network.edges[request.layer]
        kept = self._get_kept(item, row, p)
        allowed = self._get_allowed(item, kept, p)
        chosen = self._draw(self._get_weights(item, kept, t, x, p), allowed, 1, rng)
        if not chosen:
            return
        ends = (kept, chosen[0]) if request.keep == 'source' else (chosen[0], kept)
        first, second = network.get_order_ends(request.layer, *ends)
        self._set_ends(edges, row, (first, second), p)

    def _execute(
        self,
        item: _CompiledRequest,
        row: int,
        t: float,
        x: Array,
        p: Array,
        *,
        rng: np.random.Generator,
        drawn: Mapping[str, object] | None = None,
    ) -> None:
        """Apply one request for one row.

        A row whose node, edge, or hyperedge is no longer present is skipped. An `'add-edge'` request for an edge row
        starts its new edges from the kept end of the edge, and a request with a mark sets it to 1 on the row.
        """
        request, network = item.request, item.network
        if not self._holds(item, row, p):
            return
        kind = request.kind
        if kind in {'add-node', 'replace-node'}:
            if kind == 'replace-node':
                self._remove_node(network, row, p)
            values = self._get_initial_values(request, rng) if drawn is None else drawn
            node = self._add_node(network, x, p, values)
            change = self._join if request.hyperedge is None else self._attach
            change(item, node, t, x, p, rng=rng)
            if request.further:
                self._join_further(item, node, t, x, p, rng=rng)
        elif kind == 'add-edge' and item.rows == 'single':
            self._join_pairs(item, t, x, p, rng=rng)
        elif kind == 'add-edge' and item.rows == 'edge':
            self._join(item, self._get_kept(item, row, p), t, x, p, rng=rng)
        elif kind in {'remove-node', 'remove-edge', 'remove-hyperedge'}:
            self._remove(item, row, p)
        else:
            changes: dict[str, Callable[..., None]] = {
                'add-edge': self._join,
                'close-triangle': self._close,
                'contract-edge': self._contract,
                'duplicate-node': self._duplicate,
                'add-hyperedge': self._attach,
                'rewire': self._rewire,
            }
            changes[kind](item, row, t, x, p, rng=rng)
        if request.mark is not None:
            self._mark(item, row, x, p)

    @staticmethod
    def _get_marked(item: _CompiledRequest) -> tuple[_CapacityRows, ...]:
        """Return the groups of the rows a request runs for that hold its mark.

        Args:
            item:
                The compiled request.

        Returns:
            groups:
                The groups on the nodes, the edge group of the layer, or the group on the hyperedges, whose variables
                include the mark.
        """
        network = item.network
        if item.rows == 'edge':
            groups: tuple[_CapacityRows, ...] = (network.edges[item.request.layer],)
        elif item.rows == 'node':
            groups = network.nodes
        elif item.rows == 'hyperedge' and network.hyperedges is not None:
            groups = (network.hyperedges,)
        else:
            groups = ()
        return tuple(group for group in groups if item.request.mark in group.variables)

    def _mark(self, item: _CompiledRequest, row: int, x: Array, p: Array) -> None:
        """Set the mark of a request to 1 on the row it fired for.

        A row that no longer holds a member is left unmarked.

        Args:
            item:
                The compiled request, which has a mark.

            row:
                The row.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.
        """
        for group in self._get_marked(item):
            if not group.get_present(p)[row]:
                continue
            entry, is_state = group.variables[str(item.request.mark)]
            vector = x if is_state else p
            start = entry.start + row * entry.columns
            vector[start : start + entry.columns] = 1.0

    def _remove(self, item: _CompiledRequest, row: int, p: Array) -> None:
        """Remove the node, the edge, or the hyperedge of a row by the kind of a request.

        Args:
            item:
                The compiled request, `'remove-node'`, `'remove-edge'`, or `'remove-hyperedge'`.

            row:
                The row.

            p:
                The parameter vector, changed in place.
        """
        network, kind = item.network, item.request.kind
        if kind == 'remove-node':
            self._remove_node(network, row, p)
        elif kind == 'remove-edge':
            self._clear(network.edges[item.request.layer], row, p)
        elif network.hyperedges is not None:
            self._clear(network.hyperedges, row, p)

    @staticmethod
    def _holds(item: _CompiledRequest, row: int, p: Array) -> bool:
        """Return whether the node, edge, or hyperedge of the row of a request is present.

        A request of one run returns `True`.

        Args:
            item:
                The compiled request.

            row:
                The row it runs for.

            p:
                The parameter vector.

        Returns:
            present:
                Whether the row holds a member.
        """
        network = item.network
        if item.rows == 'edge':
            return bool(network.edges[item.request.layer].get_present(p)[row])
        if item.rows == 'node':
            return bool(network.get_present(p)[row])
        if item.rows == 'hyperedge':
            return network.hyperedges is not None and bool(network.hyperedges.get_present(p)[row])
        return True

    @staticmethod
    def _get_initial_values(request: _TopologyRequest, rng: np.random.Generator) -> dict[str, object]:
        """Return the values of a new node or edge of a request.

        Values given as functions of the generator are drawn.
        """
        return {name: value(rng) if callable(value) else value for name, value in request.values}

    @staticmethod
    def _get_row_values(group: _CapacityRows, row: int, x: Array, p: Array) -> dict[str, Array]:
        """Return the values of the member in a row of a group by dotted name."""
        values = {}
        for entry, is_state in group.variables.values():
            start = entry.start + row * entry.columns
            values[entry.name] = (x if is_state else p)[start : start + entry.columns]
        return values

    @staticmethod
    def _get_new_values(group: _CapacityRows, values: Mapping[str, object]) -> dict[str, Array]:
        """Return the values a new member of a group would take by dotted name.

        They are the given values or the defaults.
        """
        return {
            entry.name: np.broadcast_to(np.asarray(values.get(name, group.defaults[name]), dtype=float), entry.columns)
            for name, (entry, _) in group.variables.items()
        }

    @staticmethod
    def _write(group: _CapacityRows, row: int, x: Array, p: Array, values: Mapping[str, object]) -> None:
        """Start a member in a row and mark the row present.

        The member takes the given values or the defaults.

        Args:
            group:
                The variable group.

            row:
                The row.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            values:
                The values of the new member by variable name, which override the defaults.
        """
        for name, (entry, is_state) in group.variables.items():
            vector = x if is_state else p
            value = values.get(name, group.defaults[name])
            start = entry.start + row * entry.columns
            vector[start : start + entry.columns] = np.broadcast_to(np.asarray(value, dtype=float), (entry.columns,))
        p[group.active.start + row] = 1.0

    @staticmethod
    def _clear(group: _CapacityRows, row: int, p: Array) -> None:
        """Mark a row free.

        Args:
            group:
                The variable group.

            row:
                The row.

            p:
                The parameter vector, changed in place.
        """
        p[group.active.start + row] = 0.0

    def _add_node(self, network: _NetworkRows, x: Array, p: Array, values: Mapping[str, object]) -> int:
        """Add a node in the first free node row of every group on the nodes.

        Args:
            network:
                The network.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            values:
                The values of the new node by variable name.

        Returns:
            row:
                The node row.
        """
        row = network.nodes[0].take_row(p)
        for group in network.nodes:
            self._write(group, row, x, p, values)
        return row

    def _add_edge(
        self,
        network: _NetworkRows,
        layer: str | None,
        ends: Pair,
        x: Array,
        p: Array,
        *,
        values: Mapping[str, object],
    ) -> None:
        """Add an edge between two node rows to a layer.

        Args:
            network:
                The network.

            layer:
                The layer.

            ends:
                The source and target node rows.

            x:
                The state vector, changed in place.

            p:
                The parameter vector, changed in place.

            values:
                The values of the new edge by variable name.
        """
        edges = network.edges[layer]
        row = edges.take_row(p)
        first, second = network.get_order_ends(layer, *ends)
        self._write(edges, row, x, p, values)
        self._set_ends(edges, row, (first, second), p)

    @staticmethod
    def _set_ends(edges: _CapacityRows, row: int, ends: Pair, p: Array) -> None:
        """Write the source and target node of an edge row into the parameter vector.

        Args:
            edges:
                The rows of an edge group.

            row:
                The edge row.

            ends:
                The source and target node rows.

            p:
                The parameter vector, changed in place.

        Raises:
            ValidationError:
                The group is a group on the nodes, whose rows have no ends.
        """
        if edges.source is None or edges.target is None:
            error_msg = 'Only the rows of an edge group have a source and a target node.'
            raise ValidationError(error_msg)
        p[edges.source.start + row], p[edges.target.start + row] = ends

    def _remove_node(self, network: _NetworkRows, row: int, p: Array) -> None:
        """Remove a node with every edge that joins it and every hyperedge that holds it.

        Args:
            network:
                The network.

            row:
                The node row.

            p:
                The parameter vector, changed in place.
        """
        for group in network.nodes:
            self._clear(group, row, p)
        for edges in network.edges.values():
            sources, targets = edges.get_ends(p)
            for edge in np.flatnonzero(edges.get_present(p) & ((sources == row) | (targets == row))):
                self._clear(edges, int(edge), p)
        hyperedges = network.hyperedges
        if hyperedges is not None and hyperedges.members is not None:
            holding = hyperedges.get_present(p) & (hyperedges.get_hyperedges(p) == row).any(axis=1)
            for hyperedge in np.flatnonzero(holding):
                self._clear(hyperedges, int(hyperedge), p)

    @staticmethod
    def _request_of(law: object) -> _TopologyRequest | None:
        """Return the checked topology request an update or jump law targets.

        A law that targets states returns `None`.

        Args:
            law:
                The law.

        Returns:
            request:
                The request.

        Raises:
            ValidationError:
                The kind or a setting of the request is bad.
        """
        request = _TopologyRequest._get_request_of(law)
        if isinstance(law, UpdateLaw | JumpLaw) and request is not None:
            law._check()
        return request

    @staticmethod
    def _changes_edges(request: _TopologyRequest) -> bool:
        """Check whether a request changes the edges of its layer.

        Edge requests and new nodes that join others change them.

        Args:
            request:
                The request.

        Returns:
            changes:
                Whether the request adds, removes, or rewires edges of its layer.
        """
        joins = request.edges > 0 or request.independent
        return request._is_edge_change() or (request.kind in {'add-node', 'replace-node'} and joins)
