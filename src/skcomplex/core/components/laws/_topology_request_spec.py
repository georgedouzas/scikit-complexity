"""Define the topology request spec."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

from ...base import BaseSpec
from ...enums import TopologyKind
from ...errors import ValidationError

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
HYPEREDGE_KINDS = frozenset({TopologyKind.ADD_NODE, TopologyKind.ADD_HYPEREDGE})
ENDS = ('source', 'target')
DIRECTIONS = ('out', 'in', 'both')
MIN_HYPEREDGE = 2


@dataclass(frozen=True, eq=False)
class TopologyRequestSpec(BaseSpec):
    """A spec of a change of a network, such as a new edge, that a law requests.

    It is the target of a law that changes a network as it runs, such as `UpdateLaw(TopologyRequestSpec('rewire'),
    0.1)` inside an interaction on the edges of a network, which moves one end of every edge with probability 0.1 at
    every step. The value of an `UpdateLaw` is the chance that the request fires at every step for the member or edge
    the law runs for, and `JumpLaw(rate, {request: 1})` fires it at a rate. The requests that fire apply after the
    step, in the order of the members and edges, and add or remove the members of the groups on the nodes, the edges,
    or the hyperedges of the network. New ends are drawn among the nodes present that are not yet joined to the node,
    with weights `toward`. Friends make and drop ties, a web page draws links in proportion to the links it has, and a
    gene is copied in the network of the proteins of a cell.

    Read more in the user guide, under Laws.

    Args:
        kind:
            `'add-edge'`, `'remove-edge'`, or `'rewire'` to change the edges of its layer, `'add-node'`,
            `'remove-node'`, or `'replace-node'` to change the nodes, `'add-hyperedge'` or `'remove-hyperedge'` to
            change the hyperedges, `'close-triangle'` to join two neighbours of a node, `'contract-edge'` to merge a
            neighbour into a node, or `'duplicate-node'` to copy a node. `'add-edge'` runs for a node, which joins
            `edges` new ends, or for an edge, whose kept end joins them. `'replace-node'` removes the node and adds a
            new node that joins new ends like `'add-node'`. `'add-hyperedge'` runs for a node, which forms a new
            hyperedge with `hyperedge - 1` other nodes drawn by `toward`, and `'remove-hyperedge'` runs for every
            hyperedge and removes it. `'close-triangle'` joins two neighbours of the node that are not yet joined,
            drawn uniformly, or for a node without such a pair joins it to `edges` nodes like `'add-edge'`.
            `'contract-edge'` draws a neighbour by `toward` and merges it into the node, which keeps the links of both
            on every layer. `'duplicate-node'` adds a copy of the node with its values, which joins new ends among the
            nodes joined to neither like a new node.

        edges:
            The number of edges a new node or a node adding edges joins to other nodes.

        toward:
            A function of the namespace of a candidate node that returns its weight for a new end, such as
            `lambda node: neighbors(1)` for the degree of preferential attachment, or `None` for equal weights. The
            namespace holds the node the new edge starts from as `node.source`.

        keep:
            The end of an edge that a rewiring keeps, and that an `'add-edge'` request fired for an edge starts its new
            edges from, `'source'` or `'target'`. The source of an undirected edge is its first end in node order.

        layer:
            The layer whose edges the request changes, or `None` for the graph of the network.

        values:
            The initial values of a new node or edge as pairs of a name and a value, or a function of the random
            generator that draws the value for every new node or edge, or nothing for the defaults of its element.

        hyperedge:
            The size of the hyperedge a new node or the node of `'add-hyperedge'` forms with existing nodes, or `None`
            for no hyperedge. A new node with at least one edge to draw and no `independent` ends joins each member by
            an edge in place of `edges`, and its first two existing members are the ends of an edge drawn uniformly.
            Otherwise every other member is drawn by `toward`, and the hyperedge adds no edge.

        independent:
            Whether every candidate node becomes a new end on its own with the probability `toward`, clipped to
            `[0, 1]`, in place of `edges` ends drawn by weight.

        direction:
            The direction of the new edges of a node on a directed layer: `'out'` from the node, `'in'` into it, or
            `'both'` for an edge each way, drawn apart with `independent` ends.

        candidates:
            The number of candidate edges an `'add-edge'` request draws for every edge it adds, keeping the one of the
            smallest `score`. A request without a target runs once per step, and each of its candidates joins two
            nodes not yet joined, drawn uniformly.

        score:
            A function of the namespace of a candidate end that returns the score of its edge, which reads the other
            end as `node.source`, such as the product of the sizes of the components the edge joins, or `None` for
            the first candidate. The candidate of the smallest score is added, so a negated score adds the largest.

        one:
            Whether the request runs at every step for one member drawn uniformly among the members present, in place
            of every member.

        inherit:
            The probability that the copy of `'duplicate-node'` inherits each link of the node.

        parent:
            The probability that the copy of `'duplicate-node'` joins the node.

        further:
            The number of further edges a new node of `'add-node'` adds in the same step after its first `edges`, one
            at a time. Each joins a neighbour of a first contact drawn uniformly with probability `closing`, closing a
            triangle, and otherwise a node drawn by `toward` at the network with the edges added so far, so the weight
            may read the first contacts. Without a free neighbour of a first contact the end is drawn by `toward`.

        closing:
            The probability that a further edge of a new node joins a neighbour of one of its first contacts.

        mark:
            The name of a variable of the member or edge the request fires for, set to 1 when it fires, such as
            `'added'` for a link that has added its shortcut, or `None` for no mark. A law that reads the mark fires
            the request only once.

    See Also:
        UpdateLaw: Fires the request with a chance at every step.
        JumpLaw: Fires the request at a rate.

    Examples:
        >>> from skcomplex.core.components.laws import TopologyRequestSpec, UpdateLaw
        >>> UpdateLaw(TopologyRequestSpec('rewire', keep='target'), 0.1).target.keep
        'target'
    """

    kind: str
    edges: int = 1
    toward: Callable[[SimpleNamespace], object] | None = None
    keep: str = 'source'
    layer: str | None = None
    values: tuple[tuple[str, object], ...] = ()
    hyperedge: int | None = None
    independent: bool = False
    direction: str = 'out'
    candidates: int = 1
    score: Callable[[SimpleNamespace], object] | None = None
    one: bool = False
    inherit: float = 1.0
    parent: float = 0.0
    further: int = 0
    closing: float = 1.0
    mark: str | None = None

    def _check(self) -> None:
        """Raise an error for an unknown kind, end, or direction, or a bad number.

        Raises:
            ValidationError:
                The kind, the kept end, or the direction is unknown, the mark is not a name, the number of edges is
                negative or not whole, a hyperedge has fewer than two members or belongs to a request other than
                `'add-node'` and `'add-hyperedge'`, `'add-hyperedge'` has no hyperedge, the candidates are not a whole
                number of at least 1 or belong to a request other than `'add-edge'` or to independent ends, a score is
                not callable or belongs to a request other than `'add-edge'`, a probability of duplication lies
                outside `[0, 1]`, or further edges are not a whole number, belong to a request other than `'add-node'`
                with first edges drawn by weight, or close triangles with a probability outside `[0, 1]`.
        """
        if self.kind not in TopologyKind:
            error_msg = f'Unknown topology request {self.kind!r}. Use one of {", ".join(TopologyKind)}.'
            raise ValidationError(error_msg)
        if self.keep not in ENDS:
            error_msg = f'A rewiring keeps the source or the target of its edge, not {self.keep!r}.'
            raise ValidationError(error_msg)
        if self.direction not in DIRECTIONS:
            error_msg = f'New edges leave a node, enter it, or both, {", ".join(DIRECTIONS)}, not {self.direction!r}.'
            raise ValidationError(error_msg)
        if self.mark is not None and (not isinstance(self.mark, str) or not self.mark):
            error_msg = f'A request marks a variable named by a string, not {self.mark!r}.'
            raise ValidationError(error_msg)
        if int(self.edges) != self.edges or self.edges < 0:
            error_msg = f'A topology request adds a whole number of edges of at least 0, not {self.edges!r}.'
            raise ValidationError(error_msg)
        self._check_choice()
        self._check_duplication()
        self._check_further()
        if self.hyperedge is None:
            if self.kind == 'add-hyperedge':
                error_msg = "An 'add-hyperedge' request forms a hyperedge of a size. Give it `hyperedge`."
                raise ValidationError(error_msg)
            return
        if int(self.hyperedge) != self.hyperedge or self.hyperedge < MIN_HYPEREDGE:
            error_msg = f'A node forms a hyperedge of a whole number of at least 2 members, not {self.hyperedge!r}.'
            raise ValidationError(error_msg)
        if self.kind not in HYPEREDGE_KINDS:
            error_msg = (
                f'A {self.kind!r} request forms no hyperedge. Only a request that adds a node or a hyperedge takes one.'
            )
            raise ValidationError(error_msg)

    def _check_choice(self) -> None:
        """Raise an error for candidates or a score outside an `'add-edge'` request.

        Raises:
            ValidationError:
                The candidates are not a whole number of at least 1, or more than one belong to a request other than
                `'add-edge'` or to independent ends, or the score is not callable or belongs to another request.
        """
        if int(self.candidates) != self.candidates or self.candidates < 1:
            error_msg = f'A request draws a whole number of at least 1 candidates, not {self.candidates!r}.'
            raise ValidationError(error_msg)
        chooses = self.candidates > 1 or self.score is not None
        if chooses and (self.kind != 'add-edge' or self.independent):
            error_msg = (
                f'A {self.kind!r} request chooses among candidates. Only an \'add-edge\' request without independent '
                'ends takes candidates and a score.'
            )
            raise ValidationError(error_msg)
        if self.score is not None and not callable(self.score):
            error_msg = f'The score of a request is {self.score!r}. Give a function of the namespace, or None.'
            raise ValidationError(error_msg)

    def _check_duplication(self) -> None:
        """Raise an error for a probability of duplication outside `[0, 1]`.

        Raises:
            ValidationError:
                The probability that a copy inherits a link or joins its original lies outside `[0, 1]`.
        """
        for name in ('inherit', 'parent'):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                error_msg = f'The duplication probability {name} is {value!r}. Give a number in [0, 1].'
                raise ValidationError(error_msg)

    def _check_further(self) -> None:
        """Raise an error for further edges outside a new node with first edges.

        Raises:
            ValidationError:
                The further edges are not a whole number of at least 0, or belong to a request other than `'add-node'`
                or to one without first edges, with independent ends, or with a hyperedge, or the probability of
                closing a triangle lies outside `[0, 1]`.
        """
        if int(self.further) != self.further or self.further < 0:
            error_msg = f'A new node adds a whole number of further edges of at least 0, not {self.further!r}.'
            raise ValidationError(error_msg)
        if not 0 <= self.closing <= 1:
            error_msg = f'The probability of closing a triangle is {self.closing!r}. Give a number in [0, 1].'
            raise ValidationError(error_msg)
        drawn = self.kind == 'add-node' and self.edges > 0 and not self.independent and self.hyperedge is None
        if self.further and not drawn:
            error_msg = (
                f'A {self.kind!r} request adds further edges. Only an \'add-node\' request with first edges drawn by '
                'weight, without independent ends or a hyperedge, takes them.'
            )
            raise ValidationError(error_msg)
