"""Define the record of a change of a network that a law requests."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

from ...enums import TopologyKind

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
REQUEST_PARAMS = (
    'edges',
    'toward',
    'keep',
    'layer',
    'values',
    'hyperedge',
    'independent',
    'direction',
    'candidates',
    'score',
    'one',
    'inherit',
    'parent',
    'further',
    'closing',
    'mark',
)


@dataclass(frozen=True, eq=False)
class _TopologyRequest:
    """The kind and the settings of a change of a network that a law requests.

    An update law or a jump law with `request` and `request_params` builds it, such as
    `UpdateLaw(None, 0.1, request='rewire', request_params={'keep': 'target'})`, and the topology kernel reads it.
    `UpdateLaw` lists the meaning of every setting.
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

    def _is_edge_change(self) -> bool:
        """Return whether the request changes the edges of a node, such as a rewiring, rather than its nodes."""
        return self.kind in EDGE_KINDS
