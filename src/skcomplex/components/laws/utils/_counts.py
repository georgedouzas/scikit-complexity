"""Define the counts of the nodes, edges, and hyperedges of a changing network."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass
from types import SimpleNamespace

from ....errors import ValidationError

MIN_HYPEREDGE = 2
COUNT_REQUESTS = {'node': 'remove-node', 'edge': 'remove-edge', 'hyperedge': 'remove-hyperedge'}


@dataclass(frozen=True, eq=False)
class _Count:
    """The count of a node, an edge, or a hyperedge, which a jump changes.

    Two counts are the same key of a change only when they are the same object, since the namespaces of their members
    are compared by identity.
    """

    kind: str
    members: tuple[SimpleNamespace, ...]

    @staticmethod
    def _get_members(kind: str, members: tuple[object, ...]) -> tuple[SimpleNamespace, ...]:
        """Return the members of a count, each the namespace of a role."""
        for member in members:
            if not isinstance(member, SimpleNamespace):
                error_msg = (
                    f'`{kind}` takes the members a role binds, such as `s.target`, not {member!r}. Pass the namespace '
                    'of the role.'
                )
                raise ValidationError(error_msg)
        return tuple(member for member in members if isinstance(member, SimpleNamespace))


def node(member: object) -> _Count:
    """Return the count of a node, 1 while it exists, for a jump to change.

    A jump whose `change` brings the count to 0 removes the node and every edge that ends on it, such as
    `jumps={'die': {'frequency': mu, 'change': {node(s.target): -1}}}` for a species that goes extinct at the rate `mu`.
    The node is the member of the role the interaction runs on.

    Read more in the user guide, under Networks.

    Args:
        member:
            The member, the namespace of a role such as `s.target`.

    Returns:
        count:
            The count of the node.

    Raises:
        ValidationError:
            The member is not the namespace of a role.

    See Also:
        edge: Returns the count of an edge.
        hyperedge: Returns the count of a hyperedge.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import node
        >>> node(SimpleNamespace()).kind
        'node'
    """
    return _Count('node', _Count._get_members('node', (member,)))


def edge(source: object, target: object) -> _Count:
    """Return the count of the edge between two nodes, for a jump to change.

    A jump whose `change` brings the count to 0 removes the edge, such as
    `jumps={'cut': {'probability': p, 'change': {edge(s.source, s.target): -1}}}` in an interaction along edges, which
    cuts every edge with the probability `p` a step.

    Read more in the user guide, under Networks.

    Args:
        source:
            The node the edge leaves, the namespace of a role such as `s.source`.

        target:
            The node the edge enters, such as `s.target`.

    Returns:
        count:
            The count of the edge.

    Raises:
        ValidationError:
            A node is not the namespace of a role.

    See Also:
        node: Returns the count of a node.
        hyperedge: Returns the count of a hyperedge.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import edge
        >>> len(edge(SimpleNamespace(), SimpleNamespace()).members)
        2
    """
    return _Count('edge', _Count._get_members('edge', (source, target)))


def hyperedge(*members: object) -> _Count:
    """Return the count of the hyperedge that joins some nodes, for a jump to change.

    A jump whose `change` brings the count to 0 removes the hyperedge, such as a group conversation that ends. The nodes
    are the members of the hyperedge the interaction runs on.

    Read more in the user guide, under Networks.

    Args:
        *members:
            The nodes the hyperedge joins, each the namespace of a role.

    Returns:
        count:
            The count of the hyperedge.

    Raises:
        ValidationError:
            A node is not the namespace of a role, or fewer than two are given.

    See Also:
        node: Returns the count of a node.
        edge: Returns the count of an edge.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import hyperedge
        >>> hyperedge(SimpleNamespace(), SimpleNamespace(), SimpleNamespace()).kind
        'hyperedge'
    """
    if len(members) < MIN_HYPEREDGE:
        error_msg = f'`hyperedge` joins two or more nodes, not {len(members)}. Pass the nodes it joins.'
        raise ValidationError(error_msg)
    return _Count('hyperedge', _Count._get_members('hyperedge', members))
