"""Define the counts of the nodes, edges, and hyperedges of a changing network."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, Expression

from ....errors import ValidationError

MIN_HYPEREDGE = 2
PATHS = SR.var('paths__i_j')
COUNT_REQUESTS = {'node': 'remove-node', 'edge': 'remove-edge', 'hyperedge': 'remove-hyperedge'}


@dataclass(frozen=True, eq=False)
class _Count:
    """The count of a node, an edge, or a hyperedge, which a jump changes.

    Two counts are the same key of a change only when they are the same object, since the namespaces of their members
    are compared by identity.
    """

    kind: str
    members: tuple[SimpleNamespace, ...]
    size: int | None = None

    @staticmethod
    def _get_members(kind: str, members: tuple[object, ...]) -> tuple[SimpleNamespace, ...]:
        """Return the members of a count, each the namespace of a role."""
        for member in members:
            if not isinstance(member, SimpleNamespace):
                error_msg = (
                    f'`{kind}` takes the members a law reads by path, such as '
                    f"`s.get_value('nodes', at='target')`, not {member!r}. Pass the member the path gives."
                )
                raise ValidationError(error_msg)
        return tuple(member for member in members if isinstance(member, SimpleNamespace))


@dataclass(frozen=True, eq=False)
class _Links:
    """The move or the copy of every link of a node to another node."""

    kind: str
    source: SimpleNamespace
    to: SimpleNamespace
    keep: object = 1.0
    parent: object = 0.0


class _Placeholder(SimpleNamespace):
    """The namespace of a member that a jump draws or creates, with a symbol per value.

    It stands for the member a jump creates, read with `at='created'`, whose `reset` sets its start values, and for the
    end of an edge a jump of an interaction along pairs draws, read with `at='j'`, whose `weight` the engine evaluates
    for every candidate.
    """

    def _get_value_name(self, item: object) -> str | None:
        """Return the name of the value a symbol of the member stands for, or `None`."""
        return next((name for name, value in vars(self).items() if value is item or str(value) == str(item)), None)


class _Created(_Placeholder):
    """The namespace of the member a jump creates."""


class _Drawn(_Placeholder):
    """The namespace of the end of an edge a jump of an interaction along pairs draws."""


def node(member: object) -> _Count:
    """Return the count of a node, 1 while it exists, for a jump to change.

    A jump whose `change` brings the count to 0 removes the node and every edge that ends on it, such as
    `jumps={'die': {'frequency': mu, 'change': {node(member): -1}}}` for a species that goes extinct at the rate `mu`.
    The node is the member the interaction runs on, read with `at='target'`.

    Read more in the user guide, under Networks.

    Args:
        member:
            The member, read by path such as `s.get_value('nodes', at='target')`.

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
    `jumps={'cut': {'probability': p, 'change': {edge(source, target): -1}}}`, with the ends read with `at='source'` and
    `at='target'`, in an interaction along edges, which cuts every edge with the probability `p` a step.

    Read more in the user guide, under Networks.

    Args:
        source:
            The node the edge leaves, read by path such as `s.get_value('nodes', at='source')`.

        target:
            The node the edge enters, such as `s.get_value('nodes', at='target')`.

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


def hyperedge(*members: object, size: int | None = None) -> _Count:
    """Return the count of the hyperedge that joins some nodes, for a jump to change.

    A jump whose `change` brings the count to 0 removes the hyperedge, such as a group conversation that ends. One
    member names the hyperedge itself, a member of a group on the hyperedges, such as `{hyperedge(member): -1}`. With
    `i`, `j`, and `created` the nodes read with `at='i'`, `at='j'`, and `at='created'`, a jump that adds 1 to
    `hyperedge(i, j, size=3)` forms a hyperedge of `i` and two nodes drawn by its `weight`, and
    `hyperedge(created, j, size=3)` one of a new node.

    Read more in the user guide, under Networks.

    Args:
        *members:
            The nodes the hyperedge joins, each read by path, with the drawn end read with `at='j'` last, or the one
            member of a group on the hyperedges.

        size:
            The number of nodes of a new hyperedge, when its last member, read with `at='j'`, stands for the drawn
            nodes, or `None` for the number of members.

    Returns:
        count:
            The count of the hyperedge.

    Raises:
        ValidationError:
            A node is not the namespace of a role, none is given, or `size` is less than their number.

    See Also:
        node: Returns the count of a node.
        edge: Returns the count of an edge.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import hyperedge
        >>> hyperedge(SimpleNamespace(), SimpleNamespace(), SimpleNamespace()).kind
        'hyperedge'
    """
    if not members or (len(members) < MIN_HYPEREDGE and size is not None):
        error_msg = (
            f'`hyperedge` joins two or more nodes, or names one hyperedge, not {len(members)} members with the size '
            f'{size!r}. Pass the nodes it joins, or the member of a group on the hyperedges.'
        )
        raise ValidationError(error_msg)
    if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size < len(members)):
        error_msg = f'The `size` of a hyperedge is a whole number of at least its {len(members)} members, not {size!r}.'
        raise ValidationError(error_msg)
    return _Count('hyperedge', _Count._get_members('hyperedge', members), size)


def move_links(source: object, to: object) -> dict[_Links, int]:
    """Return the change that moves every link of a node to another node.

    A jump of an interaction along pairs that adds the change and removes the source contracts the source into `to`,
    such as `{**move_links(j, i), node(j): -1}` with a `weight` of `edge(i, j)`, with `i` and `j` the nodes read with
    `at='i'` and `at='j'`, which merges a neighbour of every node into it, so `to` keeps the links of both. It models
    firms that merge and cities that fuse.

    Read more in the user guide, under Networks.

    Args:
        source:
            The node whose links move, read by path such as `s.get_value('nodes', at='j')`.

        to:
            The node that receives them, such as `s.get_value('nodes', at='i')`.

    Returns:
        change:
            The change a jump fires, to merge into its other changes.

    Raises:
        ValidationError:
            A node is not the namespace of a role.

    See Also:
        copy_links: Returns the change that copies every link of a node.
        node: Returns the count of a node.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import move_links
        >>> [links.kind for links in move_links(SimpleNamespace(), SimpleNamespace())]
        ['move']
    """
    first, second = _Count._get_members('move_links', (source, to))
    return {_Links('move', first, second): 1}


def copy_links(source: object, to: object, keep: object = 1.0, parent: object = 0.0) -> dict[_Links, int]:
    """Return the change that copies the links of a node to a new node.

    A jump that creates a member and adds the change duplicates a node, such as `copy_links(i, created, keep=0.6)` with
    the nodes read with `at='i'` and `at='created'`, the duplication of a gene whose copy keeps each interaction of the
    original with the probability 0.6. The new node starts with the values of the source.

    Read more in the user guide, under Networks.

    Args:
        source:
            The node whose links are copied, read by path such as `s.get_value('nodes', at='i')`.

        to:
            The new node, read with `at='created'`.

        keep:
            The probability that the copy keeps each link, between 0 and 1.

        parent:
            The probability that the copy joins the node it copies, between 0 and 1.

    Returns:
        change:
            The change a jump fires.

    Raises:
        ValidationError:
            A node is not the namespace of a role, or `keep` or `parent` lies outside `[0, 1]`.

    See Also:
        move_links: Returns the change that moves every link of a node.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import copy_links
        >>> [links.keep for links in copy_links(SimpleNamespace(), SimpleNamespace(), keep=0.6)]
        [0.6]
    """
    first, second = _Count._get_members('copy_links', (source, to))
    for name, value in (('keep', keep), ('parent', parent)):
        if not isinstance(value, int | float) or isinstance(value, bool) or not 0.0 <= value <= 1.0:
            error_msg = f'`{name}` of `copy_links` is a probability between 0 and 1, not {value!r}.'
            raise ValidationError(error_msg)
    return {_Links('copy', first, second, keep, parent): 1}


def paths(start: object, end: object) -> Expression:
    """Return the number of paths of length two between a node and a drawn end.

    A jump that adds an edge with the weight `paths(i, j)`, with `i` and `j` the nodes read with `at='i'` and `at='j'`,
    joins `i` to a neighbour of one of its neighbours, which closes a triangle, as friends of friends become friends.
    The weight may hold other factors of `j`, such as `paths(i, j) * j.degree`. A jump that creates a node and holds it
    beside a jump that joins the new node by degree adds further edges that close triangles with its first contacts, the
    growth of Holme and Kim.

    Read more in the user guide, under Networks.

    Args:
        start:
            The node the edge leaves, read with `at='i'` or `at='created'`.

        end:
            The drawn end, read with `at='j'`.

    Returns:
        weight:
            The number of paths of length two, a factor of the weight of a jump.

    Raises:
        ValidationError:
            A node is not the namespace of a role.

    See Also:
        edge: Returns the count of an edge.

    Examples:
        >>> from types import SimpleNamespace
        >>> from skcomplex.components.laws.utils import paths
        >>> paths(SimpleNamespace(), SimpleNamespace())
        paths__i_j
    """
    _Count._get_members('paths', (start, end))
    return PATHS
