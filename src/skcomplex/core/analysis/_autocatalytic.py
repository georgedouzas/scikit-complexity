"""Find autocatalytic sets."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.problems import NetworkSnapshotResult
from ..engine.runtime import TrajectoryResult
from ..errors import AnalysisError
from ..types import Array, Indices
from ._base import _validate_source
from .types import DataSource


@dataclass(frozen=True)
class AutocatalyticSetsResult:
    """A result of `autocatalytic_sets`, the largest such set at every frame.

    It holds, for every frame, the reactions of the largest set that makes its own helpers from the food, the products
    of those reactions, their number and share, and whether such a set exists. It reports the self-making chemistry of
    the origin of life and the goods of an economy that are made from each other.

    Read more in the user guide, under Analyse.

    Args:
        snapshots:
            The network snapshot of every analysed frame.

        reactions:
            The rows, in the hyperedges of the snapshot, of the reactions of the largest RAF of every frame.

        products:
            The node rows that the reactions of the largest RAF of every frame produce.

        sizes:
            The number of reactions of the largest RAF of every frame.

        fractions:
            The share of the reactions of every frame that the largest RAF holds, 0 for a frame without reactions.

        exists:
            Whether every frame holds a RAF.

    See Also:
        autocatalytic_sets: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import AutocatalyticSetsResult
        >>> AutocatalyticSetsResult((), (), (), [], [], [False]).exists
        [False]
    """

    snapshots: list[NetworkSnapshotResult]
    reactions: list[Indices]
    products: list[Indices]
    sizes: npt.NDArray[np.int_]
    fractions: Array
    exists: npt.NDArray[np.bool_]


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('network')))
def autocatalytic_sets(
    source: DataSource,
    *,
    food: Sequence[int] | None = None,
    frames: Sequence[int] | None = None,
) -> AutocatalyticSetsResult:
    """Return the largest set of reactions that catalyse each other, at every frame.

    The network is a snapshot whose hyperedges are reactions, each making its last member from the others, and whose
    edges are catalysis, an edge from `c` to `p` making `c` a helper of every reaction that makes `p`. A set of
    reactions is autocatalytic when every reaction has a helper made by the set or found in the food, and every reactant
    can be made from the food by the set. The algorithm of Hordijk and Steel (2004) drops the reactions that fail, again
    and again, and returns what is left, an empty set when there is none. It finds sets of molecules that make
    themselves at the origin of life and goods that are made from each other in the economies of Hordijk and Kauffman
    (2022).

    Read more in the user guide, under Analyse.

    Args:
        source:
            The network snapshot, or the trajectory of a network whose hyperedges change.

        food:
            The node rows of the food set, or `None` for the nodes present that no reaction produces.

        frames:
            The frames of a trajectory to analyse, or `None` for every frame.

    Returns:
        result:
            The snapshots, and the reactions, products, size, and share of the largest RAF of every frame.

    Raises:
        AnalysisError:
            The source is neither a network snapshot nor a trajectory of a network whose hyperedges change.

    See Also:
        loops: Finds the feedback loops of a network.
        elementary_modes: Finds the pathways of a metabolism.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import autocatalytic_sets
        >>> from skcomplex.core.engine.problems import NetworkSnapshotResult
        >>> edges, reactions = np.array([[3, 4, 0], [2, 3, 4]]), np.array([[0, 1, 2], [2, 0, 3], [3, 1, 4]])
        >>> autocatalytic_sets(NetworkSnapshotResult(np.arange(5), *edges, np.arange(3), reactions)).reactions[0]
        array([0, 1, 2])
    """
    _validate_source(autocatalytic_sets, source)
    if isinstance(source, NetworkSnapshotResult):
        snapshots = [source]
    elif isinstance(source, TrajectoryResult):
        chosen = range(len(source.times)) if frames is None else frames
        snapshots = [source.get_network(int(frame)) for frame in chosen]
    else:
        error_msg = f'Autocatalytic sets are read from a network snapshot or a trajectory, not {type(source).__name__}.'
        raise AnalysisError(error_msg)
    if any(snapshot.hyperedges is None for snapshot in snapshots):
        error_msg = (
            'Autocatalytic sets read the reactions as hyperedges that change. Give the network a variable group on '
            'its hyperedges.'
        )
        raise AnalysisError(error_msg)
    found = [_largest_raf(snapshot, food) for snapshot in snapshots]
    reactions = [rows for rows, _ in found]
    sizes = np.asarray([rows.size for rows in reactions], dtype=int)
    totals = np.asarray([len(_reactions_of(snapshot)) for snapshot in snapshots])
    fractions = np.divide(sizes, totals, out=np.zeros(len(totals)), where=totals > 0)
    return AutocatalyticSetsResult(
        snapshots,
        reactions,
        [products for _, products in found],
        sizes,
        fractions,
        sizes > 0,
    )


def _largest_raf(snapshot: NetworkSnapshotResult, food: Sequence[int] | None) -> tuple[Indices, Indices]:
    """Return the reactions of the largest RAF of a snapshot and the nodes they make.

    Args:
        snapshot:
            The network snapshot, with the reactions as hyperedges.

        food:
            The node rows of the food set, or `None` for the nodes present that no reaction produces.

    Returns:
        reactions:
            The rows of the reactions of the largest RAF, in increasing order.

        products:
            The node rows the reactions produce, in the order of the reactions.
    """
    hyperedges = _reactions_of(snapshot)
    reactants = [[int(node) for node in row[row >= 0][:-1]] for row in hyperedges]
    products = [int(row[row >= 0][-1]) for row in hyperedges]
    catalysts: dict[int, set[int]] = {}
    for source, target in zip(snapshot.sources.tolist(), snapshot.targets.tolist(), strict=True):
        catalysts.setdefault(target, set()).add(source)
    fed = _food(snapshot, products, food)
    kept = list(range(len(products)))
    while True:
        closure = _closure(fed, [(reactants[index], products[index]) for index in kept])
        left = [
            index
            for index in kept
            if set(reactants[index]) <= closure and catalysts.get(products[index], set()) & closure
        ]
        if len(left) == len(kept):
            break
        kept = left
    chosen = np.asarray(kept, dtype=np.intp)
    return chosen, np.asarray([products[index] for index in kept], dtype=np.intp)


def _reactions_of(snapshot: NetworkSnapshotResult) -> Indices:
    """Return the hyperedges of a snapshot, one row of member nodes per reaction.

    The rows are padded with -1.
    """
    return np.zeros((0, 2), dtype=np.intp) if snapshot.hyperedges is None else snapshot.hyperedges


def _food(snapshot: NetworkSnapshotResult, products: list[int], food: Sequence[int] | None) -> set[int]:
    """Return the food set.

    It is the given node rows, or the nodes present that no reaction produces.
    """
    if food is not None:
        return {int(node) for node in food}
    return set(snapshot.nodes.tolist()) - set(products)


def _closure(food: set[int], reactions: list[tuple[list[int], int]]) -> set[int]:
    """Return the nodes reachable from the food set by reactions.

    A reaction counts when its reactants are all reachable.

    Args:
        food:
            The food set.

        reactions:
            The reactants and the product of every reaction.

    Returns:
        closure:
            The food set and every product reachable from it.
    """
    closure = set(food)
    changed = True
    while changed:
        changed = False
        for reactants, product in reactions:
            if product not in closure and all(node in closure for node in reactants):
                closure.add(product)
                changed = True
    return closure
