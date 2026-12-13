"""Define the types that only the analyses read."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping

import networkx as nx
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from ..engine.problems import NetworkSnapshotResult
from ..engine.runtime import TrajectoryResult
from ..systems import BaseSystem
from ..types import AnyArray, Array

__all__: list[str] = [
    'DataSource',
    'Partition',
    'Point',
]

type Point = Mapping[str, Expression | float]
type Partition = npt.ArrayLike | Callable[[AnyArray], npt.ArrayLike]
type DataSource = TrajectoryResult | BaseSystem | nx.Graph | NetworkSnapshotResult | npt.ArrayLike
type TangentFunction = Callable[[float, Array, Array, Array], Array]
