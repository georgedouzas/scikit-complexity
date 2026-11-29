"""Define the types of experiments, the systems they run, rows, and outputs."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping

from ..engine.runtime import Trajectory
from ..systems import BaseSystem

type Row = dict[str, object]
type Bounds = Mapping[str, object]
type SystemSource = BaseSystem | Callable[..., BaseSystem]
type Output = str | Callable[[Trajectory], object]
