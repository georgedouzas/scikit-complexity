"""Define the types of experiments: systems, rows, scorers, metrics, and data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from typing import Protocol

import numpy as np
import numpy.typing as npt

from ..engine.runtime import TrajectoryResult
from ..engine.runtime import types as runtime_types
from ..systems import BaseSystem
from ..types import Array

__all__: list[str] = [
    'Data',
    'Row',
]

type Row = dict[str, object]
type Bounds = Mapping[str, object]
type SystemSource = BaseSystem | Callable[..., BaseSystem]
type Scorer = str | Callable[[TrajectoryResult], object]
type Scoring = Mapping[str, Scorer]
type Metric = Callable[[Array, Array], float]
type Data = runtime_types.Data


class ReservoirNodeProtocol(Protocol):
    """A protocol of a node of ReservoirPy, as the reservoir of `identify` reads it.

    It names what `identify(method='reservoir')` uses of a node of ReservoirPy, a reservoir or a ridge readout, which
    is imported on first use: its state, its weights, and the methods that initialize, run, step, and fit it, such as
    the fitted readout that turns the features of a sine wave into its next change. It types the nodes of a reservoir
    model of a chaotic flow, a power demand, or a speech signal.

    Read more in the user guide, under Analyse.

    See Also:
        identify: Fits the nodes this protocol describes.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.experiments import identify
        >>> times = np.arange(400.0)
        >>> identify({'x': (times, np.sin(0.1 * times))}, method='reservoir')['readout'].initialized
        True
    """

    initialized: bool
    state: dict[str, Array]
    Wout: Array
    bias: Array
    _monomial_idx: npt.NDArray[np.int_]

    def initialize(self, x: Array) -> None:
        """Initialize the node for inputs of the shape of an example."""

    def run(self, x: Array) -> npt.ArrayLike:
        """Return the outputs of the node driven by a series of inputs."""

    def step(self, x: Array) -> npt.ArrayLike:
        """Return the output of the node after one input."""

    def fit(self, x: Array, y: Array) -> object:
        """Fit the node to inputs and targets."""
