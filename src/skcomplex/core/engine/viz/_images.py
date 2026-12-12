"""Draw the states of a lattice group as images."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb

from ...components.spaces import PhaseSpace
from ...errors import ValidationError
from .._enums import ComplexComponentKind
from ..problems import BaseProblem, CompiledElement, Frame
from ..problems._base_problem import _CompiledAgents
from ._base import BaseVisual

MIN_HISTORY = 64
MAX_HISTORY = 256
IMAGE_RANK = 2
SPACE_TIME = 'space_time'


class ImageVisual(BaseVisual):
    """A visual that draws every value of a group on a grid as a coloured image.

    It draws one pixel per site, with colours from `low` to `high`, such as `ImageVisual(low=0, high=1)` for a value
    between 0 and 1. A row of sites also builds an image with one row per frame, the oldest at the top, so the change
    over time reads from top to bottom. On a phase space it can show one plane through `slices` and the averages over
    the extra axes through `moments`. A row of sites whose state holds a vector of components at every site, such as the
    coefficients of a power series, draws one image of the sites by the components. It shows the patterns of a chemical
    reaction, the spins of a magnet, and the heat spreading along a rod.

    Read more in the user guide, under Observe.

    Args:
        states:
            The states to log, or `None` for every state.

        low:
            The value of the darkest color, or `None` for the smallest value of every frame.

        high:
            The value of the brightest color, or `None` for the largest value of every frame.

        history:
            The largest number of rows of the space-time image of a one-dimensional lattice, 0 for no space-time
            image, or `None` for as many rows as the lattice has sites, between 64 and 256.

        slices:
            The index that every axis but two is fixed at, by the name of a class axis or the index of an axis, or
            `None` to log the whole state.

        moments:
            The orders of the moments over the class axes of a phase space to log, or `None` for none.

        path:
            The entity path of the element or agent group to draw, which also names it in the problem.

        recording:
            The Rerun recording to log to, or `None` for the active recording of the thread.

    Attributes:
        rows_:
            The recent rows of the space-time image of every state, by entity path.

    Raises:
        ValidationError:
            `slices` or `moments` are given for a group that is not on a phase space, or `slices` does not leave two
            axes.

    See Also:
        SiteVisual: Draws values on the sites of a triangular grid or a network.
        MeshVisual: Draws values on the triangles of a mesh.

    Examples:
        >>> from skcomplex.core.engine.viz import ImageVisual
        >>> ImageVisual(low=0, high=1)
        ImageVisual(high=1, low=0)
    """

    _numeric_options = ('low', 'high', 'history', 'moments')

    def __init__(
        self,
        states: Sequence[str] | None = None,
        low: float | None = None,
        high: float | None = None,
        history: int | None = None,
        *,
        slices: Mapping[str | int, int] | None = None,
        moments: Sequence[int] | None = None,
        path: str | None = None,
        recording: rr.RecordingStream | None = None,
    ) -> None:
        self.states = states
        self.low = low
        self.high = high
        self.history = history
        self.slices = slices
        self.moments = moments
        self.path = path
        self.recording = recording

    def _prepare(self, context: BaseProblem | None) -> None:
        """Keep the element, forget the rows of earlier runs, and set the views."""
        self.rows_: dict[str, deque[npt.NDArray[np.float64]]] = {}
        self.plane_: dict[str | int, int] = {}
        super()._prepare(context)

    def _get_phase_space_of(self, element: CompiledElement) -> PhaseSpace:
        """Return the phase space of a group.

        It raises an error for a group on another space.
        """
        space = element.element.space
        if not isinstance(space, PhaseSpace):
            error_msg = f'ImageVisual logs slices and moments of a phase space, but {element.path} lives on {space!r}.'
            raise ValidationError(error_msg)
        return space

    def _get_plane_of(self, space: PhaseSpace) -> dict[str | int, int]:
        """Return the fixed index of every axis of a plane through a phase space.

        They are given by the index of the axis.
        """
        plane = {
            space.class_axes_[axis] if isinstance(axis, str) and axis in space.class_axes_ else axis: index
            for axis, index in (self.slices or {}).items()
        }
        if len(plane) != space.n_dim_ - IMAGE_RANK or not all(isinstance(axis, int) for axis in plane):
            error_msg = (
                f'ImageVisual fixes the axes {list(plane)} of a phase space of {space.n_dim_} axes. Fix every axis but '
                'two, each by the name of a class axis or the index of an axis.'
            )
            raise ValidationError(error_msg)
        return plane

    def _get_sliced(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the plane of the values of a state, or the whole state without slices."""
        index: list[int | slice] = [slice(None)] * values.ndim
        for axis, position in self.plane_.items():
            index[int(axis)] = position
        return values[tuple(index)]

    def _get_moment_of(self, values: npt.NDArray[np.float64], space: PhaseSpace, order: int) -> npt.NDArray[np.float64]:
        """Return a moment of the values of a state over the class axes of a phase space.

        The moment is a field over position.
        """
        axes = tuple(space.class_axes_.values())
        grids = np.meshgrid(*space.coordinates_.values(), indexing='ij')
        weights = sum(grid**2 for grid in grids) ** (order / 2) * np.prod([space.spacings_[axis] for axis in axes])
        return np.tensordot(values, weights, axes=(axes, tuple(range(len(axes)))))

    def _log_moments(
        self,
        recording: rr.RecordingStream,
        element: CompiledElement,
        path: str,
        values: npt.NDArray[np.float64],
    ) -> None:
        """Log the moments of a state over the class axes.

        They are logged as a bar series or an image over position.
        """
        space = self._get_phase_space_of(element)
        for order in self.moments or ():
            moment = self._get_moment_of(values, space, order)
            if moment.ndim == 1:
                recording.log(f'{path}/moment_{order}', rr.BarChart(moment))
            else:
                self._log_image(recording, f'{path}/moment_{order}', moment, cyclic=False)

    def _get_history_of(self, sites: int) -> int:
        """Return the number of rows of the space-time image of a one-dimensional lattice.

        It depends on the number of sites.
        """
        if self.history is not None:
            return self.history
        return int(np.clip(sites, MIN_HISTORY, MAX_HISTORY))

    def _get_range(self, values: npt.NDArray[np.float64]) -> tuple[float, float]:
        """Return the values of the two ends of the color scale.

        They are the given ones or the extremes of the values.
        """
        low = float(values.min()) if self.low is None else float(self.low)
        high = float(values.max()) if self.high is None else float(self.high)
        return low, high

    def _log_space_time(self, recording: rr.RecordingStream, path: str, values: npt.NDArray[np.float64]) -> None:
        """Log the recent rows of a one-dimensional lattice as a space-time image.

        The image is a depth image with a color map.
        """
        rows = self._get_history_of(len(values))
        if not rows:
            return
        history = self.rows_.setdefault(path, deque(maxlen=rows))
        history.append(values)
        image = np.stack(history)
        depth = rr.DepthImage(
            self._get_levels_of(image, *self._get_range(image)),
            colormap='viridis',
            depth_range=(0.0, 255.0),
        )
        recording.log(path, depth)

    def _log_image(
        self,
        recording: rr.RecordingStream,
        path: str,
        values: npt.NDArray[np.float64],
        *,
        cyclic: bool,
    ) -> None:
        """Log lattice values as an image, or as a tensor in 3D and more.

        The image is colored by value or by a cyclic palette.
        """
        if values.ndim > IMAGE_RANK:
            recording.log(path, rr.Tensor(values))
            return
        values = np.atleast_2d(values)
        colors = (
            BaseVisual._get_phase_colors(values)
            if cyclic
            else BaseVisual._get_palette_colors(values, *self._get_range(values))
        )
        height, width = values.shape
        recording.log(
            path,
            rr.Image(bytes=colors.tobytes(), width=width, height=height, color_model='RGB', datatype='U8'),
        )

    def _log(self, recording: rr.RecordingStream, element: CompiledElement, frame: Frame) -> None:
        """Log every chosen state of a lattice group under `<path>/<state>`.

        In one dimension it also logs a space-time image. A complex state logs its modulus under
        `<path>/<state>/modulus`, colored over the range, and its phase under `<path>/<state>/phase`, colored by a
        cyclic palette over `(-pi, pi]`. An angle state is colored by the same cyclic palette. Its space-time image
        shows the modulus.

        Args:
            recording:
                The Rerun recording.

            element:
                The compiled element, with its path and the dotted names of its variables.

            frame:
                The frame.
        """
        for state, name in element.states.items():
            if not self._is_drawn(frame.problem, state, name):
                continue
            values = np.asarray(frame.get_lattice(name))
            path = BaseVisual._get_state_path(element.path, state)
            if frame.problem.states.get_entry(name).member_shape:
                self._log_image(recording, path, np.asarray(values, dtype=float).T, cyclic=False)
                continue
            if self.moments:
                self._log_moments(recording, element, path, np.asarray(values, dtype=float))
            if self.plane_:
                values = self._get_sliced(np.asarray(values, dtype=float))
            magnitudes = np.abs(values) if np.iscomplexobj(values) else np.asarray(values, dtype=float)
            if magnitudes.ndim == 1:
                self._log_space_time(
                    recording,
                    BaseVisual._get_state_path(f'{element.path}/{SPACE_TIME}', state),
                    magnitudes,
                )
            if not np.iscomplexobj(values):
                cyclic = frame.problem.states.get_entry(name).period is not None
                self._log_image(recording, path, magnitudes, cyclic=cyclic)
                continue
            self._log_image(recording, f'{path}/{ComplexComponentKind.MODULUS}', magnitudes, cyclic=False)
            self._log_image(
                recording,
                f'{path}/{ComplexComponentKind.PHASE}',
                np.angle(np.asarray(values, dtype=complex)),
                cyclic=True,
            )

    def _get_views(
        self,
        element: CompiledElement | _CompiledAgents,
        problem: BaseProblem,
    ) -> list[rrb.View]:
        """Return one 2D spatial view per chosen state.

        A lattice of three or more dimensions gets a tensor view. A one-dimensional lattice gets the 2D spatial views of
        its space-time images first, named `<state> history`.

        Args:
            element:
                The compiled lattice group, with its path and the dotted names of its states.

            problem:
                The compiled problem, with the lattice shape of every state.

        Returns:
            views:
                One view per chosen state with `<path>/<state>` as origin, two for a complex state with its modulus
                and phase as origins, after one view per state with `<path>/space_time/<state>` as origin in one
                dimension.

        Examples:
            >>> from skcomplex.core.engine.viz import ImageVisual
            >>> from skcomplex.systems.chemistry.pattern_formation import GrayScottSystem
            >>> problem = GrayScottSystem(shape=(16, 16)).prepare().simulate(horizon=0).problem
            >>> views = ImageVisual(path=problem.elements[0].path).prepare(problem).views_
            >>> [str(view.origin) for view in views]
            ['cells/u', 'cells/v']
            >>> from skcomplex.systems.computer_science.automata import ElementaryAutomatonSystem
            >>> problem = ElementaryAutomatonSystem().prepare().simulate(horizon=0).problem
            >>> views = ImageVisual(path=problem.elements[0].path).prepare(problem).views_
            >>> [str(view.origin) for view in views]
            ['cells/space_time/alive', 'cells/alive']
        """
        if not isinstance(element, CompiledElement):
            return []
        if self.slices is not None:
            self.plane_ = self._get_plane_of(self._get_phase_space_of(element))
        histories: list[rrb.View] = []
        views: list[rrb.View] = []
        for state, name in element.states.items():
            if not self._is_drawn(problem, state, name):
                continue
            if problem.states.get_entry(name).member_shape:
                views.append(rrb.Spatial2DView(origin=BaseVisual._get_state_path(element.path, state), name=state))
                continue
            path, shape = (
                BaseVisual._get_state_path(element.path, state),
                problem.get_lattice_shape(name) or (),
            )
            if len(shape) == 1 and self._get_history_of(shape[0]):
                histories.append(
                    rrb.Spatial2DView(
                        origin=BaseVisual._get_state_path(f'{element.path}/{SPACE_TIME}', state),
                        name=f'{state} history',
                    ),
                )
            kind = rrb.TensorView if len(shape) - len(self.plane_) > IMAGE_RANK else rrb.Spatial2DView
            views += self._get_moment_views(element, path)
            if problem.states.get_entry(name).is_complex:
                views += [
                    kind(origin=f'{path}/{part}', name=f'{state} {part}')
                    for part in (ComplexComponentKind.MODULUS, ComplexComponentKind.PHASE)
                ]
            else:
                views.append(kind(origin=path, name=state))
        return [*histories, *views]

    def _is_drawn(self, problem: BaseProblem, state: str, name: str) -> bool:
        """Check whether a state of the group is drawn.

        A chosen state with one value per site is drawn, and so is a vector state of a row of sites, as an image of the
        sites by the components.

        Args:
            problem:
                The compiled problem, with the lattice shape of every state.

            state:
                The name of the state in the group.

            name:
                The dotted name of the state.

        Returns:
            drawn:
                Whether the state is drawn.
        """
        if self.states is not None and state not in self.states:
            return False
        member_shape = problem.states.get_entry(name).member_shape
        return not member_shape or (len(member_shape) == 1 and len(problem.get_lattice_shape(name) or ()) == 1)

    def _get_moment_views(self, element: CompiledElement, path: str) -> list[rrb.View]:
        """Return the view of every logged moment.

        It is a bar chart over one position axis and else a 2D spatial view.
        """
        if not self.moments:
            return []
        rank = len(self._get_phase_space_of(element).position_axes_)
        kind = rrb.BarChartView if rank == 1 else rrb.Spatial2DView
        return [kind(origin=f'{path}/moment_{order}', name=f'moment {order}') for order in self.moments]

    @staticmethod
    def _get_levels_of(values: npt.NDArray[np.float64], low: float, high: float) -> npt.NDArray[np.uint8]:
        """Return the values as levels from 1 to 255 of a color map.

        The level 0 is left for no data.
        """
        if high <= low:
            return np.ones(values.shape, dtype=np.uint8)
        return (1 + np.clip((values - low) * (254.0 / (high - low)), 0.0, 254.0)).astype(np.uint8)
