"""Define the base of the visuals, which draw one element in Rerun."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from typing import ClassVar, Self

import networkx as nx
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb

from ...base import BaseConfig
from ...components.spaces import BaseSpace, NetworkSpace
from ...errors import ValidationError
from .._enums import ComplexComponentKind
from ..problems import AgentSnapshotResult, BaseProblem, CompiledElement, Frame
from ..problems._base_problem import _CompiledAgents
from ..problems._layout import Layout

UPWARD = np.array([1.0, -1.0])
LAYOUT_SEED = 0
NODE_SPACING = 40.0
POINT_SHARE = 0.02
CROWD_SIZE = 10
CROWD_EXPONENT = 0.25
GRID_RADIUS = 0.4
PARTS = (ComplexComponentKind.REAL, ComplexComponentKind.IMAG)
SERIES_COLORS = (
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (170, 170, 170),
)
POINT_FLOOR = 0.25
COLOR_SCALE = np.array(
    [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
    dtype=float,
)
PALETTE = (
    np.stack(
        [
            np.interp(np.linspace(0.0, 1.0, 256), np.linspace(0.0, 1.0, len(COLOR_SCALE)), COLOR_SCALE[:, channel])
            for channel in range(3)
        ],
        axis=-1,
    )
    .round()
    .astype(np.uint8)
)
PHASE_SCALE = np.array(
    [[230, 90, 80], [225, 190, 70], [90, 190, 110], [70, 160, 210], [150, 100, 200], [230, 90, 80]],
    dtype=float,
)
PHASE_PALETTE = (
    np.stack(
        [
            np.interp(np.linspace(0.0, 1.0, 256), np.linspace(0.0, 1.0, len(PHASE_SCALE)), PHASE_SCALE[:, channel])
            for channel in range(3)
        ],
        axis=-1,
    )
    .round()
    .astype(np.uint8)
)


class BaseVisual(BaseConfig[BaseProblem, Frame]):
    """An abstract visual, which logs a component of a system to Rerun at every frame.

    A subclass draws the values of one element or group in the Rerun viewer, such as the prey of a predator and prey
    system in `ScalarsVisual(path='prey')`. `prepare(problem)` finds the element at `path` and sets the views that show
    it, and `apply(frame)` draws it at one frame. A subclass draws elements with `_log`, agents with `_log_agents`, and
    names its views with `_views`. A subclass lists the options that take numbers in `_numeric_options`, so that
    `RerunObserver` evaluates such an option given as an expression of parameters, such as `'R_0 / 2'`. A visual reads
    the parameters of the interactions that bind its element beside the values of the element, by their names, so the
    length `l` of a pendulum is drawn the same whether the element or the interaction that swings it holds it.
    `RerunObserver` builds one visual per element. Its subclasses draw the populations of an ecosystem, the spins of a
    magnet, and the traders of a market.

    Read more in the user guide, under Observe.

    Args:
        path:
            The entity path of the element or agent group to draw, which also names it in the problem.

        recording:
            The Rerun recording to log to, or `None` for the active recording of the thread.

    Attributes:
        element_:
            The compiled element or agents the visual logs.

        recording_:
            The Rerun recording the visual logs to, or `None` while no recording is active.

        space_:
            The space the agents of the problem live in, or `None`.

        layouts_:
            The positions of the nodes of every network drawn so far, by the id of its graph.

        value_names_:
            The dotted name of every value the visual reads, by its short name: the parameters of the interactions
            that bind the element, then the parameters and states of the element.

        views_:
            The Rerun views that show what the visual logs, each with an entity path of the element as origin.

    See Also:
        RerunObserver: Builds the visual of every element and logs the frames of a run.
        ScalarsVisual: Draws the values of an element as lines over time.

    Examples:
        >>> from skcomplex.core.engine.viz import ScalarsVisual
        >>> from skcomplex.systems.biology.ecology import LotkaVolterraSystem
        >>> problem = LotkaVolterraSystem().prepare().simulate(horizon=0).problem
        >>> visual = ScalarsVisual(path='prey').prepare(problem)
        >>> visual.element_.path, str(visual.views_[0].origin)
        ('prey', 'prey')
    """

    _numeric_options: ClassVar[tuple[str, ...]] = ()

    def __init__(self, *, path: str | None = None, recording: rr.RecordingStream | None = None) -> None:
        self.path = path
        self.recording = recording

    def _check_path(self) -> None:
        """Raise an error unless the path is a string.

        Raises:
            ValidationError:
                The path is not a string.
        """
        if not isinstance(self.path, str):
            error_msg = f'path = {self.path!r} must be the entity path of the element or agent group to draw.'
            raise ValidationError(error_msg)

    def _prepare(self, context: BaseProblem | None) -> None:
        """Find the element at the path, keep the recording and space, and set the views.

        It first raises an error unless the path is a string. The space kept is that of the agents.

        Args:
            context:
                The compiled problem.

        Raises:
            ValidationError:
                No problem is passed, or no element or agent group of the problem has the path of the visual.
        """
        self._check_path()
        if context is None:
            error_msg = 'A visual prepares on a compiled problem. Pass the problem to `prepare`.'
            raise ValidationError(error_msg)
        problem = context
        items: list[CompiledElement | _CompiledAgents] = [*problem.elements, *problem.agents]
        elements = {item.path: item for item in items}
        if self.path not in elements:
            error_msg = (
                f'No element or agent group of the problem has the path {self.path!r}. The paths are: '
                f'{", ".join(elements)}.'
            )
            raise ValidationError(error_msg)
        self.element_: CompiledElement | _CompiledAgents = elements[self.path]
        self.recording_ = self.recording if self.recording is not None else rr.get_data_recording()
        self.space_: BaseSpace | None = problem.agent_space
        self.layouts_: dict[int, dict[str, npt.NDArray[np.float64]]] = {}
        states = self.element_.states if isinstance(self.element_, CompiledElement) else {}
        self.value_names_: dict[str, str] = {**self._get_parameter_names(self.element_, problem), **states}
        self.views_ = self._get_views(self.element_, problem)

    def _apply(self, inputs: Frame | None) -> None:
        """Log the element at a frame.

        When the element is an agent group, it logs the agents of the frame.

        Args:
            inputs:
                The frame.

        Raises:
            ValidationError:
                No frame is passed, or no Rerun recording is active.
        """
        if inputs is None:
            error_msg = 'A visual runs on a frame. Pass the frame to `apply`.'
            raise ValidationError(error_msg)
        if self.recording_ is None:
            error_msg = 'No Rerun recording is active. Pass `recording` or start one with `rerun.init`.'
            raise ValidationError(error_msg)
        if isinstance(self.element_, _CompiledAgents):
            snapshot = inputs.agents.get(self.element_.path)
            if snapshot is not None:
                self._log_agents(self.recording_, self.element_.path, snapshot, self.space_, inputs)
            return
        self._log(self.recording_, self.element_, inputs)

    def prepare(self, problem: BaseProblem | None = None) -> Self:
        """Prepare the checked visual for the element at its path in a compiled problem.

        Args:
            problem:
                The compiled problem.

        Returns:
            self:
                The prepared visual, with its views `views_`.

        Raises:
            ValidationError:
                No element or agent group of the problem has the path of the visual.
        """
        return super().prepare(problem)

    def apply(self, frame: Frame | None = None, final: bool = False) -> Self:
        """Log the element or the agents of the visual at a frame.

        Args:
            frame:
                The frame.

            final:
                Whether this is the last call of the run.

        Returns:
            self:
                The visual.
        """
        super().apply(frame, final)
        return self

    def _get_views(
        self,
        element: CompiledElement | _CompiledAgents,
        problem: BaseProblem,
    ) -> list[rrb.View]:
        """Return the Rerun views that show what the visual logs for an element.

        By default there are none.
        """
        return []

    def _log(self, recording: rr.RecordingStream, element: CompiledElement, frame: Frame) -> None:
        """Log the state of a compiled element at one frame.

        A subclass that logs elements implements it.
        """
        raise NotImplementedError

    def _log_agents(
        self,
        recording: rr.RecordingStream,
        path: str,
        snapshot: AgentSnapshotResult,
        space: BaseSpace | None,
        frame: Frame,
    ) -> None:
        """Log the agents of a group at one frame.

        The frame gives the parameters at that frame. By default, log nothing.
        """

    @staticmethod
    def _get_parameter_names(element: CompiledElement | _CompiledAgents, problem: BaseProblem) -> dict[str, str]:
        """Return the dotted names of the parameters a visual of an element reads.

        They are the parameters of the interactions whose roles bind the element, then the parameters of the element,
        which hide a parameter of an interaction of the same name. A name that two interactions give to different
        parameters is left out, since it names neither.

        Args:
            element:
                The compiled element or agents.

            problem:
                The compiled problem.

        Returns:
            names:
                The dotted names, such as `{'l': 'swing.l'}`, by short name.
        """
        found: dict[str, set[str]] = {}
        for interaction in problem.interactions:
            bound = [
                path for value in interaction.roles.values() for path in ([value] if isinstance(value, str) else value)
            ]
            if element.path not in bound:
                continue
            prefix = f'{interaction.path}.'
            for name in problem.parameters.names:
                if name.startswith(prefix):
                    found.setdefault(name.removeprefix(prefix), set()).add(name)
        shared = {short: next(iter(names)) for short, names in found.items() if len(names) == 1}
        return {**shared, **element.parameters}

    def _get_colors(
        self,
        values: npt.NDArray[np.float64],
        low: float | None,
        high: float | None,
    ) -> npt.NDArray[np.uint8]:
        """Return the colors of values over the given range.

        A missing end of the range is the extreme of the values.
        """
        low = float(values.min()) if low is None else float(low)
        high = float(values.max()) if high is None else float(high)
        return self._get_palette_colors(values, low, high)

    def _get_layout(self, space: NetworkSpace) -> dict[str, npt.NDArray[np.float64]]:
        """Return the positions of the nodes of a network, computed once per network."""
        if id(space.graph) not in self.layouts_:
            self.layouts_[id(space.graph)] = self._get_network_layout(space.graph)
        return self.layouts_[id(space.graph)]

    @staticmethod
    def _get_phase_colors(phases: npt.NDArray[np.float64]) -> npt.NDArray[np.uint8]:
        """Return the colors of phases in `(-pi, pi]` from a cyclic palette.

        `-pi` and `pi` thus share one color.
        """
        levels = np.mod(phases + np.pi, 2 * np.pi) * (255.0 / (2 * np.pi))
        return PHASE_PALETTE[np.clip(levels, 0.0, 255.0).astype(np.uint8)]

    @staticmethod
    def _get_widened(span: tuple[float, float] | None, values: npt.NDArray[np.float64]) -> tuple[float, float]:
        """Return a color range widened to cover values.

        Without a range yet, it starts from their extremes.
        """
        low, high = float(np.min(values)), float(np.max(values))
        return (low, high) if span is None else (min(span[0], low), max(span[1], high))

    @staticmethod
    def _get_colors_of(values: npt.NDArray[np.float64], low: float, high: float) -> npt.NDArray[np.uint8]:
        """Return one color per value on a scale from blue at `low` to yellow at `high`.

        The colors are bright enough to see on black.

        Args:
            values:
                The values.

            low:
                The value of the darkest color.

            high:
                The value of the brightest color.

        Returns:
            colors:
                One RGB color per value.
        """
        fractions = np.clip((values - low) / (high - low), 0.0, 1.0) if high > low else np.zeros_like(values)
        fractions = POINT_FLOOR + (1.0 - POINT_FLOOR) * fractions
        anchors = np.linspace(0.0, 1.0, len(COLOR_SCALE))
        channels = [np.interp(fractions, anchors, COLOR_SCALE[:, channel]) for channel in range(3)]
        return np.stack(channels, axis=-1).round().astype(np.uint8)

    @staticmethod
    def _get_palette_colors(values: npt.NDArray[np.float64], low: float, high: float) -> npt.NDArray[np.uint8]:
        """Return the colors of an array of values from a palette of 256 levels.

        It is fast enough for large images.

        Args:
            values:
                The values.

            low:
                The value of the darkest color.

            high:
                The value of the brightest color.

        Returns:
            colors:
                One RGB color per value, the darkest one for every value when the range is empty.
        """
        if high <= low:
            return np.broadcast_to(PALETTE[0], (*values.shape, 3))
        levels = np.clip((values - low) * (255.0 / (high - low)), 0.0, 255.0).astype(np.uint8)
        return PALETTE[levels]

    @staticmethod
    def _get_network_layout(graph: nx.Graph) -> dict[str, npt.NDArray[np.float64]]:
        """Return fixed positions of the nodes of a network.

        Neighbours lie about a spacing apart. The positions are the `pos` attributes of the nodes when every node has
        one, and a seeded spring layout otherwise.
        """
        scale = NODE_SPACING * float(np.sqrt(max(graph.number_of_nodes(), 1))) / 2
        given = nx.get_node_attributes(graph, 'pos')
        if given and len(given) == graph.number_of_nodes():
            layout = nx.rescale_layout_dict(
                {node: np.asarray(position, dtype=float) for node, position in given.items()},
            )
        else:
            layout = nx.spring_layout(graph, seed=LAYOUT_SEED)
        return {str(node): np.asarray(position, dtype=float) * scale for node, position in layout.items()}

    @staticmethod
    def _get_radius_of(extent: float, count: int) -> float:
        """Return a point radius that is a share of the extent of a view.

        It is smaller for crowds so they do not overlap.
        """
        return POINT_SHARE * (extent if extent > 0 else 1.0) / max(count / CROWD_SIZE, 1.0) ** CROWD_EXPONENT

    @staticmethod
    def _get_state_path(path: str, state: str) -> str:
        """Return the entity path of a state, naming a derivative with primes.

        The derivative `x_d1` of `node_0` is logged under the escaped form of `node_0/x'`, as Rerun writes a prime in an
        entity path.
        """
        return f'{path}/{rr.escape_entity_path_part(Layout.get_display_name(state))}'

    @staticmethod
    def _log_scalars(recording: rr.RecordingStream, path: str, value: object) -> None:
        """Log the components of a value as scalar series.

        The real and imaginary parts of a complex value are logged apart.

        Args:
            recording:
                The Rerun recording.

            path:
                The entity path of the series.

            value:
                A number or an array of numbers, real or complex.
        """
        values = np.ravel(np.asarray(value))
        if not np.iscomplexobj(values):
            recording.log(path, rr.Scalars(values))
            return
        for part, components in zip(PARTS, (values.real, values.imag), strict=True):
            recording.log(f'{path}/{part}', rr.Scalars(components))
