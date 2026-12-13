"""Draw the words and patches of rewriting systems as Rerun archetypes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb

from ....core.engine.problems import BaseProblem, CompiledElement, Frame
from ....core.engine.viz import BaseVisual
from ._base_structure import BaseStructure
from ._patch_structure import PatchStructure
from ._word_structure import WordStructure

MARGIN = 0.03
SPACE_DIMENSION = 3
RESOLUTION = 512
FILL = np.array([94, 201, 98], dtype=np.uint8)
BACKGROUND = np.array([20, 20, 30], dtype=np.uint8)


class GeometryVisual(BaseVisual):
    """A visual that logs the structure of a rewritten element at every frame.

    The frame of the drawing is fixed across generations. Word segments, segment tiles, and polygon outlines are one
    batch of line strips, colored by branch depth or by prototile. A filled patch is an image of its raster instead. The
    counts of symbols or prototiles are logged as series under `<path>/counts/<state>`.

    Unlike `PointsVisual`, which draws members at their positions, it draws a structure that grows outside the state
    vector. Choose it when an element is a word or a patch.

    It appears in many fields. It draws the plants of botany, the fractal curves and tilings of mathematics, and the
    sequences of symbolic dynamics.

    Args:
        filled:
            Whether to draw polygons as a filled image, or `None` to follow the patch.

        resolution:
            The side in pixels of the image of a filled patch.

        path:
            The entity path of the element or agent group to draw, which also names it in the problem.

        recording:
            The Rerun recording to log to, or `None` for the active recording of the thread.

    Examples:
        >>> from skcomplex.systems.general.rewriting import GeometryVisual
        >>> GeometryVisual(filled=True)
        GeometryVisual(filled=True)
    """

    _numeric_options = ('resolution',)

    def __init__(
        self,
        filled: bool | None = None,
        resolution: int = RESOLUTION,
        *,
        path: str | None = None,
        recording: rr.RecordingStream | None = None,
    ) -> None:
        self.filled = filled
        self.resolution = resolution
        self.path = path
        self.recording = recording

    def _is_filled(self, element: CompiledElement) -> bool:
        """Check whether an element is drawn as a filled image."""
        return bool(getattr(element.element, 'filled', False) if self.filled is None else self.filled)

    def _log(self, recording: rr.RecordingStream, element: CompiledElement, frame: Frame) -> None:
        """Log the structure of the element at one frame and its counts.

        Args:
            recording:
                The Rerun recording.

            element:
                The compiled element, with its path and the dotted names of its counts.

            frame:
                The frame.
        """
        for state, name in element.states.items():
            self._log_scalars(recording, f'{element.path}/counts/{state}', frame.get_value(name))
        structure = frame.structures.get(element.path)
        if not isinstance(structure, BaseStructure):
            return
        if isinstance(structure, PatchStructure) and self._is_filled(element):
            grid = structure.get_raster(self.resolution, self._get_bounds_of(element))
            pixels = np.where(grid[..., None], FILL, BACKGROUND).astype(np.uint8)
            recording.log(element.path, rr.Image(pixels))
            return
        strips, values = self._strips(structure)
        colors = self._get_colors_of(values, 0.0, max(float(values.max(initial=0.0)), 1.0))
        dimension = strips[0].shape[1] if strips else 2
        archetype = rr.LineStrips3D if dimension == SPACE_DIMENSION else rr.LineStrips2D
        recording.log(element.path, archetype(strips, colors=colors))

    def _get_views(
        self,
        element: object,
        problem: BaseProblem,
    ) -> list[rrb.View]:
        """Return the view of the geometry and a time series view of the counts.

        The view of the geometry has the bounds of the element. A word without a geometry, which declares no `angle`,
        draws nothing, so it has only the time series view.

        Args:
            element:
                The compiled element, with its path, or a group of agents, which has no geometry.

            problem:
                The compiled problem the element belongs to.

        Returns:
            views:
                A 3D view for a word geometry in three dimensions, or a 2D view
                otherwise, followed by the time series view, the time series view alone for a word without a geometry,
                or none for a group of agents.

        Examples:
            >>> from skcomplex.core.systems import System
            >>> from skcomplex.systems.general.rewriting import (
            ...     GeometryVisual, ProductionLaw, RewritingInteraction, WordElement
            ... )
            >>> koch = WordElement('koch', axiom='F', angle=60.0, contraction=1 / 3)
            >>> bend = RewritingInteraction('bend', target='koch', laws=[ProductionLaw('F', 'F+F--F+F')])
            >>> problem = System(elements=[koch], interactions=[bend]).prepare().simulate(horizon=0).problem
            >>> views = GeometryVisual(path=problem.elements[0].path).prepare(problem).views_
            >>> [type(view).__name__ for view in views]
            ['Spatial2DView', 'TimeSeriesView']
        """
        del problem
        if not isinstance(element, CompiledElement):
            return []
        path = element.path
        series = rrb.TimeSeriesView(origin=f'{path}/counts', name=f'{path} counts')
        component = element.element
        if hasattr(component, 'axiom') and component.angle is None:
            return [series]
        if getattr(component, 'angle', None) is not None and getattr(component, 'dimension', None) == SPACE_DIMENSION:
            return [rrb.Spatial3DView(origin=path, name=path), series]
        bounds = self._get_bounds_of(element)
        if bounds is None or self._is_filled(element):
            return [rrb.Spatial2DView(origin=path, name=path), series]
        xmin, ymin, xmax, ymax = bounds
        visual_bounds = rrb.VisualBounds2D(x_range=[xmin, xmax], y_range=[-ymax, -ymin])
        return [rrb.Spatial2DView(origin=path, name=path, visual_bounds=visual_bounds), series]

    @staticmethod
    def _get_bounds_of(element: CompiledElement) -> tuple[float, float, float, float] | None:
        """Return the box an element's geometry is drawn in.

        It is its declared bounds or the box of a patch's first tiles.
        """
        component = element.element
        declared = getattr(component, 'bounds', None)
        if declared is not None:
            xmin, ymin, xmax, ymax = (float(item) for item in declared)
            return (xmin, ymin, xmax, ymax)
        if not getattr(component, 'prototiles', None):
            return None
        names = list(component.prototiles)
        tiles = component.tiles if component.tiles is not None else [(names[0], None)]
        try:
            matrices = [
                np.eye(3) if placement is None else PatchStructure._get_matrix_at(placement, {})
                for _, placement in tiles
            ]
            codes = [names.index(name) for name, _ in tiles]
        except (TypeError, ValueError):
            return None
        xmin, ymin, xmax, ymax = PatchStructure(
            tuple(component.prototiles.items()),
            BaseStructure._get_frozen(codes, np.int64),
            BaseStructure._get_frozen(np.reshape(matrices, (-1, 3, 3)), np.float64),
            0,
        ).get_bounds()
        pad = MARGIN * max(xmax - xmin, ymax - ymin, 1e-12)
        return (xmin - pad, ymin - pad, xmax + pad, ymax + pad)

    @staticmethod
    def _strips(structure: BaseStructure) -> tuple[list[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
        """Return the line strips of a structure and a value per strip.

        The y axis is flipped for Rerun's downward axis.
        """
        segments = structure.get_segments()
        if isinstance(structure, WordStructure):
            values = np.zeros(len(segments)) if structure.depths is None else structure.depths.astype(float)
        elif isinstance(structure, PatchStructure):
            codes = structure._get_segment_codes()
            values = np.concatenate(
                [np.zeros(0), *(np.full(np.count_nonzero(structure.codes == code), float(code)) for code in codes)],
            )
        else:
            values = np.zeros(len(segments))
        strips = list(segments.copy())
        for index, polygons in enumerate(structure.get_polygons()):
            strips += [np.concatenate([polygon, polygon[:1]]) for polygon in polygons]
            values = np.concatenate([values, np.full(len(polygons), float(index))])
        for strip in strips:
            strip[:, 1] *= -1
        return strips, values
