"""
# Sierpiński substitutions

A triangle becomes the Sierpiński gasket as every triangle is replaced by its three corner copies of half its side,
leaving holes at every scale. The same substitution of a square by the eight copies of a third of its side around its
middle gives the Sierpiński carpet, shown in the figure below.
"""

# %%
# The triangle is substituted for six generations, so the last patch holds 729 triangles, drawn as a filled image.
# The blueprint shows the gasket at the last generation.

import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from shared.general.rewriting import (
    GeometryVisual,
    PatchElement,
    RewritingError,
    Substitution,
)
from shared.general.rewriting.types import Placement, Vertices
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import (
    BaseSolver,
)
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

SHAPES = ('triangle', 'carpet')


class SierpinskiInteraction(Interaction):
    """Replacement of every triangle or square of a patch by the scaled copies of the Sierpiński triangle or carpet.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the patch.

        shape:
            `'triangle'` or `'carpet'`.

    Raises:
        ValidationError:
            The shape is unknown.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, shape: str = 'triangle') -> None:
        super().__init__(label)
        self.target = target
        self.shape = shape

    def _check(self) -> None:
        """Raise an error for an unknown shape.

        Raises:
            ValidationError:
                The shape is unknown.
        """
        super()._check()
        self._get_sierpinski_tiles(self.shape)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the substitution of every polygon by its scaled copies.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        prototile, _, pieces = self._get_sierpinski_tiles(self.shape)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=Substitution(prototile, pieces).rewrite)]

    @staticmethod
    def _get_sierpinski_tiles(shape: str) -> tuple[str, Vertices, list[tuple[str, Placement]]]:
        """Return the name and the vertices of the prototile of a Sierpiński shape and its scaled replacing copies."""
        if shape == 'triangle':
            height = np.sqrt(3) / 2
            corners = [(0.0, 0.0), (0.5, 0.0), (0.25, height / 2)]
            pieces: list[tuple[str, Placement]] = [
                ('triangle', {'scale': 0.5, 'translation': corner}) for corner in corners
            ]
            return 'triangle', [(0.0, 0.0), (1.0, 0.0), (0.5, height)], pieces
        if shape == 'carpet':
            cells = [(column, row) for row in range(3) for column in range(3) if (column, row) != (1, 1)]
            pieces = [('square', {'scale': 1 / 3, 'translation': (column / 3, row / 3)}) for column, row in cells]
            return 'square', [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], pieces
        error_msg = f'Unknown shape {shape!r}. Use one of {", ".join(SHAPES)}.'
        raise ValidationError(error_msg)


class SierpinskiSubstitutionSystem(BaseSystem):
    """The Sierpiński triangle or carpet.

    The shape is the substitution of a polygon by scaled copies of itself.

    The triangle is replaced by its three corner copies of half its side, so generation `n` has `3^n` triangles of
    total area `(3/4)^n` times the first, and the gasket has the similarity dimension `log 3 / log 2`, about 1.585. The
    square is replaced by the eight copies of a third of its side around its middle, so generation `n` has `8^n`
    squares of area `(8/9)^n`, and the carpet has the dimension `log 8 / log 3`, about 1.893. The system has the patch
    `sierpinski` and its number of polygons `sierpinski.size`.

    Args:
        shape:
            `'triangle'` or `'carpet'`.

        filled:
            Whether the geometry visual draws the polygons as a filled image instead of outlines.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The shape is unknown.

    References:
        - Sierpiński 1915
        - Sierpiński 1916
        - Thurner, Hanel, and Klimek 2018
        - Trzaska 2023
    """

    _topics = ('fractal', 'substitution', 'rewriting system')

    def __init__(
        self,
        *,
        shape: str = 'triangle',
        filled: bool = True,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.filled = filled

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        prototile, vertices, _ = SierpinskiInteraction._get_sierpinski_tiles(self.shape)
        sierpinski = PatchElement('sierpinski', prototiles={prototile: vertices}, filled=self.filled)
        copies = SierpinskiInteraction('copies', target='sierpinski', shape=self.shape)
        return System(self.label, elements=[sierpinski], interactions=[copies])


SYSTEM = 'sierpinski_substitution'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(origin='/sierpinski', name='sierpinski'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = SierpinskiSubstitutionSystem().prepare().simulate(observers=[observer], horizon=6)

# %%
# Area and box-counting dimension
# -------------------------------
# Every generation keeps three quarters of the area of the gasket and eight ninths of the area of the carpet, so the
# logarithms of the areas fall on straight lines. The number of boxes of side `s` that the raster of the gasket
# touches should fall as `s^-D` with the similarity dimension `D = log 3 / log 2`, about 1.585, and the carpet's with
# `D = log 8 / log 3`, about 1.893.

carpet = SierpinskiSubstitutionSystem(shape='carpet').prepare().simulate(horizon=4)
generations = trajectory.times
gasket_area = trajectory.get_values('sierpinski.area') / trajectory.get_values('sierpinski.area')[0]
carpet_area = carpet.get_values('sierpinski.area')
sizes = np.array([4, 8, 16, 32, 64, 128])
fig, (decay, boxes) = plt.subplots(1, 2, figsize=(10, 4.5))
decay.semilogy(generations, gasket_area, 'o', label='gasket')
decay.semilogy(generations, 0.75**generations, '--', color='black', label='(3/4)^n')
decay.semilogy(carpet.times, carpet_area, 's', label='carpet')
decay.semilogy(carpet.times, (8 / 9) ** carpet.times, ':', color='black', label='(8/9)^n')
decay.set_xlabel('generation n')
decay.set_ylabel('area relative to generation 0')
decay.set_title('Area of the substitutions')
decay.legend()
for name, structure, dimension in [
    ('gasket', trajectory.get_structure('sierpinski', 6), np.log(3) / np.log(2)),
    ('carpet', carpet.get_structure('sierpinski', 4), np.log(8) / np.log(3)),
]:
    grid = structure.get_raster(512)
    counts = np.array([grid.reshape(512 // size, size, 512 // size, size).any(axis=(1, 3)).sum() for size in sizes])
    boxes.loglog(sizes, counts, 'o', label=f'{name}, slope -{dimension:.3f}')
    boxes.loglog(sizes, counts[0] * (sizes / sizes[0]) ** -dimension, '--', color='black')
boxes.set_xlabel('box side s (pixels)')
boxes.set_ylabel('occupied boxes')
boxes.set_title('Box counting')
boxes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Sierpinski gasket and carpet have their counts and
# areas. Then come the former tests of `shared.general.rewriting`.

check_system(SierpinskiSubstitutionSystem())

# Check the number and the area of the squares of the carpet at generation 4.
trajectory = SierpinskiSubstitutionSystem(shape='carpet').prepare().simulate(horizon=4)
carpet = trajectory.get_structure('sierpinski', 4)
assert carpet.parts == 4096
np.testing.assert_allclose(carpet.get_area(), (8 / 9) ** 4, rtol=0.0, atol=1e-12)
with expect_error(ValidationError, 'Unknown shape'):
    SierpinskiSubstitutionSystem(shape='hexagon').prepare()

# Check that the raster of the filled gasket covers (3/4)^6 of the pixels of the triangle.
trajectory = SierpinskiSubstitutionSystem().prepare().simulate(horizon=6)
first, last = trajectory.get_structure('sierpinski', 0), trajectory.get_structure('sierpinski', 6)
bounds = first.get_bounds()
share = last.get_raster(512, bounds).sum() / first.get_raster(512, bounds).sum()
np.testing.assert_allclose(share, 0.75**6, rtol=0.02, atol=0.0)

# Check the counts, the areas, the rasters, and the corners of the gasket and the carpet against literal values.
trajectory = SierpinskiSubstitutionSystem().prepare().simulate(horizon=2)
gasket = trajectory.get_structure('sierpinski', 2)
assert trajectory.get_values('sierpinski.size').tolist() == [1.0, 3.0, 9.0]
np.testing.assert_allclose(gasket.get_area(), 0.24356964481437335, rtol=0.0, atol=1e-12)
np.testing.assert_allclose(gasket.get_bounds(), (0.0, 0.0, 1.0, 0.8660254037844386), rtol=0.0, atol=1e-12)
assert gasket.get_raster(32).sum() == 264
corners = [[[0.0, 0.0], [0.25, 0.0], [0.125, 0.216506350946]], [[0.25, 0.0], [0.5, 0.0], [0.375, 0.216506350946]]]
assert np.allclose(gasket.get_polygons()[0][:2], corners, rtol=0, atol=1e-11)
trajectory = SierpinskiSubstitutionSystem(shape='carpet').prepare().simulate(horizon=2)
carpet = trajectory.get_structure('sierpinski', 2)
assert trajectory.get_values('sierpinski.size').tolist() == [1.0, 8.0, 64.0]
np.testing.assert_allclose(carpet.get_area(), 0.7901234567901236, rtol=0.0, atol=1e-12)
assert carpet.get_raster(27).sum() == 576

# Check that a filled patch and its outlines are logged.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    for filled in (True, False):
        recorder = RerunObserver('sierpinski', save_path=tmp_path / f'sierpinski_{filled}.rrd', blueprint='default')
        SierpinskiSubstitutionSystem(filled=filled).prepare().simulate(observers=[recorder], horizon=3)
        assert recorder.logged_frames_ == 4
    assert repr(GeometryVisual()) == 'GeometryVisual()'
    del recorder  # The recording lies in a folder that is gone, so the gallery must not look for it.

# Check that the Sierpinski carpet replaces a square by eight smaller ones.
interaction = SierpinskiInteraction('copies', target='sierpinski', shape='carpet')
assert (
    len(interaction.prepare(SimpleNamespace(target=SimpleNamespace())).laws_[0].get_params()['update'].__self__.pieces)
    == 8
)


# The former tests of the patches and substitutions of `shared.general.rewriting`.


INTERVAL = {'interval': [(0, 0), (1, 0)]}


def test_patch_checks_its_prototiles_and_tiles() -> None:
    """Test that a patch needs prototiles and tiles of known prototiles at valid placements."""
    for patch, message in [
        (PatchElement('cantor'), 'at least one'),
        (PatchElement('cantor', prototiles={'point': [(0, 0)]}), "key 'point' in the prototiles of the patch 'cantor'"),
        (PatchElement('cantor', [('interval', {'shear': 1.0})], prototiles=INTERVAL), "Unknown key 'shear'"),
        (PatchElement('cantor', [('interval', {'matrix': [[1, 0], [0, 1]]})], prototiles=INTERVAL), "'matrix'"),
        (PatchElement('cantor', [('square', {})], prototiles=INTERVAL), "unknown prototile 'square'"),
        (PatchElement('cantor', [('interval', {'translation': (0,)})], prototiles=INTERVAL), 'translation'),
    ]:
        with expect_error(RewritingError, message):
            patch.prepare()


def test_patch_is_drawn_as_its_geometry() -> None:
    """Test that a prepared patch is drawn as the geometry of its tiles, as outlines by default."""
    patch = PatchElement('cantor', [('interval', {})], prototiles=INTERVAL).prepare()
    assert (patch.default_visual_[0], patch.filled) == (GeometryVisual, False)


def test_substitution_checks_its_pieces() -> None:
    """Test that a substitution refuses pieces that are no pair of a name and a valid dict of an affine map."""
    for pieces, message in [
        ([('interval', 0.5)], 'a prototile name and a dict'),
        ([('interval', {'size': 0.5})], "Unknown key 'size' in a map of the pieces of the substitution of 'interval'"),
        ([('interval', {'translation': (1, 0, 0)})], "'translation'"),
        ([('interval', {'matrix': [[1, 0], [0, 1]]})], "'matrix'"),
    ]:
        with expect_error(RewritingError, message):
            Substitution('interval', pieces)._check()


def test_substitution_evaluates_its_maps_with_defaults() -> None:
    """Test that the value of a substitution gives every map its scale, rotation, and translation, with defaults."""
    law = Substitution('interval', [('interval', {'scale': 0.5})])
    assert law._get_value({}) == [('interval', (0.5, 0.0, (0.0, 0.0)))]


test_patch_checks_its_prototiles_and_tiles()
test_patch_is_drawn_as_its_geometry()
test_substitution_checks_its_pieces()
test_substitution_evaluates_its_maps_with_defaults()
