"""Test the `_images` module of `skcomplex.engine.viz`."""

import math
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import SR, Expression, cos

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import (
    coordinate,
    divergence,
    gradient,
    inverse_helmholtz,
    moment,
    neighbors,
)
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood, PhaseSpace
from skcomplex.engine.solvers import MetropolisSolver, SemiLagrangianSolver
from skcomplex.engine.viz import ImageVisual
from skcomplex.errors import ValidationError
from skcomplex.systems import System
from skcomplex.types import Array, Period, PowerSeries

from ...conftest import _gray_scott
from .conftest import Logs, _first_frame, _frames, _problem_of

ELEMENTARY = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})
RULE_30 = 30
TWO_STREAM_SOLVER = SemiLagrangianSolver(0.25)


class BinaryCellElement(Element):
    """Cells of an automaton whose value `alive` is 0 or 1."""

    def __init__(
        self,
        label: str,
        *,
        alive: Annotated[float | Array, {0, 1}] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.alive = alive


class PowerSeriesCellElement(Element):
    """Cells whose value is a power series of a ring, one row of coefficients per site."""

    def __init__(
        self,
        label: str,
        *,
        ring: PowerSeries,
        value: npt.ArrayLike = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.ring = ring
        self.value = value

    def _get_hints(self) -> dict[str, object]:
        """Return the hint of the value, in the ring of the cell."""
        return {'value': Annotated[object, self.ring]}


class XYSpinElement(Element):
    """Planar spins at the angles `theta`, of period `2 pi`."""

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.theta = theta


class GasDensityElement(Element):
    """Density of a gas on a phase space, drawn as its density along position."""

    _visual = ('image', {'moments': (0,)})

    def __init__(self, label: str, *, x: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.x = x


def _wolfram(left: Array, here: Array, right: Array, **kwargs: object) -> Array:
    """Return the next value of every cell under rule 30, the bit of its pattern of three cells."""
    del kwargs
    pattern = (4 * left + 2 * here + right).astype(int)
    return ((RULE_30 >> pattern) & 1).astype(float)


def _elementary_automaton(n_cells: int = 101) -> System:
    """Return a ring of cells under rule 30, one alive in the middle."""
    alive = np.zeros(n_cells)
    alive[n_cells // 2] = 1.0
    rule = Interaction(
        'rule',
        roles={'target': 'cells'},
        laws=lambda s: [DynamicLaw(target=s.target.alive, update=_wolfram, update_params={'neighborhood': ELEMENTARY})],
    )
    return System(elements=[BinaryCellElement('cells', alive=alive, space=LatticeSpace(n_cells))], interactions=[rule])


def _power_series_automaton(n_cells: int, order: int) -> System:
    """Return a ring of cells of truncated power series whose rule is a difference, one series in the middle."""
    ring = PowerSeries(order)
    values = np.zeros((n_cells, order))
    values[n_cells // 2, 0] = 1.0

    def difference(here: Array, right: Array, **kwargs: object) -> Array:
        del kwargs
        return here - ring.multiply(ring.get_coefficients_of('t'), right)

    rule = Interaction(
        'difference',
        roles={'target': 'cells'},
        laws=lambda s: [DynamicLaw(target=s.target.value, update=difference, update_params={'neighborhood': FORWARD})],
    )
    cells = PowerSeriesCellElement('cells', ring=ring, value=values, space=LatticeSpace(n_cells))
    return System(elements=[cells], interactions=[rule])


def _xy_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the energy of every planar spin over the temperature, which the sampler lowers."""
    theta = s.target.theta
    energy = -s.J * neighbors(cos(theta - s.target.other.theta))
    return [StaticLaw(objective=SR(energy) / SR(s.temperature), over=theta)]


def _poisson_drift(s: SimpleNamespace) -> list[Expression]:
    """Return the velocity along position and the force of the potential of the density along velocity."""
    density = moment(s.target.x, 0, axes=('v',))
    return [coordinate('v'), -gradient(inverse_helmholtz(1 - density), 1)[0]]


def _advection_laws(drift: list[Expression], s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rate of the density, the negative divergence of its flux along a drift."""
    u = s.target.x
    return [DynamicLaw(target=u, rate=-divergence([SR(component) * u for component in drift]))]


def _two_stream(positions: int, velocities: int) -> System:
    """Return electrons in two counter-streaming beams over a neutralizing background, a Vlasov-Poisson plasma."""
    length = 4 * math.pi
    space = PhaseSpace(
        LatticeSpace((positions,), spacing=length / positions, discretization='finite-volume'),
        [('v', velocities, -6.0, 6.0, False)],
    )
    space.prepare()
    x = np.arange(positions) * length / positions
    v = space.coordinates_['v']
    profile = (np.exp(-2 * (v - 1.5) ** 2) + np.exp(-2 * (v + 1.5) ** 2)) * np.sqrt(2 / np.pi) / 2
    gas = GasDensityElement('gas', x=np.outer(1.0 + 0.01 * np.cos(0.5 * x), profile).ravel(), space=space)
    vlasov = Interaction('vlasov', roles={'target': 'gas'}, laws=lambda s: _advection_laws(_poisson_drift(s), s))
    return System(elements=[gas], interactions=[vlasov], solver=TWO_STREAM_SOLVER)


def _plane_gas(positions: int, velocities: int) -> System:
    """Return a gas over one position and two velocity axes with a density wave, which streams freely."""
    length = 2 * math.pi
    axes = [(name, velocities, -6.0, 6.0, False) for name in ('vx', 'vy')]
    space = PhaseSpace(LatticeSpace((positions,), spacing=length / positions, discretization='finite-volume'), axes)
    space.prepare()
    vx, vy = np.meshgrid(space.coordinates_['vx'], space.coordinates_['vy'], indexing='ij')
    x = np.arange(positions) * length / positions
    values = np.multiply.outer(1.0 + 0.2 * np.sin(x), np.exp(-(vx**2 + vy**2) / 2) / (2 * np.pi))
    gas = GasDensityElement('gas', x=values.ravel(), space=space)
    stream = Interaction('stream', roles={'target': 'gas'}, laws=lambda s: _advection_laws([coordinate('vx'), 0, 0], s))
    return System(elements=[gas], interactions=[stream])


def _format(archetype):
    """Return the width and the height of a logged image."""
    image_format = archetype.format.as_arrow_array()[0].as_py()
    return image_format['width'], image_format['height']


def test_views_of_image_without_history_leave_out_space_time():
    """Test that a history of 0 rows declares no space-time view."""
    problem = _problem_of(_elementary_automaton())
    views = ImageVisual(history=0, path=problem.elements[0].path).prepare(problem).views_
    assert [str(view.origin) for view in views] == ['cells/alive']


def test_image_visual_logs_space_time_of_one_dimensional_lattice():
    """Test that a one-dimensional lattice logs a space-time image that grows by one row per frame."""
    problem, frames = _frames(_elementary_automaton(21), steps=5, dt=1.0)
    logs = Logs()
    visual = ImageVisual(path=problem.elements[0].path, recording=logs).prepare(problem)
    for frame in frames:
        visual.apply(frame)
    images = logs.of('cells/space_time/alive')
    assert [type(image).__name__ for image in images] == ['DepthImage'] * len(frames)
    assert [_format(image) for image in images] == [(21, rows) for rows in range(1, len(frames) + 1)]


def test_image_visual_bounds_space_time_rows():
    """Test that the space-time image keeps only the most recent rows."""
    problem, frames = _frames(_elementary_automaton(21), steps=5, dt=1.0)
    logs = Logs()
    visual = ImageVisual(history=3, path=problem.elements[0].path, recording=logs).prepare(problem)
    for frame in frames:
        visual.apply(frame)
    assert _format(logs.of('cells/space_time/alive')[-1]) == (21, 3)


def test_image_visual_draws_a_vector_state_of_a_row_as_sites_by_components():
    """Test that a row of sites with eight components per site draws one image eight pixels high."""
    problem, frame = _first_frame(_power_series_automaton(31, 8))
    logs = Logs()
    visual = ImageVisual(path=problem.elements[0].path, recording=logs).prepare(problem)
    visual.apply(frame)
    assert [str(view.origin) for view in visual.views_] == ['cells/value']
    image = logs.of('cells/value')[0].format.as_arrow_array()[0].as_py()
    assert (image['width'], image['height']) == (31, 8)


def test_image_visual_logs_one_row_as_rgb_image():
    """Test that the current row of a one-dimensional lattice is an image one pixel high, not a column of grey."""
    problem, frame = _first_frame(_elementary_automaton(21))
    logs = Logs()
    ImageVisual(history=0, path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame)
    assert [path for path, _ in logs.logs] == ['cells/alive']
    image = logs.of('cells/alive')[0].format.as_arrow_array()[0].as_py()
    assert (image['width'], image['height'], image['color_model']) == (21, 1, 2)


def test_image_visual_colors_angles_cyclically():
    """Test that angles just either side of ±π get nearly the same color, as on a cyclic palette."""
    spins = XYSpinElement('spins', theta=np.array([-3.1, 3.1, 0.0, 1.5]), space=LatticeSpace((2, 2)))
    sampling = Interaction(
        'sampling',
        roles={'target': 'spins'},
        constants={'J': 1.0, 'temperature': 0.5},
        laws=_xy_laws,
    )
    solver = MetropolisSolver(moves={'spins.theta': 'rotate'})
    problem, frame = _first_frame(System(elements=[spins], interactions=[sampling], solver=solver))
    logs = Logs()
    ImageVisual(path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame)
    image = logs.of('spins/theta')[0]
    pixels = np.asarray(image.buffer.as_arrow_array()[0].as_py(), dtype=int).reshape(4, 3)
    assert np.abs(pixels[0] - pixels[1]).max() < 20
    assert np.abs(pixels[0] - pixels[3]).max() > 60


def test_image_visual_logs_position_velocity_image_and_density_of_two_stream():
    """Test that a two-stream system logs its position-velocity image and its density over position every frame."""
    system = _two_stream(8, 16)
    problem, frames = _frames(system, steps=3, dt=0.1)
    logs = Logs()
    visual = ImageVisual(moments=(0,), history=0, path='gas', recording=logs).prepare(problem)
    for frame in frames:
        visual.apply(frame)
    images = logs.of('gas/x')
    assert [_format(image) for image in images] == [(16, 8)] * len(frames)
    densities = logs.of('gas/x/moment_0')
    assert [type(item).__name__ for item in densities] == ['BarChart'] * len(frames)
    assert len(densities[-1].values.as_arrow_array().to_pylist()[0]['buffer']) == 8
    assert [str(view.origin) for view in visual.views_] == ['gas/x/moment_0', 'gas/x']


def test_image_visual_logs_a_plane_of_a_phase_space():
    """Test that a phase space of three axes logs the plane its slices leave."""
    system = _plane_gas(4, 8)
    problem, frame = _first_frame(system)
    logs = Logs()
    visual = ImageVisual(slices={'vy': 2}, moments=(0,), path='gas', recording=logs).prepare(problem)
    visual.apply(frame)
    assert [_format(image) for image in logs.of('gas/x')] == [(8, 4)]
    assert len(logs.of('gas/x/moment_0')) == 1


def test_image_visual_rejects_slices_that_leave_other_than_two_axes():
    """Test that slices must leave two axes, and that they need a phase space."""
    problem, _ = _first_frame(_plane_gas(4, 8))
    with pytest.raises(ValidationError, match='every axis but two'):
        ImageVisual(slices={'vx': 1, 'vy': 2}, path='gas').prepare(problem)
    problem, _ = _first_frame(_gray_scott(shape=(4, 4)))
    with pytest.raises(ValidationError, match='phase space'):
        ImageVisual(slices={0: 1}, path=problem.elements[0].path).prepare(problem)
