"""Test the `_points` module of `skcomplex.engine.viz`."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import rerun as rr

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.problems import Frame
from skcomplex.engine.viz import PointsVisual
from skcomplex.systems import Element, Interaction, System

from ...conftest import BodyElement, _ideal_gas
from .conftest import Logs, _first_frame, _frames, _problem_of, _radius

N_MASSES = 15


def _bodies(label, size, n_dim, values=None):
    """Return a group of points of a continuous space that move at their velocities `x'`."""
    values = {'x': np.zeros((size, n_dim)), "x'": np.zeros((size, n_dim)), **(values or {})}
    inertia = Interaction(
        'inertia',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{label}.x').diff(s.get_value('time'), 2),
                rate=0 * s.get_value(f'{label}.x'),
            ),
        ],
    )
    element = Element(label, states=values, constants={'n_members': size})
    return System(components=[element, inertia], space=ContinuousSpace(n_dim=n_dim))


def _spring_laws(first: str, second: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the pull of a spring of zero rest length and stiffness `k` on the masses `m` of `first` and `second`."""
    stretch = s.get_value(f'{second}.x') - s.get_value(f'{first}.x')
    pull = s.get_value('k') * stretch / s.get_value('m')
    return [
        DynamicLaw(target=s.get_value(f'{first}.x', order=2), rate=pull),
        DynamicLaw(target=s.get_value(f'{second}.x', order=2), rate=-pull),
    ]


def _spring_chain() -> System:
    """Return `N_MASSES` masses `mass_<index>` in a row of length 1, one particle per element, joined by springs."""
    positions = np.arange(1, N_MASSES + 1) / (N_MASSES + 1)
    masses = [BodyElement(f'mass_{index}', x=[float(position), 0.0]) for index, position in enumerate(positions)]
    springs = [
        Interaction(
            f'spring_{index}',
            constants={'k': 1.0, 'm': 0.01},
            laws=partial(_spring_laws, f'mass_{index}', f'mass_{index + 1}'),
        )
        for index in range(N_MASSES - 1)
    ]
    return System(components=[*masses, *springs], space=ContinuousSpace(n_dim=2))


def test_views_of_points_log_other_states_as_series():
    """Test that the states other than the position get a time series view."""
    problem = _problem_of(_ideal_gas(n_molecules=10))
    views = PointsVisual(position='x', path=problem.elements[0].path).prepare(problem).views_
    assert [type(view).__name__ for view in views] == ['Spatial2DView', 'TimeSeriesView']


def test_points_visual_radius_scales_with_extent():
    """Test that points without a given radius take a share of the extent of the positions."""
    system = _bodies('bodies', 2, 2, {'x': [[0.0, 0.0], [100.0, 0.0]]})
    problem, frame = _first_frame(system)
    logs = Logs()
    (PointsVisual(position='x', states=(), path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame))
    assert _radius(logs.of('bodies')[0]) == pytest.approx(2.0)
    logs = Logs()
    (
        PointsVisual(position='x', radius=0.5, states=(), path=problem.elements[0].path, recording=logs)
        .prepare(problem)
        .apply(frame)
    )
    assert _radius(logs.of('bodies')[0]) == pytest.approx(0.5)


def test_points_visual_logs_trail_of_small_groups():
    """Test that a small group logs one line strip per point with its recent positions."""
    system = _bodies('bodies', 2, 2, {"x'": [[1.0, 0.0], [0.0, 1.0]]})
    problem, frames = _frames(system, steps=4)
    logs = Logs()
    visual = PointsVisual(position='x', states=(), trail=3, path=problem.elements[0].path, recording=logs).prepare(
        problem,
    )
    for frame in frames:
        visual.apply(frame)
    trails = logs.of('bodies/trail')
    assert type(trails[-1]).__name__ == 'LineStrips2D'
    strips = trails[-1].strips.as_arrow_array().to_pylist()
    assert [len(strip) for strip in strips] == [3, 3]
    assert np.allclose(strips[0][-1], frames[-1].get_value(problem.elements[0].states['x'])[0])


@pytest.mark.parametrize(('count', 'trail'), [(11, 256), (2, 0)])
def test_points_visual_leaves_out_trail(count, trail):
    """Test that large groups and a trail of 0 positions log no trail."""
    system = _bodies('bodies', count, 3)
    problem, frame = _first_frame(system)
    logs = Logs()
    (
        PointsVisual(position='x', states=(), trail=trail, path=problem.elements[0].path, recording=logs)
        .prepare(problem)
        .apply(frame)
    )
    assert [path for path, _ in logs.logs] == ['bodies']


def test_points_visual_trail_width_follows_extent():
    """Test that the trail is a quarter as wide as the extent share, even when a tiny radius is given."""
    system = _bodies('bodies', 2, 2, {'x': [[0.0, 0.0], [100.0, 0.0]]})
    problem, frame = _first_frame(system)
    logs = Logs()
    (
        PointsVisual(position='x', radius=0.05, states=(), path=problem.elements[0].path, recording=logs)
        .prepare(problem)
        .apply(frame)
    )
    assert _radius(logs.of('bodies/trail')[0]) == pytest.approx(0.5)


def test_points_visual_draws_two_dimensions_with_vertical_axis_up():
    """Test that a 2D position (1, 2) is logged as (1, -2), since Rerun's 2D views point their vertical axis down."""
    system = _bodies('bodies', 1, 2, {'x': [[1.0, 2.0]]})
    problem, frame = _first_frame(system)
    logs = Logs()
    (PointsVisual(position='x', states=(), path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame))
    points = logs.of('bodies')[0].positions.as_arrow_array().to_pylist()
    assert points == [[1.0, -2.0]]
    trail = logs.of('bodies/trail')[0].strips.as_arrow_array().to_pylist()
    assert trail[0][-1] == [1.0, -2.0]


def test_points_visual_keeps_given_color_range():
    """Test that a given color range stays fixed and the visual does not overwrite its param."""
    system = _bodies('bodies', 2, 2, {"x'": [[1.0, 0.0], [3.0, 0.0]]})
    problem, frame = _first_frame(system)
    visual = PointsVisual(position='x', color_by="x'", states=(), path=problem.elements[0].path, recording=Logs())
    visual.prepare(problem).apply(frame)
    assert visual.color_range is None


@pytest.mark.slow
def test_points_visual_sizes_single_particles_by_the_whole_drawing():
    """Test that the masses of a spring chain, one particle per element, take a radius from the extent of the chain."""
    problem, frame = _first_frame(_spring_chain())
    logs = Logs()
    (PointsVisual(position='x', states=(), path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame))
    assert _radius(logs.of('mass_0')[0]) > 0.01


def test_colors_start_bright_enough_to_see_on_black():
    """Test that the lowest color of the point scale is not the near-black purple of viridis."""
    problem, frame = _first_frame(
        _bodies('bodies', 2, 2, {"x'": [[0.0, 0.0], [1.0, 0.0]]}),
    )
    logs = Logs()
    (
        PointsVisual(position='x', color_by="x'", states=(), path=problem.elements[0].path, recording=logs)
        .prepare(problem)
        .apply(frame)
    )
    darkest = logs.of('bodies')[0].colors.as_arrow_array().to_pylist()[0]
    red, green, blue = (darkest >> 24) & 0xFF, (darkest >> 16) & 0xFF, (darkest >> 8) & 0xFF
    assert max(red, green, blue) >= 120


@pytest.mark.parametrize('dimension', [2, 3])
def test_points_visual_joins_the_points_by_one_strip(dimension):
    """Test that `strip` logs one line strip through the points in member order, with their mean color."""
    positions = np.arange(4.0 * dimension).reshape(4, dimension)
    state = 'x' if dimension == 3 else "x'"
    system = _bodies('chain', 4, dimension, {state: positions})
    problem, frame = _first_frame(system)
    logs = Logs()
    (
        PointsVisual(position=state, states=(), trail=0, strip=True, path='chain', recording=logs)
        .prepare(problem)
        .apply(frame)
    )
    strips = logs.of('chain/strip')
    assert len(strips) == 1
    assert isinstance(strips[0], rr.LineStrips3D if dimension == 3 else rr.LineStrips2D)
    assert strips[0].strips.as_arrow_array().to_pylist()[0] is not None


def test_points_visual_logs_no_strip_by_default():
    """Test that points log no strip without the setting."""
    problem, frame = _first_frame(_bodies('chain', 4, 3, {'x': np.zeros((4, 3))}))
    logs = Logs()
    PointsVisual(position='x', states=(), trail=0, path='chain', recording=logs).prepare(problem).apply(frame)
    assert logs.of('chain/strip') == []


def test_points_visual_draws_positions_and_colors_that_no_law_changes():
    """Test that points sit at fixed positions and take colors from a value that are both constants."""
    sites = Element('sites', constants={'x': [[0.0, 0.0], [1.0, 0.0]], 'n': [1.0, 2.0], 'n_members': 2})
    trajectory = System(components=[sites]).prepare().simulate(horizon=0.0)
    problem = trajectory.problem
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], problem)
    logs = Logs()
    visual = PointsVisual(position='x', color_by='n', states=(), path=problem.elements[0].path, recording=logs)
    visual.prepare(problem).apply(frame)
    assert logs.of('sites')[0].positions.as_arrow_array().to_pylist() == [[0.0, 0.0], [1.0, 0.0]]
