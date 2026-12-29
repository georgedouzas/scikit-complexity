"""Test the `_scalars` module of `skcomplex.engine.viz`."""

from functools import partial
from types import SimpleNamespace

import numpy as np

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.viz import ScalarsVisual
from skcomplex.systems import Element, Interaction, System

from .conftest import Logs, _first_frame

N_SITES = 40
MAX_LAG = 3


def _series_color(archetype):
    """Return the color of logged series lines."""
    return archetype.colors.as_arrow_array().to_pylist()[0]


def _bloom_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the growth of white and black daisies at their own rates."""
    return [
        DynamicLaw(target=s.get_value('planet.white'), rate=s.get_value('a') * s.get_value('planet.white')),
        DynamicLaw(target=s.get_value('planet.black'), rate=s.get_value('b') * s.get_value('planet.black')),
    ]


def _spring_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the swings of two pendulums whose bobs are joined by a spring of stiffness `k`."""
    first, second = s.get_value('left.theta'), s.get_value('right.theta')
    return [
        DynamicLaw(target=first.diff(s.get_value('time'), 2), rate=-first + s.get_value('k') * (second - first)),
        DynamicLaw(target=second.diff(s.get_value('time'), 2), rate=-second + s.get_value('k') * (first - second)),
    ]


def _visit_laws(target: str, other: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the infected fraction of the city `target` visited by the infected of `other`, immune `MAX_LAG` steps."""
    home, away = s.get_value(f'{target}.x'), s.get_value(f'{other}.x')
    immune = home + sum(home(t=s.get_value('time') - step) for step in range(1, MAX_LAG + 1))
    return [DynamicLaw(target=home, update=s.get_value('a') * (home + s.get_value('e') * away) * (1 - immune))]


def _relaxation_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the relaxation of every site of a ring at the rate `F`."""
    return [DynamicLaw(target=s.get_value('ring.x'), rate=-s.get_value('F') * s.get_value('ring.x'))]


def _daisyworld() -> System:
    """Return the planet `planet` with the white and black daisies."""
    planet = Element('planet', states={'white': 0.2, 'black': 0.2})
    bloom = Interaction('bloom', constants={'a': 0.1, 'b': 0.2}, laws=_bloom_laws)
    return System(components=[planet, bloom])


def _coupled_pendulums() -> System:
    """Return the pendulums `left` and `right`, the angle `theta` of each a second-order state."""
    return System(
        components=[
            Element('left', states={'theta': 0.5}),
            Element('right', states={'theta': 0.0}),
            Interaction('spring', constants={'k': 1.0}, laws=_spring_laws),
        ],
    )


def _delayed_sirs() -> System:
    """Return the cities `first` and `second`, each keeping its infected fractions of the last steps as lag states."""
    past = {f'x[-{step}]': 0.0 for step in range(1, MAX_LAG + 1)}
    params = {'a': 2.0, 'e': 0.1}
    return System(
        components=[
            Element('first', states={'x': 0.01, **past}),
            Element('second', states={'x': 0.0, **past}),
            Interaction(
                'visits_first',
                constants=params,
                laws=partial(_visit_laws, 'first', 'second'),
            ),
            Interaction(
                'visits_second',
                constants=params,
                laws=partial(_visit_laws, 'second', 'first'),
            ),
        ],
    )


def _ring() -> System:
    """Return the ring `ring` of `N_SITES` sites, a vector state `x`."""
    values = np.full(N_SITES, 8.0)
    values[0] += 0.01
    relaxation = Interaction('relaxation', constants={'F': 8.0}, laws=_relaxation_laws)
    return System(
        components=[Element('ring', states={'x': values}), relaxation],
        space=ContinuousSpace(n_dim=N_SITES),
    )


def test_scalars_visual_gives_states_distinct_colors():
    """Test that the white and black daisies of Daisyworld get distinct static series colors."""
    problem, frame = _first_frame(_daisyworld())
    logs = Logs()
    visual = ScalarsVisual(path=problem.elements[0].path, recording=logs).prepare(problem)
    visual.apply(frame)
    visual.apply(frame)
    white = [item for item in logs.of('planet/white') if type(item).__name__ == 'SeriesLines']
    black = [item for item in logs.of('planet/black') if type(item).__name__ == 'SeriesLines']
    assert len(white) == len(black) == 1
    assert 'planet/white' in logs.static
    assert _series_color(white[0]) != _series_color(black[0])


def test_scalars_visual_colors_elements_apart():
    """Test that the first states of two elements get distinct series colors."""
    problem, frame = _first_frame(_coupled_pendulums())
    logs = Logs()
    for element in problem.elements:
        ScalarsVisual(path=element.path, recording=logs).prepare(frame.problem).apply(frame)
    left = next(item for item in logs.of('left/theta') if type(item).__name__ == 'SeriesLines')
    right = next(item for item in logs.of('right/theta') if type(item).__name__ == 'SeriesLines')
    assert _series_color(left) != _series_color(right)


def test_scalars_visual_leaves_out_lag_companions():
    """Test that the past values a delayed system keeps as lag states are not logged as series."""
    problem, frame = _first_frame(_delayed_sirs())
    logs = Logs()
    ScalarsVisual(path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame)
    paths = {path for path, _ in logs.logs}
    assert 'first/x' in paths
    assert not any('_lag' in path for path in paths)


def test_scalars_visual_logs_chosen_components():
    """Test that a scalars visual with chosen components logs only those components of a vector state."""
    problem, frame = _first_frame(_ring())
    logs = Logs()
    (ScalarsVisual(components=[0, 1, 2], path=problem.elements[0].path, recording=logs).prepare(problem).apply(frame))
    scalars = [item for item in logs.of('ring/x') if type(item).__name__ == 'Scalars']
    assert len(scalars[0].scalars.as_arrow_array().to_pylist()) == 3


def test_scalars_visual_names_derivatives_with_primes():
    """Test that the angular velocity of a pendulum is logged under the escaped `left/theta'`, not `left/theta_d1`."""
    problem, frame = _first_frame(_coupled_pendulums())
    logs = Logs()
    ScalarsVisual(path='left', recording=logs).prepare(problem).apply(frame)
    paths = {path for path, _ in logs.logs}
    assert "left/theta\\'" in paths
    assert not any('_d1' in path for path in paths)
