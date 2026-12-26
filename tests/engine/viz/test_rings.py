"""Test the visual of phases against positions of oscillator rings."""

import math
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, sin

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.problems import Frame
from skcomplex.engine.viz import PhaseRingVisual, RerunObserver
from skcomplex.systems import System
from skcomplex.types import Period, check_random_state

LAG = 1.46


class RingOscillatorElement(Element):
    """Phase oscillators at places on a ring, drawn as their phases against their places."""

    _visual = ('phase_ring', {'phase': 'theta', 'position': 'x'})

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.theta = theta
        self.x = x


def _coupling_laws(neighborhood: Neighborhood, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the lagged coupling of every phase to the phases within its neighbourhood, itself included."""
    theta, other = s.target.theta, s.target.other.theta
    summed = neighbors(sin(other - theta - s.alpha), neighborhood=neighborhood) - sin(s.alpha)
    return [DynamicLaw(target=theta.diff(s.t), rate=s.K * summed)]


def _chimera_ring(n_oscillators: int, R: int, random_state: int | None = None) -> System:
    """Return identical phase oscillators on a ring, each coupled to its `R` nearest neighbours on either side."""
    ring = RingOscillatorElement(
        'ring',
        theta=check_random_state(random_state).uniform(0, 2 * math.pi, n_oscillators),
        x=np.arange(n_oscillators, dtype=float).reshape(-1, 1),
        n_members=n_oscillators,
        space=ContinuousSpace((float(n_oscillators),), boundary='periodic'),
    )
    neighborhood = Neighborhood('radius', {'radius': R + 0.5})
    coupling = Interaction(
        'coupling',
        roles={'target': 'ring'},
        constants={'K': 1 / (2 * R), 'alpha': LAG},
        laws=lambda s: _coupling_laws(neighborhood, s),
    )
    rotation = Interaction(
        'rotation',
        roles={'target': 'ring'},
        constants={'omega': 0.0},
        laws=lambda s: [DynamicLaw(target=s.target.theta.diff(s.t), rate=SR(s.omega))],
    )
    return System(elements=[ring], interactions=[rotation, coupling], random_state=random_state)


class Logs:
    """Recording stand-in that keeps the entity paths and archetypes it receives."""

    def __init__(self):
        self.logs = []

    def log(self, path, archetype, static=False):
        """Keep a logged entity path and archetype."""
        self.logs.append((path, archetype))

    def of(self, path):
        """Return the archetypes logged under a path."""
        return [archetype for logged, archetype in self.logs if logged == path]


def test_phase_ring_visual_logs_wrapped_phases_against_index():
    """Test that every oscillator of a chimera ring is a point at its index and its phase in (-π, π], drawn upward."""
    trajectory = _chimera_ring(20, 3, random_state=0).prepare().simulate(horizon=0.0)
    problem = trajectory.problem
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.constants[-1], problem)
    logs = Logs()
    (
        PhaseRingVisual('theta', position='x', path=problem.elements[0].path, recording=logs)
        .prepare(problem)
        .apply(frame)
    )
    points = np.asarray(logs.of('ring/phases')[0].positions.as_arrow_array().to_pylist())
    assert points.shape == (20, 2)
    np.testing.assert_allclose(points[:, 0], np.arange(20))
    phases = -points[:, 1] / (0.6 * 19 / (2 * np.pi))
    assert np.all((phases > -np.pi - 1e-9) & (phases <= np.pi + 1e-9))


def test_chimera_ring_shows_phases_first():
    """Test that the default blueprint of the nonlocal ring chimera shows the phases of the ring first."""
    problem = PassCompiler().prepare(_chimera_ring(20, 3).prepare()).apply().problem_
    blueprint = RerunObserver(blueprint='default').prepare(problem).blueprint_
    stack, views = [blueprint.root_container], []
    while stack:
        part = stack.pop(0)
        if hasattr(part, 'origin'):
            views.append(part)
        else:
            stack = list(part.contents) + stack
    assert str(views[0].origin) == 'ring/phases'
