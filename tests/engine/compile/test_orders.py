"""Test the `_orders` module of `skcomplex.engine.compile`."""

from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hyperedges
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role

from ...conftest import _horizon


class _Drag(Interaction):
    """Interaction whose law differentiates a product in time, `(m v)' = -c v`, or the speed itself."""

    def __init__(self, label: str, *, target: Role = 'body', c: float = 1.0, reads_speed: bool = False) -> None:
        super().__init__(label)
        self.target = target
        self.c = c
        self.reads_speed = reads_speed

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        body, t = context.get_value(self.target), context.get_value('time')
        if self.reads_speed:
            self.laws_ = [DynamicLaw(target=body.v.diff(t), rate=-body.v.diff(t))]
        else:
            self.laws_ = [
                DynamicLaw(target=body.v.diff(t), rate=-context.get_value('c') * body.v / body.m + body.m.diff(t)),
            ]


def test_derivative_of_a_constant_is_zero():
    """Test that the derivative of a constant mass is zero, so the speed decays at the rate `c / m`."""
    body = Element('body', states={'v': 1.0}, constants={'m': 2.0})
    system = System(components=[body, _Drag('drag')]).prepare()
    assert system.equations_ == {'body.v': '-drag.c*body.v/body.m'}
    speeds = system.simulate(horizon=np.arange(2.0)).get_values('body.v')
    assert speeds[-1] == pytest.approx(np.exp(-0.5), rel=1e-4)


def test_derivative_of_a_state_at_its_order_raises_a_clear_error():
    """Test that a rate law that reads the derivative it gives names the order and how to raise it."""
    body = Element('body', states={'v': 1.0}, constants={'m': 2.0})
    system = System(components=[body, _Drag('drag', reads_speed=True)])
    with pytest.raises(ValidationError, match=r'only below its declared order, here 1'):
        system.prepare()


def _velocity_alignment(s):
    """Return the pull of the velocity of every member to that of the other member of each pair within reach."""
    x, other = s.get_value('birds.x'), s.get_value('birds.others')[0].x
    pull = hyperedges(
        other.diff(s.get_value('time')) - x.diff(s.get_value('time')),
        size=2,
        neighborhood=Neighborhood('radius', {'radius': 2.0}),
    )
    return [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=pull)]


def test_hyperedges_read_the_derivatives_of_their_other_members():
    """Test that `others[0].x.diff(t)` in a reduction over pairs of neighbours reads the velocity of the other."""
    birds = Element(
        'birds',
        states={'x': np.array([[0.0, 0.0], [1.0, 0.0]]), "x'": np.array([[1.0, 0.0], [-1.0, 0.0]])},
        constants={'n_members': 2},
        space=ContinuousSpace(n_dim=2),
    )
    align = Interaction('align', laws=_velocity_alignment)
    trajectory = System(components=[birds, align]).prepare().simulate(horizon=_horizon(0.01, 0.01))
    velocities = trajectory.get_values("birds.x'")[-1]
    assert velocities[0, 0] == pytest.approx(1.0 - 2.0 * 0.01, abs=1e-3)
    assert velocities[1, 0] == pytest.approx(-1.0 + 2.0 * 0.01, abs=1e-3)
