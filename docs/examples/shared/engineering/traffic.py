"""Traffic realizations shared by the engineering packages.

They are cars, the adaptation of a speed or a flow towards a desired one, and the optimal velocity model.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo, tanh
from sage.sets.real_set import RealSet

from shared.general.dynamics import RelaxationInteraction
from skcomplex.components.laws.utils import mod, shift_member
from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element
from skcomplex.types import Role


class CarElement(Element):
    """Car on a road at the position `x`, whose speed is the derivative `x'`.

    The interactions that drive the car give the acceleration `x''`, and the speed `x'` starts at zero unless `values`
    gives it.

    Args:
        label:
            The label of the car or the group of cars.

        x:
            The initial position, one value per car or one for all.

        states:
            Further values by name, such as the starting speed `"x'"`.

        n_members:
            The number of cars, or `None` for one.

        space:
            The road, a continuous space of one dimension whose axis `x` makes the position of a car its place, or
            `None` for none.
    """

    def __init__(
        self,
        label: str,
        x: object = 0.0,
        *,
        states: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, states=states, space=space)
        self.n_members = n_members
        self.x = x


class SpeedAdaptationInteraction(RelaxationInteraction):
    """Adaptation of a speed or a flow towards a desired one over an adaptation time.

    Traffic engineering names it the speed adaptation of a driver, as in the optimal velocity and Payne-Whitham models.
    The rate is `(goal(s) - x) / time(s)` of a value `x` of the target, with optional noise. With a constant goal and
    time and an additive noise of amplitude `sigma`, the value follows the Ornstein-Uhlenbeck process
    `dx = (goal - x) / time dt + sigma dW`, whose stationary variance is `sigma**2 time / 2`. The value is a state of
    the target, such as the flow `Q` of a road, or the speed `"x'"` of a car, the derivative of its position. A goal, a
    time, or a noise is a number or a function of the view of the interaction, which reads a value of the target by
    path, such as `s.get_value('cars.x')`, and an entry of `constants` by its name, such as `s.get_value('V0')`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose value relaxes.

        state:
            The name of the value of the target that relaxes, with a prime for the derivative of a value.

        goal:
            A function of the namespace that returns the goal, or a number.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.

        noise:
            A function of the namespace that returns the amplitude of the noise, a number, or `None` for no noise.

        constants:
            The model constants that the goal, the time, or the noise read, by name, or `None` for none.

    Raises:
        ValidationError:
            A goal, a time, or a noise is neither callable nor a number, raised by `prepare`.
    """


class OptimalVelocityInteraction(SpeedAdaptationInteraction):
    """Relaxation of the speed `x'` of every car of a ring road.

    The speed follows `x'' = a (V(h) - x')` with the optimal velocity `V(h) = V0 (tanh(h - hc) + tanh(hc))` of the
    headway `h` to the next car, a relaxation over the time `1 / a`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of cars, in the order they drive.

        a:
            The sensitivity, the inverse of the relaxation time.

        V0:
            The scale of the optimal velocity.

        hc:
            The safe headway, where the optimal velocity turns.

        road_length:
            The length of the ring road.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        V0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        hc: Annotated[float, RealSet.open(0, oo)] = 2.0,
        road_length: Annotated[float, RealSet.open(0, oo)] = 40.0,
    ) -> None:
        super().__init__(label, target=target, state="x'")
        self.a = a
        self.V0 = V0
        self.hc = hc
        self.road_length = road_length

    def _get_goal(self, namespace: SimpleNamespace) -> object:
        """Return the optimal velocity of the headway of every car."""
        x, road_length = namespace.get_value(f'{self.target}.x'), namespace.get_value('road_length')
        headway = OptimalVelocityInteraction._get_headway(x, road_length)
        hc = namespace.get_value('hc')
        return namespace.get_value('V0') * (tanh(headway - hc) + tanh(hc))

    def _get_time(self, namespace: SimpleNamespace) -> object:
        """Return the relaxation time `1 / a`."""
        return 1 / namespace.get_value('a')

    @staticmethod
    def _get_headway(x: Expression, road_length: Expression) -> Expression:
        """Return the distance from every car of a ring road to the car ahead.

        The car ahead is the next member of the group.
        """
        return mod(shift_member(x, 1) - x, road_length)
