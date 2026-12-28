"""Define propulsion steps.

A step moves a position along a heading by a constant distance every step.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import SR, cos, oo, sin, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import Interaction
from skcomplex.types import Role


class PropulsionStepInteraction(Interaction):
    """Step `x(t + 1) = x + speed (cos theta, sin theta)` of a position in the plane.

    The step is along a heading, in discrete time.

    The step reads the heading at the start of the step, as every map of the step does.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the particle or the group whose positions move.

        speed:
            The distance moved in one step.

        state:
            The name of the vector state that holds the position.

        heading:
            The name of the state that holds the heading.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        state: str = 'x',
        heading: str = 'theta',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.speed = speed
        self.state = state
        self.heading = heading

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the step of the position along the heading.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        position = getattr(context.get_value(self.target), self.state)
        self.laws_ = [DynamicLaw(target=position, increment=position + self._step(context))]

    def _step(self, namespace: SimpleNamespace) -> FreeModuleElement:
        """Return the step `speed (cos theta, sin theta)`."""
        heading = getattr(namespace.get_value(self.target), self.heading)
        return namespace.get_value('speed') * vector(SR, [cos(heading), sin(heading)])
