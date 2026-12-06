"""Define speed adaptation.

A speed adaptation brings a speed or a flow towards a desired one over an adaptation time, with optional noise.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ....general.dynamics import RelaxationInteraction


class SpeedAdaptationInteraction(RelaxationInteraction):
    """Adaptation of a speed or a flow towards a desired one over an adaptation time.

    Traffic engineering names it the speed adaptation of a driver, as in the optimal velocity and Payne-Whitham models.
    The rate is `(goal(s) - x) / time(s)` of a value `x` of the target, with optional noise. With a constant goal and
    time and an additive noise of amplitude `sigma`, the value follows the Ornstein-Uhlenbeck process
    `dx = (goal - x) / time dt + sigma dW`, whose stationary variance is `sigma**2 time / 2`. The value is a state of
    the target, such as the flow `Q` of a road, or the speed `"x'"` of a car, the derivative of its position. A goal, a
    time, or a noise is a number or a function of the namespace of the interaction, whose target is `s.target` and
    whose entries of `params` are `s.<name>`.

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

        params:
            The model parameters that the goal, the time, or the noise read, by name, or `None` for none.

    Raises:
        ValidationError:
            A goal, a time, or a noise is neither callable nor a number, raised by `prepare`.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.engineering.common.traffic import SpeedAdaptationInteraction
        >>> relaxation = SpeedAdaptationInteraction('relaxation', target='stock', goal=10.0, time=0.5)
        >>> system = System(
        ...     elements=[Element('stock', values={'x': 0.0})], interactions=[relaxation], until=5.0, dt=0.01
        ... ).prepare()
        >>> round(float(system.simulate().get_values('stock.x')[-1]), 3)
        10.0
    """
