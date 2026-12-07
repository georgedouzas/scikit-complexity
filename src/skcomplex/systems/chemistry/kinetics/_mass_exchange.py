"""Define mass exchange.

A mass exchange brings a concentration towards a feed or a surface value over a residence or transfer time.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ...general.dynamics import RelaxationInteraction


class MassExchangeInteraction(RelaxationInteraction):
    """Mass exchange of a concentration towards a feed over a residence or transfer time.

    Chemical engineering names it the exchange of a reactor with its feed, or a mass transfer to a surface. The rate is
    `(goal(ns) - x) / time(ns)` of a state `x` of a target, with optional noise. With a constant goal and time and an
    additive noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx = (goal - x) / time dt +
    sigma dW`, whose stationary variance is `sigma**2 time / 2`. A goal, a time, or a noise function takes the namespace
    of the interaction, with the target as `target` and the time as `t`, and a number stands for a constant. A goal
    that is a number applies to every component of a vector state.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state relaxes.

        state:
            The name of the state of the target that relaxes.

        goal:
            A function of the namespace that returns the goal, or a number.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.

        noise:
            A function of the namespace that returns the amplitude of the noise, a number, or `None` for no noise.

        params:
            The model parameters the functions read, by name, such as `{'F': 0.04}`, or `None`. A function reads them
            as `s.<name>`, and a system lists them as `<label>__<name>`.

    Raises:
        ValidationError:
            The state is not a name, or a function is neither callable nor a number.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.chemistry.kinetics import MassExchangeInteraction
        >>> relaxation = MassExchangeInteraction('relaxation', target='stock', goal=10.0, time=0.5)
        >>> system = System(
        ...     elements=[Element('stock', values={'x': 0.0})], interactions=[relaxation], until=5.0, dt=0.01
        ... ).prepare()
        >>> round(float(system.simulate().get_values('stock.x')[-1]), 3)
        10.0
    """
