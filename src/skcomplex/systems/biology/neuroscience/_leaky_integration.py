"""Define leaky integration.

A leaky integrator brings a potential or an activity towards its input over a membrane time constant.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ...general.dynamics import RelaxationInteraction


class LeakyIntegrationInteraction(RelaxationInteraction):
    """Leaky integration of a potential or an activity towards its input over a time constant.

    Neuroscience names it the leak of a membrane or of a population, as in the Wilson-Cowan and leaky integrate-and-fire
    models. The rate is `(goal(ns) - x) / time(ns)` of a state `x` of a target, with optional noise. With a constant
    goal and time and an additive noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx =
    (goal - x) / time dt + sigma dW`, whose stationary variance is `sigma**2 time / 2`. A goal or a time function takes
    the namespace of the interaction, which reads the target as `ns.target`, the time as `ns.t`, and the entries of
    `params` by name, and a number stands for a constant. A goal that is a number applies to every component of a vector
    state.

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
            The model parameters by name that the functions read as `ns.<name>`, or `None`.

    Raises:
        ValidationError:
            The state is not a name, or a function is neither callable nor a number.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.neuroscience import LeakyIntegrationInteraction
        >>> relaxation = LeakyIntegrationInteraction('relaxation', target='stock', goal=10.0, time=0.5)
        >>> system = System(
        ...     elements=[Element('stock', values={'x': 0.0})], interactions=[relaxation], until=5.0, dt=0.01
        ... ).prepare()
        >>> round(float(system.simulate().get_values('stock.x')[-1]), 3)
        10.0
    """
