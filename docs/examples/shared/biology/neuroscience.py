"""The parts that several neuroscience scripts of the gallery share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from shared.general.dynamics import RelaxationInteraction


class LeakyIntegrationInteraction(RelaxationInteraction):
    """Leaky integration of a potential or an activity towards its input over a time constant.

    Neuroscience names it the leak of a membrane or of a population, as in the Wilson-Cowan and leaky integrate-and-fire
    models. The rate is `(goal(ns) - x) / time(ns)` of a state `x` of a target, with optional noise. With a constant
    goal and time and an additive noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx =
    (goal - x) / time dt + sigma dW`, whose stationary variance is `sigma**2 time / 2`. A goal or a time function takes
    the view of the interaction, which reads a state of the target by path, such as `ns.get_value('neurons.v')`, the
    time as `ns.get_value('time')`, and an entry of `constants` by its name, and a number stands for a constant. A goal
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

        constants:
            The model constants by name that the functions read as `ns.<name>`, or `None`.

    Raises:
        ValidationError:
            The state is not a name, or a function is neither callable nor a number.
    """
