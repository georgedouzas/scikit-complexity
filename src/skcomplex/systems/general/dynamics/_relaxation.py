"""Define the relaxation of a state towards a goal over a relaxation time.

Several fields name it for what it describes, such as the leak of a neuron, the speed adaptation of a car, the partial
adjustment of an economy, or the collision term of a gas.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR, vector
from sage.modules.free_module_element import FreeModuleElement

from ....core import Tags
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw
from ....core.errors import ValidationError
from ....core.types import Role

Setting = Callable[[SimpleNamespace], object] | float


class RelaxationInteraction(Interaction):
    """An interaction that relaxes a state of a target towards a goal.

    The state relaxes over a relaxation time, with an optional noise.

    The rate is `(goal(ns) - x) / time(ns)` of a state `x` of a target. With a constant goal and time and an additive
    noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx = (goal - x) / time dt + sigma dW`,
    whose stationary variance is `sigma**2 time / 2`. A goal, a time, or a noise is a function of the namespace of the
    interaction, which reads the target as `ns.target`, the time as `ns.t`, and the entries of `params` by name, or a
    number, which the laws read as a parameter of the interaction, so `set_params` and sweeps reach it. A goal that is
    a number applies to every component of a vector state. A state named with primes, such as `"x'"`, relaxes the
    derivative of the state, such as the speed of a car. A subclass derives the goal, the time, or the noise from its
    own parameters by overriding `_get_goal`, `_get_time`, or `_get_noise`. It is the leak of a membrane, the speed
    adaptation of a driver, the partial adjustment of an investment, Newton cooling, or the collision term of a gas.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state relaxes.

        state:
            The name of the state of the target that relaxes, with one prime per derivative, such as `"x'"`.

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
            The state is not a name, or a goal, a time, or a noise is neither callable nor a number.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.dynamics import RelaxationInteraction
        >>> relaxation = RelaxationInteraction('relaxation', target='stock', goal=10.0, time=0.5)
        >>> system = System(
        ...     elements=[Element('stock', values={'x': 0.0})], interactions=[relaxation], until=5.0, dt=0.01
        ... ).prepare()
        >>> round(float(system.simulate().get_values('stock.x')[-1]), 3)
        10.0
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        goal: Setting = 0.0,
        time: Setting = 1.0,
        noise: Setting | None = None,
        params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, params=params)
        self.target = target
        self.state = state
        self.goal = goal
        self.time = time
        self.noise = noise

    def _get_tags(self) -> Tags:
        """Return the tags of the rate, with a noise when the interaction has one.

        It has one when the noise is given or a subclass writes `_get_noise`.
        """
        noisy = self.noise is not None or type(self)._get_noise is not RelaxationInteraction._get_noise
        return self._get_variant_tags((RateLaw, NoiseLaw) if noisy else (RateLaw,))

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, or a goal, a time, or a noise is neither callable nor a number.
        """
        super()._check()
        if not isinstance(self.state, str) or not self.state.rstrip("'").isidentifier():
            error_msg = f'The state of {self.label!r} is {self.state!r}. Give the name of a state of the target.'
            raise ValidationError(error_msg)
        for name, value in (('goal', self.goal), ('time', self.time), ('noise', self.noise)):
            if not (callable(value) or isinstance(value, int | float) or (name == 'noise' and value is None)):
                error_msg = f'The {name} of {self.label!r} is {value!r}. Give a function of the namespace or a number.'
                raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation `(goal - x) / time` of the state of the target and its noise.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        position = getattr(s.target, self.state.rstrip("'"))
        order = len(self.state) - len(self.state.rstrip("'"))
        value = position.diff(t, order) if order else position
        goal = self._broadcast(self._get_goal(s), value)
        laws: list[BaseLaw] = [RateLaw(value.diff(t), (goal - value) / self._get_time(s))]
        noise = self._get_noise(s)
        if noise is not None:
            laws.append(NoiseLaw(position.diff(t, order + 1), noise))
        self.laws_ = laws

    def _evaluate(self, name: str, value: object, context: SimpleNamespace) -> object:
        """Return the value of a function, or the parameter symbol `name` of a number."""
        return value(context) if callable(value) else getattr(context, name)

    def _get_goal(self, context: SimpleNamespace) -> object:
        """Return the goal, which a subclass derives from its parameters."""
        return self._evaluate('goal', self.goal, context)

    def _get_time(self, context: SimpleNamespace) -> object:
        """Return the relaxation time, which a subclass derives from its parameters."""
        return self._evaluate('time', self.time, context)

    def _get_noise(self, context: SimpleNamespace) -> object:
        """Return the amplitude of the noise, or `None`, which a subclass derives."""
        return None if self.noise is None else self._evaluate('noise', self.noise, context)

    @staticmethod
    def _broadcast(value: object, state: object) -> object:
        """Return a value with one component per component of a vector state."""
        if isinstance(value, list | tuple):
            return vector(SR, value)
        if isinstance(state, FreeModuleElement) and not isinstance(value, FreeModuleElement):
            return vector(SR, [value] * len(state))
        return value
