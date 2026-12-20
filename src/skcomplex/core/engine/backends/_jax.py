"""Define the backend that writes functions JAX compiles and differentiates."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from types import ModuleType

from ..._tags import BackendTags, Tags
from ...enums import FormKind
from ...errors import BackendError, ValidationError
from ...extras import load_extra
from ...types import Array
from ..problems._draw_kernel import DrawKernel
from ..problems._lowered_kernels import LoweredKernels
from ._base import BaseBackend, _LoweredFunctions

FORMS = (FormKind.ODE, FormKind.DISCRETE)


class JaxBackend(BaseBackend):
    """A backend that writes discrete maps and differential equations as JAX functions.

    It writes the rate function `f(t, x, p)` of `x' = f(t, x, p)`, or the next state of a map, as a function that
    returns new arrays, so JAX can compile it, run it on a GPU, and take its gradient, as in
    `System(..., backend=JaxBackend())`. The functions in `functions_` take and return NumPy arrays in double
    precision, and `traced_` is the pure JAX function. Rule, noise, and jump laws, sums over neighbourhoods, and laws
    given as Python functions have no JAX form. The rates of an epidemic are fitted by gradients, a neural
    differential equation is trained, and the parameters of a circuit are tuned.

    Read more in the user guide, under Backends.

    Attributes:
        functions_:
            The forward functions of the form of the kernels of the last run, on NumPy arrays.

        traced_:
            The pure JAX function `f(t, x, p)` of the form of the kernels of the last run, the drift of ordinary
            differential equations or the update of a discrete map.

    See Also:
        NumpyBackend: Writes the functions with NumPy, the default.
        NumbaBackend: Compiles the functions to machine code.

    Examples:
        >>> from skcomplex.core.engine.backends import JaxBackend
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> system.set_params(backend=JaxBackend()).prepare().simulate(horizon=1.0).problem.backend
        'jax'
    """

    traced_: Callable[..., object]

    @staticmethod
    def _load_kernels() -> ModuleType:
        """Return the module of the pure JAX functions, which imports JAX."""
        return load_extra('skcomplex.core.engine.backends._jax_kernels', 'learning', 'JaxBackend')

    @staticmethod
    def advance(
        function: Callable[..., object],
        t: object,
        t1: object,
        x: object,
        p: object,
        *,
        form: FormKind | str,
        throw: bool = True,
    ) -> object:
        """Return the state after one step of a pure function, traced by JAX.

        A discrete map applies its update once, and ordinary differential equations are solved from `t` to `t1` by
        `diffrax.diffeqsolve` with `Tsit5`, a PID step size controller, and recursive checkpointing, so gradients flow
        through the step.

        Args:
            function:
                The pure function `f(t, x, p)`, the update of a map or the drift of ordinary differential equations.

            t:
                The time of the state.

            t1:
                The time after the step.

            x:
                The state.

            p:
                The parameter vector.

            form:
                The form of the function, a discrete map or ordinary differential equations.

            throw:
                Whether a solve that fails, such as one that reaches its largest number of steps, raises an error, or
                else returns states that are not finite, as samplers that reject such proposals need.

        Returns:
            state:
                The state at `t1`.
        """
        return JaxBackend._load_kernels()._JaxKernels.advance(function, t, t1, x, p, form=form, throw=throw)

    @staticmethod
    def unroll(
        function: Callable[..., object],
        form: FormKind | str,
        times: Array,
        *,
        throw: bool = True,
        draws: DrawKernel | None = None,
    ) -> Callable[..., object]:
        """Return the pure function that maps an initial state and parameters to states.

        The states are those at the given times.

        A discrete map is unrolled over every whole step up to the last time with `jax.lax.scan`, and ordinary
        differential equations over the intervals between the times, each solved by `advance`. A map that draws takes
        a JAX key, splits one key per step, and writes the uniform and normal values of the step after the parameters,
        where the draw kernel writes them in NumPy runs, so the run is a pure function of the key.

        Args:
            function:
                The pure function `f(t, x, p)`, the update of a map or the drift of ordinary differential equations.

            form:
                The form of the function, a discrete map or ordinary differential equations.

            times:
                The increasing times, at least 0, whole numbers for a map.

            throw:
                Whether a failed solve raises an error, or else gives states that are not finite.

            draws:
                The draw kernel of a map that draws, or `None`.

        Returns:
            run:
                The function `run(x0, p, key=None)` that returns one row of states per time, which needs a key when the
                map draws.

        Raises:
            BackendError:
                The draws hold draws from `scipy.stats` distributions or random orders, which have no JAX form, or
                ordinary differential equations draw.

        Examples:
            >>> import jax.numpy as jnp
            >>> import numpy as np
            >>> from skcomplex.core.engine.backends import JaxBackend
            >>> from skcomplex.core.enums import FormKind
            >>> run = JaxBackend.unroll(lambda t, x, p: p * x, FormKind.DISCRETE, np.array([0.0, 2.0]))
            >>> np.asarray(run(jnp.array([1.0]), 3.0)).ravel().tolist()
            [1.0, 9.0]
        """
        return JaxBackend._load_kernels()._JaxKernels.unroll(function, form, times, throw=throw, draws=draws)

    def _get_tags(self) -> Tags:
        """Return the tags of what the backend runs and can do."""
        return Tags(
            'backend',
            backend_tags=BackendTags(
                time=frozenset({'continuous', 'discrete'}),
                space=frozenset({'none'}),
                law_forms=frozenset({'constraint', 'map', 'rate'}),
                orders=frozenset({'integer'}),
                differentiable=True,
            ),
            extras=frozenset({'learning'}),
        )

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the backend that problems record."""
        return 'jax'

    def _apply(self, inputs: LoweredKernels | None) -> None:
        """Set the pure functions of the form of the kernels and their forward functions.

        The forward functions run on NumPy arrays.

        Args:
            inputs:
                The kernels of a problem.

        Raises:
            ValidationError:
                No kernels are passed.

            BackendError:
                The form is neither a discrete map nor ordinary differential equations, or a law has no JAX form.
        """
        if inputs is None:
            error_msg = f'{type(self).__name__} runs on the kernels of a problem. Pass a `LoweredKernels` to `apply`.'
            raise ValidationError(error_msg)
        form, kernels = inputs.form, inputs.kernels
        if form not in FORMS:
            error_msg = f'The JAX backend writes discrete maps and ordinary differential equations, not {form}.'
            raise BackendError(error_msg)
        kernels_of = self._load_kernels()._JaxKernels
        self.traced_ = kernels_of.get_traced(form, kernels, inputs.size, inputs.reductions)
        forward = kernels_of.get_forward(self.traced_)
        drift = form == FormKind.ODE
        self.functions_ = _LoweredFunctions(drift=forward) if drift else _LoweredFunctions(update=forward)
