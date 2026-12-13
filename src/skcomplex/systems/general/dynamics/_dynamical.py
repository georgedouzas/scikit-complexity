"""Define the system of states and the equations that evolve them."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
from collections.abc import Mapping, Sequence

import numpy as np

from ....core.components.elements import BaseElement
from ....core.components.interactions import BaseInteraction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ._annotated_element import AnnotatedElement
from ._equation import EquationInteraction
from .types import Equations, Noises

TIMES = ('continuous', 'discrete')
PRIME = "'"
EQUATIONS = 'equations'
STARTING = re.compile(r"(?P<name>\w+)('+|\[-\d+\])")


class DynamicalSystem(BaseSystem):
    """A system of states and the equations that evolve them, as rates or as maps.

    The states are the values of one element, and the parameters of the model belong to the one `EquationInteraction` of
    the equations, labelled `equations`, as scikit-learn keeps the data apart from the parameters of an estimator. In
    continuous time the equation of a state is its rate, or the rate of its derivative when the state is named with
    primes, such as `"x''"` for an acceleration, and it may carry a noise amplitude in the Itô or Stratonovich
    convention. In discrete time it is the next value of the state, and every map reads the states at the start of the
    step. An equation is a function of a namespace whose `target` holds the states as functions of the time `t`, and
    which holds the time and every parameter by name, such as `lambda s: -s.k * s.target.x`. A derivative or a past
    value starts from the value named with primes or a past index among the states, such as `{'y': 1.0, 'y[-1]': 1.0}`.

    A subclass takes the parameters of its model under its own names and returns the states, equations, parameters, and
    noises from `_get_states`, `_get_equations`, `_get_parameters`, and `_get_noises`, the allowed values and
    quantities of its states from `_get_allowed` and `_get_quantities`, the time from `_get_time`, and the label of the
    element from `_get_element_label`.

    Unlike `System`, which takes any components, it is written with one element and one `EquationInteraction`.
    Choose it when a model is a set of equations, one per state.

    It appears in many fields. The Lorenz flow of mathematics, the populations of Wilson and Cowan in neuroscience, the
    Hénon map, and the multiplier and accelerator model of economics are dynamical systems.

    Attributes:
        system_:
            The `System` of the element and its equations built from the parameters at the last `prepare`.

    See Also:
        StockFlowSystem: Stocks that change only through named flows between them.

    Examples:
        The excitatory and inhibitory populations of Wilson and Cowan, which settle at a rest point:

        >>> import numpy as np
        >>> from sage.all__sagemath_symbolics import exp
        >>> from skcomplex.systems.general.dynamics import DynamicalSystem
        >>> def response(u):
        ...     return 1 / (1 + exp(-u))
        >>> populations = DynamicalSystem(
        ...     states={'e': 0.1, 'i': 0.05},
        ...     equations={
        ...         'e': lambda s: -s.target.e + response(s.c_ee * s.target.e - s.c_ei * s.target.i),
        ...         'i': lambda s: -s.target.i + response(s.c_ie * s.target.e - s.c_ii * s.target.i),
        ...     },
        ...     parameters={'c_ee': 2.0, 'c_ei': 3.0, 'c_ie': 2.0, 'c_ii': 1.0},
        ...     element='populations',
        ... )
        >>> trajectory = populations.prepare().simulate(horizon=np.arange(51.0))
        >>> e, i = (float(trajectory.get_values(f'populations.{name}')[-1]) for name in 'ei')
        >>> abs(e - float(response(2.0 * e - 3.0 * i))) < 1e-6
        True

        The multiplier-accelerator of Samuelson, whose income `y` of a period depends on the two before it:

        >>> economy = DynamicalSystem(
        ...     states={'y': 1.0, 'previous': 1.0},
        ...     equations={
        ...         'y': lambda s: s.g + s.c * (1 + s.v) * s.target.y - s.c * s.v
        ...         * s.target.previous,
        ...         'previous': lambda s: s.target.y,
        ...     },
        ...     parameters={'g': 1.0, 'c': 0.5, 'v': 0.5},
        ...     time='discrete',
        ...     element='economy',
        ... )
        >>> economy.prepare().simulate(horizon=3).get_values('economy.y').tolist()
        [1.0, 1.5, 1.875, 2.03125]
    """

    def __init__(
        self,
        *,
        states: Mapping[str, object] | None = None,
        equations: Equations | None = None,
        parameters: Mapping[str, object] | None = None,
        noises: Noises | None = None,
        allowed: Mapping[str, object] | None = None,
        quantities: Mapping[str, str] | None = None,
        time: str = 'continuous',
        convention: str = 'ito',
        element: str = 'state',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        """Store the states, equations, parameters, noises, time, labels, and settings.

        Args:
            states:
                The initial value of every state, by name, or `None` for no states.

            equations:
                The rate or the next value of every state, by name, as a function of the namespace, or `None`.

            parameters:
                The value of every model parameter by name, or `None`. The interaction of the equations holds them, as
                `equations__<name>`, and its functions read them as `s.<name>`.

            noises:
                The noise amplitude of every state that has one, by name, as a function of the namespace or a
                number, or `None` for none. Only continuous time takes noise.

            allowed:
                The allowed values of some states by name, a `RealSet` such as `RealSet.closed_open(0, oo)` or a set
                such as `{'S', 'I', 'R'}`, or `None` for none. A state outside them is rejected.

            quantities:
                The quantity some states hold by name, such as `{'n': 'people'}`, which the conservation monitor
                follows, or `None` for none.

            time:
                The time of the equations, `'continuous'` for rates or `'discrete'` for maps.

            convention:
                The stochastic calculus of the noises, `'ito'` or `'stratonovich'`.

            element:
                The label of the element that holds the states.

            label:
                The label of the system, which names it when it is nested in another one.

            random_state:
                The seed or the generator of the random numbers, or `None` for fresh entropy.

            observables:
                The observables recorded at every frame.

            invariants:
                The tolerance of each observable that must stay constant, or `None` for none.

            bindings:
                The system variable and the role of data variables, by the name of the data variable, or `None` to bind
                every data variable to the system variable of its name.

            learning:
                What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

            learning_params:
                The settings of the learning option, or `None` for its defaults.

            solver:
                The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
                `'runge_kutta'`, or a solver.

            solver_params:
                The arguments of the solver a name gives, or `None` for its defaults.

            backend:
                The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name
                of a backend, such as `'numba'`, or a backend.

            backend_params:
                The arguments of the backend a name gives, or `None` for its defaults.
        """
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.states = states
        self.equations = equations
        self.parameters = parameters
        self.noises = noises
        self.allowed = allowed
        self.quantities = quantities
        self.time = time
        self.convention = convention
        self.element = element

    def _get_states(self) -> Mapping[str, object]:
        """Return the initial value of every state by name.

        A subclass with parameters of its own returns it.
        """
        return self.states or {}

    def _get_equations(self) -> Equations:
        """Return the rate or the next value of every state by name.

        A subclass returns them.
        """
        return self.equations or {}

    def _get_parameters(self) -> Mapping[str, object]:
        """Return the value of every parameter by name.

        A subclass with parameters of its own returns them.
        """
        return self.parameters or {}

    def _get_noises(self) -> Noises:
        """Return the noise amplitude of every state that has one.

        A subclass with a noise returns it.
        """
        return self.noises or {}

    def _get_allowed(self) -> Mapping[str, object]:
        """Return the allowed values of the states that have them, by name.

        A subclass whose states cannot take every value returns them, such as a stock that cannot go negative.
        """
        return self.allowed or {}

    def _get_quantities(self) -> Mapping[str, str]:
        """Return the quantity of the states that hold one, by name.

        A subclass whose states hold a conserved quantity returns them.
        """
        return self.quantities or {}

    def _get_time(self) -> str:
        """Return the time of the equations, `'continuous'` or `'discrete'`.

        A subclass of maps returns `'discrete'`.
        """
        return self.time

    def _get_element_label(self) -> str:
        """Return the label of the element that holds the states.

        A subclass returns the label of its model.
        """
        return self.element

    def _get_solver(self) -> BaseSolver | str:
        """Return the tuned solver, or `'auto'` for the one the problem chooses.

        A subclass whose equations need a solver of their own returns it. A `solver` given to the system replaces it.
        """
        return 'auto'

    def _get_state_names(self) -> list[str]:
        """Return the names of the states, without starting derivatives and past values."""
        return [name for name in self._get_states() if STARTING.fullmatch(name) is None]

    def _check_equations(self) -> None:
        """Raise an error for an unknown time, an unknown state, or noise in discrete time.

        Raises:
            ValidationError:
                The time is unknown, an equation or a noise names a state the system does not declare, or a noise is
                given in discrete time.
        """
        time = self._get_time()
        if time not in TIMES:
            error_msg = f'Unknown time {time!r}. Use one of {", ".join(TIMES)}.'
            raise ValidationError(error_msg)
        states = self._get_state_names()
        noises = self._get_noises()
        for kind, names in (('equation', self._get_equations()), ('noise', noises)):
            unknown = [name for name in names if name.rstrip(PRIME) not in states]
            if unknown:
                error_msg = (
                    f'{type(self).__name__} has a {kind} for the state {unknown[0]!r}, which it does not declare. '
                    f'The declared states are {states}.'
                )
                raise ValidationError(error_msg)
        if noises and time == 'discrete':
            error_msg = (
                f'{type(self).__name__} has noise amplitudes in discrete time. Noise amplitudes need continuous time.'
            )
            raise ValidationError(error_msg)

    def _get_rates(self) -> Equations:
        """Return the rate or the next value of every state by name, with every term.

        They are the equations here. The subclasses that place the states add their couplings or their diffusion.
        """
        return self._get_equations()

    def _get_equation_interactions(self) -> list[BaseInteraction]:
        """Return the interactions a subclass writes in place of equations.

        There are none here. A subclass whose kinetics are reactions returns them, each with the rates it reads.
        """
        return []

    def _get_element(self) -> BaseElement:
        """Return the element that holds the states.

        It is one element here, and a field on the sites of a space or a node of a graph in the subclasses that place
        the states.
        """
        return AnnotatedElement(
            self._get_element_label(),
            values=dict(self._get_states()),
            allowed=self._get_allowed(),
            quantities=self._get_quantities(),
        )

    def _get_interactions(self) -> list[BaseInteraction]:
        """Return the kinetics a subclass writes and the interaction of the equations.

        The interaction of the equations is labelled `equations` and holds the model parameters its functions read, so a
        model parameter is listed once, as `equations__<name>`, and compiled once, as `equations.<name>`.
        """
        equations = EquationInteraction(
            EQUATIONS,
            target=self._get_element_label(),
            equations=dict(self._get_rates()),
            noises=dict(self._get_noises()),
            convention=self.convention,
            time=self._get_time(),
            params=dict(self._get_parameters()) or None,
        )
        return [*self._get_equation_interactions(), equations]

    def _build_system(self) -> System:
        """Check the equations and return the element and its equations."""
        self._check_equations()
        return System(
            self.label,
            elements=[self._get_element()],
            interactions=self._get_interactions(),
            solver=self._get_solver(),
        )
