"""Define the system of stocks that change only through named flows."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ._annotated_element import AnnotatedElement
from ._flow import FlowInteraction
from .types import FlowTable

FLOWS = 'flows'


class StockFlowSystem(BaseSystem):
    """A system of stocks that change only through named flows between them.

    The stocks are the values of one element, and the parameters belong to the one `FlowInteraction` of the flows,
    labelled `flows`, as scikit-learn keeps the data apart from the parameters of an estimator. Every flow leaves a
    stock, or comes from outside the system, and enters a stock, or leaves the system, at a rate that is a function of
    a namespace whose `target` holds the stocks, whose `t` holds the time, and which holds every parameter by name. A
    flow is the rate law `RateLaw({leaves: -1, enters: +1}, f, label=flow)`, so the trajectory reports it as
    `<element>.<flow>`, and a flow between two stocks keeps their total.

    A subclass returns the stocks, flows, and parameters from the hooks `_get_stocks`, `_get_flows`, and
    `_get_parameters`, the allowed values and quantities of its stocks from `_get_allowed` and `_get_quantities`, and
    the label of the element from `_get_element_label`.

    Unlike `DynamicalSystem`, which writes a rate per state, it writes flows between stocks with a
    `FlowInteraction`, so what leaves one stock enters another. Choose it when a model is drawn as stocks and flows,
    as in system dynamics.

    It appears in many fields. A bathtub fills and drains in engineering, nations build arms in the arms race of
    Richardson, and the models of system dynamics of Forrester follow stocks of people, capital, and goods.

    Attributes:
        system_:
            The `System` of the element and its flows built from the parameters at the last `prepare`.

    Examples:
        A bathtub whose faucet fills it as fast as its drain empties it:

        >>> import numpy as np
        >>> from skcomplex.systems.general.dynamics import StockFlowSystem
        >>> tub = StockFlowSystem(
        ...     stocks={'water': 50.0},
        ...     flows={
        ...         'faucet': (None, 'water', lambda s: s.inflow),
        ...         'drain': ('water', None, lambda s: s.outflow),
        ...     },
        ...     parameters={'inflow': 5.0, 'outflow': 5.0},
        ...     element='tub',
        ... )
        >>> trajectory = tub.prepare().simulate(horizon=np.arange(3) * 5.0)
        >>> trajectory.get_values('tub.water').tolist(), trajectory.get_values('tub.faucet').tolist()
        ([50.0, 50.0, 50.0], [5.0, 5.0, 5.0])

        The arms race of two nations, each arming faster the more the other holds:

        >>> race = StockFlowSystem(
        ...     stocks={'a': 1.0, 'b': 1.0},
        ...     flows={
        ...         'arming_a': (None, 'a', lambda s: s.k * s.target.b),
        ...         'arming_b': (None, 'b', lambda s: s.k * s.target.a),
        ...     },
        ...     parameters={'k': 0.1},
        ...     element='nations',
        ... )
        >>> trajectory = race.prepare().simulate(horizon=np.arange(2) * 10.0)
        >>> round(float(trajectory.get_values('nations.a')[-1]), 3)
        2.718
    """

    def __init__(
        self,
        *,
        stocks: Mapping[str, float] | None = None,
        flows: FlowTable | None = None,
        parameters: Mapping[str, object] | None = None,
        allowed: Mapping[str, object] | None = None,
        quantities: Mapping[str, str] | None = None,
        element: str = 'stocks',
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
        """Store the stocks, the flows, the parameters, and the labels.

        Args:
            stocks:
                The initial value of every stock, by name, or `None` for no stocks.

            flows:
                The stock it leaves, or `None` for a flow from outside the system, the stock it enters, or `None` for a
                flow out of the system, and the rate of every flow, by name, or `None` for no flows.

            parameters:
                The value of every model parameter by name, or `None`. The interaction of the flows holds them, as
                `flows__<name>`, and the rates read them as `s.<name>`.

            allowed:
                The allowed values of some stocks by name, a `RealSet` such as `RealSet.closed_open(0, oo)` for a stock
                that cannot go negative, or `None` for none. A stock outside them is rejected.

            quantities:
                The quantity some stocks hold by name, such as `{'water': 'water'}`, which the conservation monitor
                follows, or `None` for none.

            element:
                The label of the element that holds the stocks.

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
        self.stocks = stocks
        self.flows = flows
        self.parameters = parameters
        self.allowed = allowed
        self.quantities = quantities
        self.element = element

    def _get_stocks(self) -> Mapping[str, object]:
        """Return the initial value of every stock by name.

        A subclass with parameters of its own returns it.
        """
        return self.stocks or {}

    def _get_flows(self) -> FlowTable:
        """Return the stock each flow leaves, the stock it enters, and its rate, by name.

        A subclass returns them.
        """
        return self.flows or {}

    def _get_parameters(self) -> Mapping[str, object]:
        """Return the value of every parameter by name.

        A subclass with parameters of its own returns them.
        """
        return self.parameters or {}

    def _get_allowed(self) -> Mapping[str, object]:
        """Return the allowed values of the stocks that have them, by name.

        A subclass whose stocks cannot take every value returns them, such as a stock that cannot go negative.
        """
        return self.allowed or {}

    def _get_quantities(self) -> Mapping[str, str]:
        """Return the quantity of the stocks that hold one, by name.

        A subclass whose stocks hold a conserved quantity returns them.
        """
        return self.quantities or {}

    def _get_element_label(self) -> str:
        """Return the label of the element that holds the stocks.

        A subclass returns the label of its model.
        """
        return self.element

    def _get_solver(self) -> BaseSolver | str:
        """Return the tuned solver, or `'auto'` for the one the problem chooses.

        A subclass whose flows need a solver of their own returns it. A `solver` given to the system replaces it.
        """
        return 'auto'

    def _check_flows(self) -> None:
        """Raise an error for a flow of an unknown stock or a flow between no stocks.

        Raises:
            ValidationError:
                A flow names a stock the system does not declare, or neither leaves nor enters a stock.
        """
        stocks = list(self._get_stocks())
        for name, (leaves, enters, _) in self._get_flows().items():
            if not isinstance(leaves, str) and not isinstance(enters, str):
                error_msg = f'The flow {name!r} of {type(self).__name__} neither leaves nor enters a stock.'
                raise ValidationError(error_msg)
            unknown = [stock for stock in (leaves, enters) if isinstance(stock, str) and stock not in stocks]
            if unknown:
                error_msg = (
                    f'The flow {name!r} of {type(self).__name__} names the stock {unknown[0]!r}, which it does not '
                    f'declare. The declared stocks are {stocks}.'
                )
                raise ValidationError(error_msg)

    def _get_flow_interaction(self) -> FlowInteraction:
        """Return the interaction of the flows, which holds the model parameters they read.

        It is labelled `flows`, so a model parameter is listed as `flows__<name>` and compiled as `flows.<name>`, once.
        """
        return FlowInteraction(
            FLOWS,
            target=self._get_element_label(),
            flows=dict(self._get_flows()),
            params=dict(self._get_parameters()) or None,
        )

    def _build_system(self) -> System:
        """Check the flows and return the stocks and their flows."""
        self._check_flows()
        element = AnnotatedElement(
            self._get_element_label(),
            values=dict(self._get_stocks()),
            allowed=self._get_allowed(),
            quantities=self._get_quantities(),
        )
        return System(
            self.label,
            elements=[element],
            interactions=[self._get_flow_interaction()],
            solver=self._get_solver(),
        )
