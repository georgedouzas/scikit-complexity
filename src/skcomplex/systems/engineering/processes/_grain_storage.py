"""Grain storage: a retail grain store whose stock oscillates.

Its orders through a supply line make the stock oscillate.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.types import Observable
from ...general.dynamics import StockFlowSystem
from ...general.dynamics.types import FlowTable


class GrainStorageSystem(StockFlowSystem):
    """A retail grain store, whose stock oscillates.

    Its orders through a supply line make the stock oscillate. The grain stock gains the receiving rate
    `on_order / receiving_delay` and loses the release rate `release_fraction stock`, and the grain on order gains the
    procurement rate `(desired_stock - stock) / adjustment_delay` and loses the receiving rate. The orders ignore the
    grain already on order, so the supply line overshoots and the stock, the receiving rate, and the procurement
    oscillate in weeks before they settle, with the stock below the desired one at
    `desired_stock / (1 + release_fraction adjustment_delay)`, 5333 tonnes for the defaults, where the release balances
    the receiving. The defaults are those of the grain storage example of Bala, Arshad and Noh (2017), in tonnes and
    weeks.

    The system has the stocks `store.stock` and `store.on_order` in tonnes, and the flows `store.procurement`,
    `store.receiving`, and `store.release` in tonnes per week, over weeks.

    `simulate()` runs to time 100 in frames 0.25 apart by default.

    Args:
        stock:
            The initial grain stock.

        on_order:
            The initial grain on order.

        desired_stock:
            The desired grain stock.

        release_fraction:
            The fraction of the stock released per week.

        receiving_delay:
            The average time for grain on order to arrive, in weeks.

        adjustment_delay:
            The time to close the gap between the desired and the current stock, in weeks.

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
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bala et al. 2017

    Examples:
        >>> from skcomplex.systems.engineering.processes import GrainStorageSystem
        >>> GrainStorageSystem(receiving_delay=5.0).prepare().system_.get_params()['flows__receiving_delay']
        5.0
    """

    _horizon = np.arange(401) * 0.25

    _topics = ('agriculture', 'storage', 'stocks and flows', 'system dynamics', 'oscillation', 'ode')

    def __init__(
        self,
        *,
        stock: float = 1000.0,
        on_order: float = 10000.0,
        desired_stock: float = 6000.0,
        release_fraction: float = 0.025,
        receiving_delay: float = 10.0,
        adjustment_delay: float = 5.0,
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
        super().__init__(
            element='store',
            label=label,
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
        self.stock = stock
        self.on_order = on_order
        self.desired_stock = desired_stock
        self.release_fraction = release_fraction
        self.receiving_delay = receiving_delay
        self.adjustment_delay = adjustment_delay

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'stock': self.stock,
            'on_order': self.on_order,
        }

    def _check(self) -> None:
        """Raise an error for a negative stock or fraction, or a delay that is not positive.

        Raises:
            ValidationError:
                The desired stock or the release fraction is negative, or a delay is not positive, named in the
                message.
        """
        super()._check()
        for name, value in (('desired_stock', self.desired_stock), ('release_fraction', self.release_fraction)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('receiving_delay', self.receiving_delay), ('adjustment_delay', self.adjustment_delay)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'stock': 'grain',
            'on_order': 'grain',
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'desired_stock': self.desired_stock,
            'release_fraction': self.release_fraction,
            'receiving_delay': self.receiving_delay,
            'adjustment_delay': self.adjustment_delay,
        }

    def _get_flows(self) -> FlowTable:
        """Return the procurement, receiving, and release flows of grain."""
        return {
            'procurement': (
                None,
                'on_order',
                lambda s: (s.desired_stock - s.target.stock) / s.adjustment_delay,
            ),
            'receiving': ('on_order', 'stock', lambda s: s.target.on_order / s.receiving_delay),
            'release': ('stock', None, lambda s: s.target.stock * s.release_fraction),
        }
