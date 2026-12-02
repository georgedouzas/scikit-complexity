"""Innovation systems: the diffusion of a new product.

The product diffuses through innovators and imitators.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import StockFlowSystem
from ...general.dynamics.types import FlowTable


class BassDiffusionSystem(StockFlowSystem):
    """The Bass diffusion system, people who adopt a new product.

    They adopt through advertising and word of mouth. A market of `N` people splits into potential adopters `P` and
    adopters `A`. Potential adopters adopt at the rate `(p + q A / N) P`, where the coefficient of innovation `p`
    captures adoption from external influence, such as advertising, and the coefficient of imitation `q` adoption from
    contact with adopters. People are conserved, so the adoption is a flow from `P` to `A`. With `q > p` the adoption
    rate rises to a peak at the time `log(q / p) / (p + q)` and the adopters follow an S-shaped curve. Starting without
    adopters, the closed form is `A(t) = N (1 - exp(-(p + q) t)) / (1 + (q / p) exp(-(p + q) t))`. The defaults are the
    mean coefficients that Sultan, Farley and Lehmann (1990) estimated over many products, with time in years.

    The system has the potential adopters `market.P`, the adopters `market.A`, and the adoption flow `market.adoption`
    in people per year, over years.

    Args:
        market:
            The market potential `N`, the number of people who eventually adopt.

        adopters:
            The initial adopters, a part of the market.

        p:
            The coefficient of innovation, per year.

        q:
            The coefficient of imitation, per year.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Bass 1969

    Examples:
        >>> from skcomplex.systems.economics.innovation import BassDiffusionSystem
        >>> BassDiffusionSystem(market=500.0, adopters=10.0).prepare().system_.elements[0].values['P']
        490.0
    """

    _topics = ('diffusion', 'marketing', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        market: float = 1000.0,
        adopters: float = 0.0,
        p: float = 0.03,
        q: float = 0.38,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 20.0,
        dt: float | None = 0.25,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label=label, solver=solver, backend=backend)
        self.random_state = random_state
        self.until = until
        self.dt = dt
        self.observables = observables
        self.invariants = invariants
        self.market = market
        self.adopters = adopters
        self.p = p
        self.q = q

    @staticmethod
    def _get_adoption(s: SimpleNamespace) -> Expression:
        """Return the adoption rate `(p + q A / (P + A)) P` of the market.

        A flow moves people within the market.
        """
        market = s.target
        return (market.p + market.q * market.A / (market.P + market.A)) * market.P

    def _get_element_label(self) -> str:
        """Return the label of the element that holds the stocks."""
        return 'market'

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'P': self.market - self.adopters,
            'A': self.adopters,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stocks and parameters that have them, by name."""
        return {
            'P': RealSet.closed_open(0, oo),
            'A': RealSet.closed_open(0, oo),
            'p': RealSet.closed_open(0, oo),
            'q': RealSet.closed_open(0, oo),
        }

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'P': 'people',
            'A': 'people',
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'p': self.p,
            'q': self.q,
        }

    def _get_flows(self) -> FlowTable:
        """Return the flows between the stocks."""
        return {
            'adoption': ('P', 'A', self._get_adoption),
        }
