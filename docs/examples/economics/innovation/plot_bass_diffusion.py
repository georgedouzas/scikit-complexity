"""
# Bass diffusion

A new product spreads through a market of 1000 people. Potential adopters adopt through advertising, at the rate of
innovation `p`, and through word of mouth, at the rate of imitation `q` times the share of adopters. The adopters
follow an S-shaped curve and the adoption rate rises to a peak before the market saturates.
"""

# %%
# The market starts without adopters, with the mean coefficients `p = 0.03` and `q = 0.38` per year, and evolves for
# 20 years. The blueprint shows the potential adopters falling as the adopters rise along an S-curve.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.dynamics import StockFlowSystem
from shared.general.dynamics.types import FlowTable
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable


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

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Bass 1969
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
            element='market',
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
        self.market = market
        self.adopters = adopters
        self.p = p
        self.q = q

    @staticmethod
    def _get_adoption(s: SimpleNamespace) -> Expression:
        """Return the adoption rate `(p + q A / (P + A)) P` of the market.

        A flow moves people within the market.
        """
        potential, adopters = s.get_value('market.P'), s.get_value('market.A')
        return (s.get_value('p') + s.get_value('q') * adopters / (potential + adopters)) * potential

    def _check(self) -> None:
        """Raise an error for a negative coefficient of innovation or imitation.

        Raises:
            ValidationError:
                The coefficient `p` or `q` is negative, named in the message.
        """
        super()._check()
        for name, value in (('p', self.p), ('q', self.q)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'P': self.market - self.adopters,
            'A': self.adopters,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stocks, by name."""
        return {
            'P': RealSet.closed_open(0, oo),
            'A': RealSet.closed_open(0, oo),
        }

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'P': 'people',
            'A': 'people',
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'p': self.p,
            'q': self.q,
        }

    def _get_flows(self) -> FlowTable:
        """Return the flows between the stocks."""
        return {
            'adoption': ('P', 'A', self._get_adoption),
        }


SYSTEM = 'bass_diffusion'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/',
        contents=['/market/P', '/market/A'],
        name='potential adopters P and adopters A',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = BassDiffusionSystem().prepare().simulate(horizon=np.arange(81) * 0.25, observers=[observer])

# %%
# The closed-form Bass curve
# --------------------------
# Without initial adopters the adopters are `A(t) = N (1 - exp(-(p + q) t)) / (1 + (q / p) exp(-(p + q) t))`, and the
# adoption peaks at `log(q / p) / (p + q)`, about 6.2 years.

p, q, market = 0.03, 0.38, 1000.0
times = np.asarray(trajectory.times)
decay = np.exp(-(p + q) * times)
fig, (adopters, adoption) = plt.subplots(1, 2, figsize=(10, 4))
adopters.plot(times, trajectory.get_values('market.A'), label='simulation')
adopters.plot(times, market * (1 - decay) / (1 + q / p * decay), '--', color='black', label='closed form')
adopters.set_xlabel('years')
adopters.set_ylabel('adopters')
adopters.set_title('The S-shaped diffusion')
adopters.legend()
adoption.plot(times, trajectory.get_values('market.adoption'))
adoption.axvline(np.log(q / p) / (p + q), color='grey', linestyle=':', label='peak time')
adoption.set_xlabel('years')
adoption.set_ylabel('adopters per year')
adoption.set_title('The adoption flow')
adoption.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and the adopters follow the closed-form Bass curve in a conserved market,
# with the adoption peaking at `ln(q / p) / (p + q)`.

check_system(BassDiffusionSystem())

p, q, market = 0.03, 0.38, 1000.0
composite = BassDiffusionSystem(market=market, p=p, q=q).prepare().system_
monitored = composite.prepare().simulate(np.minimum(np.arange(81) * 0.25, 20), observers=[ConservationObserver()])
times = np.asarray(monitored.times)
decay = np.exp(-(p + q) * times)
expected = market * (1 - decay) / (1 + q / p * decay)
np.testing.assert_allclose(monitored.get_values('market.A'), expected, atol=1e-2 * market)
np.testing.assert_allclose(monitored.get_values('market.A') + monitored.get_values('market.P'), market)
peak = times[np.argmax(monitored.get_values('market.adoption'))]
assert abs(peak - np.log(q / p) / (p + q)) <= 0.25
