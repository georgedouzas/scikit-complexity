"""
# Rice milling system

A rice mill buys paddy from the farms, mills it into rice, husk, and bran, and sells them. The harvest is seasonal,
and the milling capacity follows the milling rate only with a delay, so paddy piles up after every harvest and the
mill idles in the lean season.
"""

# %%
# The mill procures 2000 tonnes of paddy per month on average, with a yearly cycle of relative amplitude 0.8, and runs
# for ten years. The blueprint shows the paddy stock, the rice inventory, and the milling capacity.

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.processes import BRAN_SHARE, HUSK_SHARE, RiceMillInteraction, observe
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import ConservationObserver
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Quantity


class RiceMillElement(Element):
    """Rice mill that buys seasonal paddy, mills it, and adjusts its capacity.

    The paddy is milled into rice, husk, and bran.
    """

    def __init__(
        self,
        label: str,
        *,
        paddy: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 2000.0,
        rice: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 1300.0,
        husk: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 400.0,
        bran: Annotated[object, RealSet.closed_open(0, oo), Quantity('grain')] = 160.0,
        capacity: Annotated[object, RealSet.closed_open(0, oo)] = 2000.0,
    ) -> None:
        super().__init__(label)
        self.paddy = paddy
        self.rice = rice
        self.husk = husk
        self.bran = bran
        self.capacity = capacity


class RiceMillingSystem(BaseSystem):
    """A rice milling system.

    A mill buys paddy, mills it into rice and by-products, and sells them. Paddy arrives from the farms through a
    third-order procurement delay, at a rate that follows the harvest season around its mean. The mill processes its
    paddy stock in a month, as far as its milling capacity allows, and splits the milled paddy by mass into rice, the
    outturn, husk, bran, and milling losses. Rice, husk, and bran leave their inventories for the market at a fixed
    coverage. The capacity adjusts to the smoothed indicated milling rate, so in the harvest season the capacity lags
    and paddy accumulates, and in the lean season the capacity idles. Grain is conserved, every change of the paddy,
    rice, husk, and bran stocks is a flow, and over a year the milled paddy and the rice sales match the mean harvest
    and its outturn. The structure follows the rice milling case of Bala, Arshad and Noh (2017), with illustrative
    parameters in tonnes and months, since the case data are specific to their study.

    The system has the grain stocks `mill.paddy`, `mill.rice`, `mill.husk`, and `mill.bran` in tonnes, the capacity
    `mill.capacity`, and the flows `mill.paddy_purchases`, `mill.milled_rice`, `mill.husk_output`,
    `mill.bran_output`, `mill.milling_losses`, `mill.rice_sales`, `mill.husk_sales`, and `mill.bran_sales` in
    tonnes per month, over months.
    The observables of the system are `mill.procurement`, `mill.indicated_milling`, and `mill.milling`.

    Args:
        harvest:
            The mean paddy procurement in tonnes per month.

        seasonality:
            The relative amplitude of the yearly harvest cycle.

        procurement_delay:
            The average time for purchased paddy to reach the mill, in months.

        outturn:
            The fraction of the milled paddy that becomes rice.

        capacity:
            The initial milling capacity in tonnes of paddy per month.

        expansion_time:
            The time for the capacity to adjust to the perceived milling rate, in months.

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
    """

    _topics = ('agriculture', 'milling', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        harvest: float = 2000.0,
        seasonality: float = 0.8,
        procurement_delay: float = 1.0,
        outturn: float = 0.65,
        capacity: float = 2000.0,
        expansion_time: float = 12.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mill.procurement', partial(observe, RiceMillInteraction._get_procurement, 'mill')),
            Observable('mill.indicated_milling', partial(observe, RiceMillInteraction._get_indicated_milling, 'mill')),
            Observable('mill.milling', partial(observe, RiceMillInteraction._get_milling, 'mill')),
        ),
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
        self.harvest = harvest
        self.seasonality = seasonality
        self.procurement_delay = procurement_delay
        self.outturn = outturn
        self.capacity = capacity
        self.expansion_time = expansion_time

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        mill = RiceMillElement(
            'mill',
            paddy=self.harvest,
            rice=self.outturn * self.harvest,
            husk=HUSK_SHARE * self.harvest,
            bran=BRAN_SHARE * self.harvest,
            capacity=self.capacity,
        )
        flows = RiceMillInteraction(
            'flows',
            target='mill',
            harvest=self.harvest,
            seasonality=self.seasonality,
            procurement_delay=self.procurement_delay,
            outturn=self.outturn,
            expansion_time=self.expansion_time,
        )
        return System(self.label, elements=[mill], interactions=[flows])


SYSTEM = 'rice_milling'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/mill/paddy', name='paddy', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/mill/rice', name='rice', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/mill/capacity', name='milling capacity', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
trajectory = RiceMillingSystem().prepare().simulate(horizon=np.arange(481) * 0.25, observers=[observer])

# %%
# Capacity lags the harvest
# -------------------------
# The milling rate is the smaller of the paddy over the milling time and the capacity. After a harvest the capacity
# binds and paddy accumulates, while before the next harvest the paddy runs low and the capacity idles. Grain is
# conserved, so the milled paddy splits into rice, husk, and bran in fixed shares.

times = np.asarray(trajectory.times)
fig, (rates, products) = plt.subplots(1, 2, figsize=(10, 4))
rates.plot(times, trajectory.get_values('mill.paddy_purchases'), label='paddy purchases')
rates.plot(times, trajectory.get_values('mill.milling'), label='milling')
rates.plot(times, trajectory.get_values('mill.capacity'), '--', label='capacity')
rates.set_xlabel('months')
rates.set_ylabel('tonnes of paddy per month')
rates.set_title('Seasonal procurement and milling')
rates.legend()
for path, label in [('mill.milled_rice', 'rice'), ('mill.husk_output', 'husk'), ('mill.bran_output', 'bran')]:
    products.plot(times, trajectory.get_values(path), label=label)
products.set_xlabel('months')
products.set_ylabel('tonnes per month')
products.set_title('Products of the milling')
products.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and over the last years the mill processes the mean harvest
# and sells its outturn as rice, conserving the grain under a conservation monitor.

check_system(RiceMillingSystem())

run = (
    RiceMillingSystem(harvest=2000.0, outturn=0.65)
    .prepare()
    .simulate(np.arange(481) * 0.25, observers=[ConservationObserver()])
)
last_years = np.asarray(run.times) >= 72
assert np.isclose(run.get_values('mill.milling')[last_years].mean(), 2000.0, rtol=0.05)
assert np.isclose(run.get_values('mill.rice_sales')[last_years].mean(), 0.65 * 2000.0, rtol=0.05)
np.testing.assert_allclose(run.get_values('mill.husk_output'), 0.2 / 0.65 * run.get_values('mill.milled_rice'))
assert run.get_values('mill.paddy').max() > 2 * run.get_values('mill.paddy').min()
