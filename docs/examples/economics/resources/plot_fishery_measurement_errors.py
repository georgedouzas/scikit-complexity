"""
# Fishery with measurement errors

A fish stock grows logistically with a random growth rate, and the fishermen take the quota `x~ - K / 2` from their
measurement `x~` of the stock. The rule pulls the stock towards `K / sqrt(2)`, but the noise of the growth and the
errors of the measurement can push a stock to extinction.
"""

# %%
# Two hundred independent fisheries start at half the carrying capacity, with `R0 = 1`, `sigma_R = 1.4`, and a
# measurement error of standard deviation 0.2, for 5000 steps of length 0.01. The default blueprint shows the mean
# stock, the mean quota, and the share of extinct stocks.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, draw, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class MeasuredFisheryElement(Element):
    """Logistic fish stock with a noisy growth rate, harvested by a quota by `QuotaHarvestInteraction`.

    The quota is set from a measurement with an error. The fishery holds its stock and the quota of the last step, and
    the harvest holds the growth rate, the capacity, the measurement error, the step, and whether it restocks. A stock
    that reaches zero is extinct and stays at zero.

    Args:
        label:
            The label of the fishery.

        x:
            The fish stock.

        catch:
            The quota of the last step, per unit of time.

        n_members:
            The number of fisheries, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        catch: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x
        self.catch = catch


class QuotaHarvestInteraction(Interaction):
    """Noisy logistic growth of a fish stock harvested by a quota set from a noisy measurement.

    Every step of length `step` is an Euler-Maruyama step of `dx = (R0 + sigma_R W) x (1 - x / K) dt - gamma dt`, where
    `W` is white noise. The fishermen measure `x~ = x + e`, with a Gaussian error `e` of standard deviation `error`, and
    set the quota `gamma = x~ - K / 2`, which is never negative unless `restocking` lets a negative quota release fish.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the fishery or of the group of fisheries.

        r0:
            The mean growth rate `R0`.

        sigma_r:
            The standard deviation `sigma_R` of the noise of the growth rate.

        K:
            The carrying capacity.

        error:
            The standard deviation of the measurement error.

        step:
            The length of a step in units of time.

        restocking:
            1 to let a negative quota release fish into the stock, 0 to floor the quota at zero.
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        sigma_r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        K: Annotated[float, RealSet.open(0, oo)] = 1.0,
        error: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        step: Annotated[float, RealSet.open(0, oo)] = 0.01,
        restocking: Annotated[float, RealSet.closed(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r0 = r0
        self.sigma_r = sigma_r
        self.K = K
        self.error = error
        self.step = step
        self.restocking = restocking

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the Euler-Maruyama step of the stock and the quota of the step.

        Args:
            context:
                The namespace of the fishery and of the constants of the harvest.
        """
        super()._prepare(context)
        s, fishery = context, context.get_value(self.target)
        quota = self._get_quota(context)
        growth = fishery.x * (1 - fishery.x / s.get_value('K'))
        noisy = (
            fishery.x
            + (s.get_value('r0') * growth - quota) * s.get_value('step')
            + s.get_value('sigma_r') * growth * sqrt(s.get_value('step')) * draw('growth', 'norm', loc=0, scale=1)
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=fishery.x, update=where(both(fishery.x > 0, noisy > 0), noisy, 0)),
            DynamicLaw(target=fishery.catch, update=quota),
        ]

    def _get_quota(self, s: SimpleNamespace) -> Expression:
        """Return the quota `x~ - K / 2` from the measured stock.

        It is floored at zero without restocking.
        """
        quota = (
            s.get_value(f'{self.target}.x')
            + draw('error', 'norm', loc=0, scale=1) * s.get_value('error')
            - s.get_value('K') / 2
        )
        return where(quota > 0, quota, s.get_value('restocking') * quota)


def _get_extinct_share(stocks: object) -> float:
    """Return the share of the fisheries whose stock is extinct."""
    return float(np.mean(np.asarray(stocks, dtype=float) <= 0))


OBSERVABLES = (
    Observable('extinct', group='fisheries', variable='x', kind=_get_extinct_share),
    Observable('mean_stock', group='fisheries', variable='x', kind='mean'),
    Observable('mean_catch', group='fisheries', variable='catch', kind='mean'),
)


class FisheryMeasurementErrorsSystem(BaseSystem):
    """Independent fisheries whose quota is set from a measurement of the stock.

    The measurement has a Gaussian error. The fish stock grows logistically with a growth rate `R0 + sigma_R W(t)` that
    white noise `W` makes random, and the fishermen harvest the quota `gamma(x~) = x~ - K / 2` from their measurement
    `x~ = x + e(t)`, Problem 14.8 of Argun et al. (2021). The harvest of the deterministic system peaks at `x = K / 2`,
    at `R0 K / 4`, and the quota rule holds the stock at `K / sqrt(2)`, where the growth `R0 x (1 - x / K)` equals the
    quota. The problem asks whether the extinction probability can fall as the measurement error grows, after Argun et
    al. (2016). A quota is a catch, so it is floored at zero, and `restocking` lets a negative quota release fish as the
    formula of the source does. Every member of the group `fisheries` is an independent replica, so the share of extinct
    stocks estimates the extinction probability, and a step is an Euler-Maruyama step of length `step`.

    The system has the group `fisheries` of the stocks `fisheries.x` and the quotas `fisheries.catch`. The observables
    of the system are the share of extinct stocks `extinct`, the mean stock `mean_stock`, and the mean quota
    `mean_catch`.

    Args:
        n_fisheries:
            The number of independent fisheries.

        x:
            The initial stock.

        r0:
            The mean growth rate.

        sigma_r:
            The standard deviation of the noise of the growth rate.

        K:
            The carrying capacity.

        error:
            The standard deviation of the measurement error.

        step:
            The length of a step in units of time.

        restocking:
            Whether a negative quota releases fish.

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
        - Argun et al. 2021
        - Argun et al. 2016
    """

    _topics = ('fishery', 'harvesting', 'measurement error', 'sde', 'extinction', 'feedback control')

    def __init__(
        self,
        *,
        n_fisheries: int = 200,
        x: float = 0.5,
        r0: float = 1.0,
        sigma_r: float = 1.0,
        K: float = 1.0,
        error: float = 0.0,
        step: float = 0.01,
        restocking: bool = False,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_fisheries = n_fisheries
        self.x = x
        self.r0 = r0
        self.sigma_r = sigma_r
        self.K = K
        self.error = error
        self.step = step
        self.restocking = restocking

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        fisheries = MeasuredFisheryElement('fisheries', x=self.x, n_members=self.n_fisheries)
        harvest = QuotaHarvestInteraction(
            'harvest',
            target='fisheries',
            r0=self.r0,
            sigma_r=self.sigma_r,
            K=self.K,
            error=self.error,
            step=self.step,
            restocking=float(self.restocking),
        )

        return System(self.label, components=[fisheries, harvest])


SYSTEM = 'fishery_measurement_errors'
STEPS = 5000


def run(**settings):
    """Return the trajectory of the fisheries with some settings."""
    return FisheryMeasurementErrorsSystem(sigma_r=1.4, **settings, random_state=0).prepare().simulate(horizon=STEPS)


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = (
    FisheryMeasurementErrorsSystem(sigma_r=1.4, error=0.2, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=STEPS)
)

# %%
# Extinction and the size of the errors
# -------------------------------------
# Without noise the stock settles at `K / sqrt(2)` and the quota at `(sqrt(2) - 1) K / 2`, below the largest
# sustainable harvest `R0 K / 4` at `K / 2`. With a quota floored at zero, larger measurement errors make the
# fishermen fish stocks that are already low, so the share of extinct stocks after the run should grow with the error.
# Letting a negative quota restock the fishery, as the formula of the source does, keeps every stock alive.

errors = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
floored = [run(error=error).get_values('extinct')[-1] for error in errors]
restocked = [run(error=error, restocking=True).get_values('extinct')[-1] for error in errors]
fig, (stock, extinction) = plt.subplots(1, 2, figsize=(10, 4))
stock.plot(trajectory.times * 0.01, trajectory.get_values('mean_stock'), label='mean stock')
stock.plot(trajectory.times * 0.01, trajectory.get_values('mean_catch'), label='mean quota')
stock.axhline(2**-0.5, color='black', linestyle='--', lw=0.8, label='K / sqrt(2)')
stock.set_xlabel('time')
stock.set_ylabel('stock and quota per unit of K')
stock.set_title('Stocks and quotas with errors of 0.2')
stock.legend()
extinction.plot(errors, floored, 'o-', label='quota floored at zero')
extinction.plot(errors, restocked, 's--', label='negative quota restocks')
extinction.set_xlabel('standard deviation of the measurement error')
extinction.set_ylabel('share of extinct stocks at t = 50')
extinction.set_title('Extinction against the measurement error')
extinction.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, without noise the quota holds the stock at `K / sqrt(2)` of the capacity set
# on the harvest, and a large measurement error drives many stocks extinct unless they are restocked.

check_system(FisheryMeasurementErrorsSystem(sigma_r=1.4, error=0.2, random_state=0))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _simulate(system, *, until, dt=None, observables=(), random_state=None):
    """Return the trajectory of a system, prepared and simulated."""
    configured = _configured(system, observables=observables, random_state=random_state)
    return configured.prepare().simulate(_horizon(until, dt))


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _simulate(system, until=until, dt=dt, observables=observables, random_state=0)


steady = _run(FisheryMeasurementErrorsSystem(n_fisheries=2, sigma_r=0.0), 2000)
assert np.allclose(steady.get_values('fisheries.x')[-1], np.full(2, 2**-0.5), rtol=0, atol=1e-6)
assert np.allclose(steady.get_values('fisheries.catch')[-1], np.full(2, 2**-0.5 - 0.5), rtol=0, atol=1e-6)
assert float(steady.get_values('fisheries.catch')[-1][0]) < 0.25


def _extinct(**settings):
    """Return the share of extinct stocks among a hundred fisheries after 2000 years."""
    fisheries = FisheryMeasurementErrorsSystem(n_fisheries=100, **settings).prepare().system_
    observables = FisheryMeasurementErrorsSystem().prepare().observables_
    return float(_run(fisheries, 2000, observables=observables).get_values('extinct')[-1])


assert _extinct(sigma_r=0.0) == 0.0
assert _extinct(sigma_r=1.4, error=0.3) > 0.3
assert _extinct(sigma_r=1.4, error=0.3, restocking=True) == 0.0

harvested = FisheryMeasurementErrorsSystem(n_fisheries=2, sigma_r=0.0).prepare().system_
assert harvested.get_params()['harvest__K'] == 1.0
wider = _run(harvested.set_params(harvest__K=2.0), 2000)
assert np.allclose(wider.get_values('fisheries.x')[-1], np.full(2, 2 * 2**-0.5), rtol=0, atol=1e-6)
