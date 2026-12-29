"""
# Aggregate averaging synchronization

Two chaotic logistic maps that each update from a weighted average of both states fall into perfect step: after a
short transient their values coincide forever, although each keeps wandering chaotically.
"""

# %%
# The maps start at 0.3 and 0.6 with `r = 4`, fully chaotic, and the coupling `κ = 0.4`. The default blueprint shows
# both values. After a few steps the two curves lie on top of each other, so only one colour remains visible.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import mod
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

MAPS = ('logistic', 'bernoulli')


class LogisticUnitElement(Element):
    """Value `x` in `[0, 1]` of a logistic map.

    The maps of the coupling iterate the value.

    Args:
        label:
            The label of the unit.

        x:
            The initial value.

        constants:
            Further values by name, such as the past values `'x[-1]'` that a delayed coupling reads, or `None`.
    """

    def __init__(self, label: str, *, x: float = 0.3, constants: Mapping[str, object] | None = None) -> None:
        super().__init__(label, constants=constants)
        self.x = x


class AggregateAveragingInteraction(Interaction):
    """Logistic or Bernoulli map of an aggregate of a target value and a source value.

    The value of the source is possibly delayed.

    The map sets `x_t(t + 1) = f(a)` with the aggregate `a = (1 - kappa) x_t(t) + kappa x_s(t - delay)`, and with the
    logistic map `f(a) = r a (1 - a)` or the Bernoulli shift `f(a) = r a mod 1`. A delayed source reads its past values.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        source:
            The path of the unit whose value the aggregate reads.

        target:
            The path of the unit whose value the map sets.

        r:
            The growth rate of the logistic map.

        kappa:
            The weight of the source in the aggregate.

        kind:
            The map, `'logistic'` or `'bernoulli'`.

        delay:
            The number of steps by which the source is delayed.

    Raises:
        ValidationError:
            The map is unknown, or the delay is not a nonnegative integer.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
        kappa: Annotated[float, RealSet.closed_open(0, oo)] = 0.4,
        kind: str = 'logistic',
        delay: int = 0,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.r = r
        self.kappa = kappa
        self.kind = kind
        self.delay = delay

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The map is unknown, or the delay is not a nonnegative integer.
        """
        super()._check()
        if self.kind not in MAPS:
            error_msg = f'Unknown map {self.kind!r}. Use one of {", ".join(MAPS)}.'
            raise ValidationError(error_msg)
        if isinstance(self.delay, bool) or not isinstance(self.delay, int) or self.delay < 0:
            error_msg = f'The delay of {self.label!r} is {self.delay!r}. Give a nonnegative integer.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of the aggregate `a = (1 - kappa) x_t + kappa x_s(t - delay)`.

        Args:
            context:
                The namespace of the source, the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        source = (
            context.get_value(f'{self.source}.x')(t=t - self.delay)
            if self.delay
            else context.get_value(f'{self.source}.x')
        )
        aggregate = (1 - context.get_value('kappa')) * x + context.get_value('kappa') * source
        if self.kind == 'bernoulli':
            self.laws_ = [DynamicLaw(target=x, update=mod(context.get_value('r') * aggregate, 1))]
            return
        self.laws_ = [DynamicLaw(target=x, update=context.get_value('r') * aggregate * (1 - aggregate))]


class AggregateAveragingSynchronizationSystem(BaseSystem):
    """Two chaotic maps coupled by aggregate averaging.

    The maps synchronize their chaos for strong coupling.

    Each map iterates on the aggregate of its own value and the other's, `x_i(t + 1) = f(a_i)` with `a_1 = (1 - kappa)
    x_1(t) + kappa x_2(t - T)` and `a_2 = (1 - kappa) x_2(t) + kappa x_1(t - T)`, for the delay `T`. The logistic map is
    `f(a) = r a (1 - a)`. Without delay, a difference `d` of the maps follows `d(t + 1) = f'(x(t)) (1 - 2 kappa) d(t)`
    to first order. Since `|f'| <= r`, the synchronized orbit contracts uniformly for `|r (1 - 2 kappa)| < 1`, that is
    `(r - 1) / (2 r) < kappa < (r + 1) / (2 r)`, `3 / 8 < kappa < 5 / 8` for `r = 4`, a sufficient condition. Typical
    orbits synchronize when the transverse Lyapunov exponent `lambda + ln |1 - 2 kappa|` is negative, with the Lyapunov
    exponent `lambda` of the map, so for `|1 - 2 kappa| < e^(-lambda)`, which is `1 / 4 < kappa < 3 / 4` for `r = 4`,
    where `lambda = ln 2`. The maps agree in one step for `kappa = 1 / 2`. With a delay, the window of the logistic map
    follows from the largest Lyapunov exponent of `d(t + 1) = f'(x(t)) ((1 - kappa) d(t) - kappa d(t - T))` along the
    synchronized orbit, which has no closed form, and for `r = 4` a delay of one step synchronizes only some initial
    states, at couplings near `1 / 2`, and a delay of two steps none. The Bernoulli shift `f(a) = r a mod 1` has the
    constant slope `r`, so a difference `d` of the maps follows `d(t + 1) = r ((1 - kappa) d(t) - kappa d(t - T))`
    exactly, and the maps synchronize exactly when every root of `z^(T + 1) - r (1 - kappa) z^T + r kappa` lies in the
    unit disk, so the sufficient and the sharp condition coincide. For `T = 0` it is `|r (1 - 2 kappa)| < 1`, which is
    `|1 - 2 kappa| < e^(-lambda)` with `lambda = ln r`. The delay shrinks the window of synchronizing couplings: for `r
    = 1.5` it is `0.17 < kappa < 0.83` without delay, `0.17 < kappa < 0.66` for `T = 1`, and `0.17 < kappa < 0.44` for
    `T = 2`, and it closes for `T >= 5`. Before the start, the delayed values equal the initial values. An integer slope
    such as 2 loses one binary digit of the value per step in floating point and falls onto 0, so a slope that is not an
    integer, such as 1.5, keeps the chaos. The system has the values `first.x` and `second.x`, and their past values
    `first.x[-<j>]` and `second.x[-<j>]` for a delay.

    Args:
        x1:
            The initial value of the first map.

        x2:
            The initial value of the second map.

        r:
            The growth rate of the logistic map.

        kappa:
            The coupling strength.

        kind:
            The map, `'logistic'` or `'bernoulli'`.

        delay:
            The delay `T` of the coupling, in steps.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Gros 2015
    """

    _topics = ('synchronization', 'chaos', 'map', 'logistic map', 'bernoulli map', 'delay')

    def __init__(
        self,
        *,
        x1: float = 0.3,
        x2: float = 0.6,
        r: float = 4.0,
        kappa: float = 0.4,
        kind: str = 'logistic',
        delay: int = 0,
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
        self.x1 = x1
        self.x2 = x2
        self.r = r
        self.kappa = kappa
        self.kind = kind
        self.delay = delay

    def _build_system(self) -> System:
        """Return the system of two chaotic maps coupled by aggregate averaging.

        Before the start, the delayed values equal the initial values.
        """
        lags = range(1, self.delay + 1) if isinstance(self.delay, int) else range(0)
        units = [
            LogisticUnitElement(label, x=value, constants={f'x[-{lag}]': value for lag in lags} or None)
            for label, value in (('first', self.x1), ('second', self.x2))
        ]
        averaging = [
            AggregateAveragingInteraction(
                f'averaging_{target}',
                source=source,
                target=target,
                r=self.r,
                kappa=self.kappa,
                kind=self.kind,
                delay=self.delay,
            )
            for source, target in (('second', 'first'), ('first', 'second'))
        ]
        return System(self.label, components=[*units, *averaging])


SYSTEM = 'aggregate_averaging_synchronization'

system = AggregateAveragingSynchronizationSystem(x1=0.3, x2=0.6, r=4.0, kappa=0.4)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(51), observers=[observer])

# %%
# Window of synchronization
# -------------------------
# A small difference between the maps is multiplied at every step by `(1 - 2 κ) f'(x)`, and the logistic map at `r = 4`
# has the Lyapunov exponent `ln 2`. Synchrony is stable where `ln |1 - 2 κ| + ln 2 < 0`, the window
# `1/4 < κ < 3/4`, shaded. The bound `|f'| <= 4` gives only the narrower window `3/8 < κ < 5/8`, where every orbit
# contracts at every step, a sufficient condition. The difference left after 200 steps should vanish inside the shaded
# window and stay of order one outside it.

couplings = np.linspace(0.0, 1.0, 41)
differences = []
for coupling in couplings:
    run = AggregateAveragingSynchronizationSystem(x1=0.3, x2=0.6, kappa=coupling).prepare().simulate(horizon=200)
    gap = np.abs(np.ravel(run.get_values('first.x')) - np.ravel(run.get_values('second.x')))
    differences.append(gap[-50:].mean())
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(couplings, np.maximum(differences, 1e-17), 'o-')
ax.axvspan(0.25, 0.75, color='grey', alpha=0.2, label='stable synchrony')
ax.set_xlabel('coupling κ')
ax.set_ylabel('mean |x1 - x2| over the last 50 steps')
ax.set_title('Synchronization of two chaotic logistic maps')
ax.legend()
plt.show()

# %%
# Delay-coupled Bernoulli maps
# ----------------------------
# Two Bernoulli shift maps `f(a) = 1.5 a mod 1` coupled through the value of the other map `T` steps ago synchronize
# only for couplings inside a window that the delay shrinks, where every root of `z^(T+1) - 1.5 (1 - κ) z^T + 1.5 κ`
# lies in the unit disk. The difference should vanish inside the window of each delay and stay of order one outside.

fig, ax = plt.subplots(figsize=(6, 4))
couplings = np.linspace(0.05, 0.95, 19)
for delay in (0, 1, 2):
    gaps = []
    for coupling in couplings:
        system = AggregateAveragingSynchronizationSystem(kind='bernoulli', r=1.5, kappa=coupling, delay=delay)
        run = system.prepare().simulate(horizon=300)
        gap = np.abs(np.ravel(run.get_values('first.x')) - np.ravel(run.get_values('second.x')))
        gaps.append(np.minimum(gap, 1 - gap)[-50:].max())
    ax.semilogy(couplings, np.maximum(gaps, 1e-17), 'o-', markersize=3, label=f'delay T = {delay}')
ax.set_xlabel('coupling κ')
ax.set_ylabel('largest |x1 - x2| over the last 50 steps')
ax.set_title('Delay-coupled Bernoulli maps')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, logistic maps synchronize inside the window
# `1 / 4 < kappa < 3 / 4` and only there, and delay-coupled Bernoulli maps synchronize where the roots of their
# linearization are stable.


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


check_system(AggregateAveragingSynchronizationSystem(x1=0.3, x2=0.6, kappa=0.45))
for kappa, synchronized in ((0.45, True), (0.1, False)):
    run = AggregateAveragingSynchronizationSystem(kappa=kappa).prepare().simulate(horizon=100)
    first, second = _series(run, 'first.x', 'second.x')
    assert (np.abs(first - second)[-20:].max() < 1e-9) == synchronized
for kappa, synchronized in ((0.2, 0), (0.3, 20), (0.7, 20), (0.8, 0)):
    maps = AggregateAveragingSynchronizationSystem(kappa=kappa)
    count = 0
    for x1, x2 in np.random.default_rng(0).uniform(0.05, 0.95, size=(20, 2)):
        run = maps.prepare({'first.x': x1, 'second.x': x2}).simulate(horizon=2000)
        first, second = _series(run, 'first.x', 'second.x')
        count += int(np.abs(first - second)[-200:].max() < 1e-6)
    assert count == synchronized
for kappa, delay, synchronized in (
    (0.4, 0, True),
    (0.4, 1, True),
    (0.1, 1, False),
    (0.7, 1, False),
    (0.3, 2, True),
    (0.5, 2, False),
):
    coefficients = np.zeros(delay + 2)
    coefficients[0], coefficients[1] = 1.0, -1.5 * (1 - kappa)
    coefficients[-1] += 1.5 * kappa
    assert (np.abs(np.roots(coefficients)).max() < 1) == synchronized
    maps = AggregateAveragingSynchronizationSystem(kind='bernoulli', r=1.5, kappa=kappa, delay=delay)
    run = maps.prepare().simulate(horizon=400)
    first, second = (np.ravel(run.get_values(name)) for name in ('first.x', 'second.x'))
    difference = np.abs(first - second)
    assert (np.minimum(difference, 1 - difference)[-50:].max() < 1e-8) == synchronized
    assert first[-50:].std() > 0.1
