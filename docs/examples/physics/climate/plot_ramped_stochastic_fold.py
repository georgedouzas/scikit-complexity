"""
# Ramped stochastic fold

A noisy state sits on the lower branch of a fold while its control rises slowly from -1 to 1. The branch creeps up
and flattens as the control nears the fold at `2 / (3 sqrt(3)) = 0.385`, where it vanishes, and the state then jumps
to the upper branch: a tipping point. The view shows the state rising slowly with growing fluctuations and then
jumping up near the middle of the run.
"""

# %%
# The example builds `RampedStochasticFoldSystem` with `a = -1`, `b = 1`, the control `phi = -1 + 0.004 t` of Fang et
# al., and noise of amplitude 0.02. The run lasts 500 time units with steps of 0.01, and the observer saves every
# second time unit. The blueprint shows the state over the whole run.

import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from shared.physics.tipping_types import RampedStochasticFoldSystem
from skcomplex.core.analysis import rolling
from skcomplex.core.analysis.types import DataSource
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.types import Array

SYSTEM = 'ramped_stochastic_fold'
FOLD = 2 / (3 * np.sqrt(3))

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/system/x', name='state x', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = RampedStochasticFoldSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.5, observers=[observer])

# %%
# Critical slowing down and the lag of tipping
# --------------------------------------------
# Near the fold the recovery rate `-3 x^2 + 1` of the lower branch tends to zero, so the fluctuations around the
# branch, the difference from the noiseless run, should grow in variance as the control approaches 0.385. A ramp faster
# than the relaxation should carry the control past the fold before the state tips, by a lag that grows with the rate.

times = trajectory.times
quiet = RampedStochasticFoldSystem(sigma=0.0).prepare().simulate(horizon=np.arange(1001) * 0.5).get_values('system.x')
residual = trajectory.get_values('system.x') - quiet
windows = [(start, start + 40.0) for start in np.arange(0.0, 320.0, 20.0)]
variances = [residual[(times >= start) & (times < end)].var() for start, end in windows]
centres = [-1 + 0.004 * (start + end) / 2 for start, end in windows]
rates = np.array([0.002, 0.004, 0.01, 0.02, 0.05, 0.1])
tipped = []
for rate in rates:
    run = (
        RampedStochasticFoldSystem(rate=rate, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(0.0, 2.0 / rate + 0.1 / 2, 0.1))
    )
    tipped.append(-1 + rate * run.times[np.argmax(run.get_values('system.x') > 0)])
fig, (slowing, lags) = plt.subplots(1, 2, figsize=(10, 4))
slowing.semilogy(centres, variances, 'o-')
slowing.axvline(FOLD, color='black', linestyle=':', label='static fold')
slowing.set_xlabel('control phi')
slowing.set_ylabel('variance of the fluctuations')
slowing.set_title('Variance rises toward the fold')
slowing.legend()
lags.semilogx(rates, tipped, 'o-', label='control when x crosses 0')
lags.axhline(FOLD, color='black', linestyle=':', label='static fold')
lags.set_xlabel('ramp rate')
lags.set_ylabel('control at tipping')
lags.set_title('Faster ramps tip later')
lags.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, it tips after the control passes the static fold, later
# for faster ramps, and a ramp between equal controls holds the lower branch. The early-warning indicators of a
# series that slows down before a fold equal the detrended rolling statistics and rise towards the fold.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


@dataclass(frozen=True)
class EarlyWarningResult:
    """Rolling indicators of critical slowing down of every series, and their trends.

    Args:
        labels:
            The label of every series.

        statistic:
            The lag-1 autocorrelation of every series in every window, the statistic of the rolling analysis.

        trend:
            Kendall's tau of the statistic of every series against time.

        variance:
            The variance of every series in every window, `nan` before the first full window.

        autocorrelation:
            The lag-1 autocorrelation of every series in every window, `nan` before the first full window.

        skewness:
            The skewness of every series in every window, `nan` before the first full window.

        reddening:
            The reddening of every series in every window, `nan` before the first full window.

        variance_trend:
            Kendall's tau of the variance of every series against time, positive when it rises.

        autocorrelation_trend:
            Kendall's tau of the autocorrelation of every series against time, positive when it rises.

        skewness_trend:
            Kendall's tau of the skewness of every series against time.

        reddening_trend:
            Kendall's tau of the reddening of every series against time.
    """

    labels: list[str]
    statistic: Array
    trend: Array
    variance: Array
    autocorrelation: Array
    skewness: Array
    reddening: Array
    variance_trend: Array
    autocorrelation_trend: Array
    skewness_trend: Array
    reddening_trend: Array


def early_warning(
    source: DataSource,
    *,
    variables: Sequence[str] | None = None,
    window: int | None = None,
    detrend: bool = True,
) -> EarlyWarningResult:
    """Return the rolling indicators of critical slowing down before a tipping point.

    The indicators are computed for every series of a source.

    The main indicator is the rolling lag-one autocorrelation of detrended windows, and the others of Dakos et al.
    (2012) follow: the rolling variance and skewness, and the reddening, the ratio of the mean power of the lowest
    eighth of frequencies to that of the highest half, which rises as fluctuations slow down. The trend of every
    indicator is Kendall's tau against time.

    Args:
        source:
            The trajectory, or an array with one row per time and one column per series.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series.

        window:
            The number of values in every rolling window.

        detrend:
            Whether to remove a linear trend in every window first.

    Returns:
        result:
            The rolling indicators of every series and their trends.

    Raises:
        AnalysisError:
            The window is missing or does not fit the series.
    """
    autocorrelation = rolling(source, kind='autocorrelation', variables=variables, window=window, detrend=detrend)
    variance = rolling(source, kind='variance', variables=variables, window=window, detrend=detrend)
    skewness = rolling(source, kind='skewness', variables=variables, window=window, detrend=detrend)
    reddening = rolling(source, kind='reddening', variables=variables, window=window, detrend=detrend)
    return EarlyWarningResult(
        labels=autocorrelation.labels,
        statistic=autocorrelation.statistic,
        trend=autocorrelation.trend,
        variance=variance.statistic,
        autocorrelation=autocorrelation.statistic,
        skewness=skewness.statistic,
        reddening=reddening.statistic,
        variance_trend=variance.trend,
        autocorrelation_trend=autocorrelation.trend,
        skewness_trend=skewness.trend,
        reddening_trend=reddening.trend,
    )


def _approaching_fold(rng):
    """Return an AR(1) series whose coefficient rises towards 1, slowing down as before a fold."""
    series = np.zeros(3000)
    for t in range(1, series.size):
        series[t] = (0.1 + 0.88 * t / series.size) * series[t - 1] + rng.standard_normal()
    return series


check_system(RampedStochasticFoldSystem(random_state=0))
fold = 2 / (3 * np.sqrt(3))
solver = RampedStochasticFoldSystem().prepare().system_.solver
controls = []
for rate in (0.004, 0.02, 0.1):
    x = _run_default(RampedStochasticFoldSystem(rate=rate), until=2.0 / rate, dt=0.1, solver=solver).get_values(
        'system.x',
    )
    controls.append(-1 + rate * 0.1 * np.argmax(x > 0))
assert fold < controls[0] < controls[1] < controls[2]
x = np.ravel(
    RampedStochasticFoldSystem(phi0=0.2, phi1=0.2, sigma=0.0)
    .prepare()
    .simulate(horizon=_horizon(50, 0.5))
    .get_values('system.x'),
)
lower = min(root.real for root in np.roots([-1.0, 0.0, 1.0, 0.2]) if abs(root.imag) < 1e-9)
np.testing.assert_allclose(x, lower, rtol=0, atol=1e-6)
with expect_error(ValidationError, 'rate'):
    RampedStochasticFoldSystem(rate=0).prepare()
series = _approaching_fold(np.random.default_rng(8))
warning = early_warning(series, window=300)
for kind in ('variance', 'autocorrelation', 'skewness', 'reddening'):
    found = rolling(series, kind=kind, window=300, detrend=True)
    np.testing.assert_array_equal(getattr(warning, kind), found.statistic)
    np.testing.assert_array_equal(getattr(warning, f'{kind}_trend'), found.trend)
np.testing.assert_array_equal(warning.statistic, warning.autocorrelation)
assert warning.variance_trend[0] > 0.5
assert warning.autocorrelation_trend[0] > 0.5
assert warning.reddening_trend[0] > 0
assert warning.reddening.shape == (1, 3000)
assert np.isnan(warning.reddening[0, :299]).all()
