"""
# Next-generation reservoir computer

A next-generation reservoir computer has no random weights and no hidden units. Each variable keeps its last value,
and a ridge readout of the variables, their lags, and the products of those gives the next increment. Fitted to 10 time
units of the Lorenz flow, the readout then runs alone and follows the butterfly of the attractor.
"""

# %%
# The factory fits the next-generation reservoir of `identify(series, method='reservoir')`, with a delay of 2 samples
# and monomials of order 2, to 400 samples of the Lorenz flow, one every 0.025, with the ridge 2.5e-6 on features that
# are not standardized, as Gauthier et al. (2021) do. It writes the readout as one symbolic map per variable. One step
# of the system stands for one sample. The primary view shows the three variables of the forecast.

import functools
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression
from scipy.integrate import solve_ivp
from sklearn.base import clone

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import identify
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable

LORENZ_START = (-8.0, 8.0, 27.0)
LORENZ_TRANSIENT = 5.0
LORENZ_RTOL, LORENZ_ATOL = 1e-3, 1e-6
LORENZ_VARIABLES = ('x', 'y', 'z')
REQUIRED_KIND = 'next_generation'


class LorenzFlowElement(Element):
    """Point of the Lorenz flow that trains a reservoir.

    It holds the three variables of the flow.

    Args:
        label:
            The label of the point.

        x:
            The initial value of the first variable.

        y:
            The initial value of the second variable.

        z:
            The initial value of the third variable.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = LORENZ_START[0],
        y: float = LORENZ_START[1],
        z: float = LORENZ_START[2],
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class NextGenerationReservoirSystem(BaseSystem):
    """A next-generation reservoir computer.

    Its variables follow the ridge readout of their monomials.

    Every variable keeps `delay - 1` lags, and one map in the increment mode adds to it the readout of the constant, the
    variables with their lags, and the monomials of degree `order` of those. The readout comes from
    `identify(method='reservoir')` with a next-generation reservoir, and the variables start at the end of the series,
    so a run is the autonomous forecast from there. One step of the system stands for one sample of the series. The
    defaults are those of Gauthier et al. (2021) for the Lorenz flow: 400 training samples after a warmup of 2, one
    sample every 0.025 from an explicit Runge-Kutta 3(2) integrator, and the ridge 2.5e-6 on features that are not
    standardized. A ridge this small on these features diverges within one Lyapunov time when a series comes from a much
    more accurate integrator, and such a series needs `standardize=True`. The system has the variables `reservoir.x` and
    their lags `reservoir.x_lag1` for the Lorenz flow.

    Args:
        series:
            The training series, one row per sample and one column per variable, or `None` for `samples` samples of the
            Lorenz flow every `step`.

        variables:
            The names of the columns of the series.

        delay:
            The number of consecutive samples the features read.

        order:
            The degree of the monomials.

        ridge:
            The strength of the ridge penalty.

        standardize:
            Whether the features read the standardized variables.

        samples:
            The number of samples of the Lorenz flow.

        step:
            The time between the samples of the Lorenz flow.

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
        - Gauthier et al. 2021
        - Cestnik and Martens 2025
    """

    _topics = ('neural network', 'reservoir computing', 'next generation', 'lags', 'discrete map')
    _extras = ('learning',)

    def __init__(
        self,
        *,
        series: Array | None = None,
        variables: Sequence[str] = LORENZ_VARIABLES,
        delay: int = 2,
        order: int = 2,
        ridge: float = 2.5e-6,
        standardize: bool = False,
        samples: int = 403,
        step: float = 0.025,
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
        self.series = series
        self.variables = variables
        self.delay = delay
        self.order = order
        self.ridge = ridge
        self.standardize = standardize
        self.samples = samples
        self.step = step

    @staticmethod
    def _get_lorenz_series(
        samples: int,
        step: float,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
    ) -> Array:
        """Return samples of the Lorenz flow on its attractor.

        There is one row per sample and one column per variable.
        """
        rates: dict[str, Callable[[SimpleNamespace], Expression]] = {
            'x': lambda s: sigma * (s.target.y - s.target.x),
            'y': lambda s: s.target.x * (rho - s.target.z) - s.target.y,
            'z': lambda s: s.target.x * s.target.y - beta * s.target.z,
        }
        system = System(
            elements=[LorenzFlowElement('flow')],
            interactions=[
                Interaction(
                    'lorenz',
                    roles={'target': 'flow'},
                    laws=lambda s: [
                        DynamicLaw(target=getattr(s.target, name), rate=rate(s)) for name, rate in rates.items()
                    ],
                ),
            ],
            solver=ScipyODESolver(method='RK23', rtol=LORENZ_RTOL, atol=LORENZ_ATOL),
        )
        trajectory = system.prepare().simulate(horizon=np.arange(round(LORENZ_TRANSIENT / step) + samples) * step)
        values: Array = np.column_stack(
            [np.asarray(trajectory.get_values(f'flow.{name}'), dtype=np.float64) for name in LORENZ_VARIABLES],
        )
        return values[-samples:]

    @staticmethod
    def _get_reservoir_element(initial: Mapping[str, Sequence[float]]) -> Element:
        """Return the element of scalar states with their past values.

        It is built from the values of every state and of its past values, named `x[-1]`, `x[-2]`, and so on.
        """
        values = {
            f'{name}[-{steps}]' if steps else name: float(value)
            for name, past in initial.items()
            for steps, value in enumerate(past)
        }
        return Element('reservoir', values=values)

    @staticmethod
    def _increment(
        s: SimpleNamespace,
        *,
        names: Sequence[str],
        delay: int,
        powers: npt.NDArray[np.int_],
        weights: Array,
        bias: float,
        mean: Array,
        scale: Array,
        spread: float,
    ) -> Expression:
        """Return the increment of a variable.

        It is the ridge readout of the monomials of the rescaled lagged variables.
        """
        linear = [
            (getattr(s.target, name)(t=s.t - steps) - mean[index]) / scale[index]
            for steps in range(delay)
            for index, name in enumerate(names)
        ]
        monomials = [np.prod([linear[int(column)] for column in row]) for row in powers]
        features = [*linear, *monomials]
        readout = sum(float(weight) * feature for weight, feature in zip(weights, features, strict=True) if weight)
        return spread * (readout + bias)

    @staticmethod
    def _get_step(
        s: SimpleNamespace,
        *,
        name: str,
        increment: Callable[[SimpleNamespace], Expression],
    ) -> list[BaseTerm]:
        """Return the update that adds the increment of a variable to it."""
        value = getattr(s.target, name)
        return [DynamicLaw(target=value, increment=value + increment(s))]

    @staticmethod
    def _fit_reservoir(
        series: Array,
        variables: Sequence[str],
        *,
        delay: int,
        order: int,
        ridge: float,
        standardize: bool,
        step: float,
    ) -> dict[str, Any]:
        """Return the identification of a next-generation reservoir fitted to a series."""
        times = np.arange(len(series)) * step
        data = {name: (times, series[:, index]) for index, name in enumerate(variables)}
        return identify(
            data,
            method='reservoir',
            method_params={
                'kind': REQUIRED_KIND,
                'delay': delay,
                'order': order,
                'ridge': ridge,
                'standardize': standardize,
            },
            validation=0.0,
        )

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        series = self._get_lorenz_series(self.samples, self.step) if self.series is None else self.series
        values = np.asarray(series, dtype=float).reshape(len(series), -1)
        fitted = self._fit_reservoir(
            values,
            self.variables,
            delay=self.delay,
            order=self.order,
            ridge=self.ridge,
            standardize=self.standardize,
            step=self.step,
        )
        names = fitted['states'][: len(fitted['labels'])]
        memory = values[-self.delay :][::-1]
        initial = {name: memory[:, index].tolist() for index, name in enumerate(names)}
        element = self._get_reservoir_element(initial)
        readout = fitted['readout']
        weights = np.asarray(readout.Wout, dtype=float)
        bias = np.ravel(np.asarray(readout.bias, dtype=float))
        increments = {
            name: functools.partial(
                self._increment,
                names=names,
                delay=self.delay,
                powers=np.asarray(fitted['node']._monomial_idx, dtype=int),
                weights=weights[:, index],
                bias=float(bias[index]),
                mean=fitted['mean'],
                scale=fitted['scale'],
                spread=float(fitted['scale'][index]),
            )
            for index, name in enumerate(names)
        }
        maps = [
            Interaction(
                name,
                roles={'target': 'reservoir'},
                laws=functools.partial(self._get_step, name=name, increment=increments[name]),
            )
            for name in names
        ]
        return System(self.label, elements=[element], interactions=maps)


SYSTEM = 'next_generation_reservoir'
STEP = 0.025
LYAPUNOV_TIME = 1 / 0.9056
VARIABLES = ['x', 'y', 'z']
TRAINED = 402
HORIZON = 800


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/reservoir', name='forecast', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
system = NextGenerationReservoirSystem()
forecast = system.prepare().simulate(horizon=np.arange(201), observers=[observer])
for name, color in zip(VARIABLES, ((31, 119, 180), (255, 127, 14), (44, 160, 44)), strict=True):
    observer.recording_.log(f'reservoir/{name}', rr.SeriesLines(colors=[color], names=name), static=True)
    observer.recording_.send_columns(
        f'reservoir/{name}',
        indexes=[rr.TimeColumn('sim_time', duration=forecast.times)],
        columns=rr.Scalars.columns(scalars=forecast.get_values(f'reservoir.{name}')),
    )
observer.recording_.flush()


# %%
# Forecast against the true flow
# ------------------------------
# The readout trains on a window of a long run of the flow and compare the forecast with the rest of the run. The two
# should agree within 10% of the attractor size for at least one Lyapunov time, then part as chaos amplifies the small
# error. After that the forecast should stay on the attractor, which the right panel compares with the true flow.


def lorenz_samples(samples):
    """Return samples of the Lorenz flow on its attractor."""

    def lorenz(s):
        x, y, z = s.target.x, s.target.y, s.target.z
        return [
            DynamicLaw(target=x, rate=10.0 * (y - x)),
            DynamicLaw(target=y, rate=x * (28.0 - z) - y),
            DynamicLaw(target=z, rate=x * y - 8.0 / 3.0 * z),
        ]

    flow = System(
        elements=[LorenzFlowElement('flow')],
        interactions=[Interaction('lorenz', roles={'target': 'flow'}, laws=lorenz)],
        solver=ScipyODESolver(method='RK23', rtol=1e-3, atol=1e-6),
    )
    run = flow.prepare().simulate(horizon=np.arange(0.0, 5.0 + STEP * (samples - 1) + STEP / 2, STEP))
    return np.column_stack([run.get_values(f'flow.{name}') for name in VARIABLES])[-samples:]


values = lorenz_samples(TRAINED + HORIZON + 1)
trained = NextGenerationReservoirSystem(series=values[: TRAINED + 1])
run = trained.prepare().simulate(horizon=np.arange(0.0, HORIZON + 1 / 2, 1))
predicted = np.column_stack([run.get_values(f'reservoir.{name}') for name in VARIABLES])[1:]
truth = values[TRAINED + 1 :]
size = np.ptp(values, axis=0).max()
errors = np.linalg.norm(predicted - truth, axis=1) / size
lyapunov_times = STEP * np.arange(1, HORIZON + 1) / LYAPUNOV_TIME
good = lyapunov_times[np.argmax(errors > 0.1)]

fig, (distance, attractor) = plt.subplots(1, 2, figsize=(10, 4))
distance.semilogy(lyapunov_times, errors, label='forecast error')
distance.axhline(0.1, color='0.6', linestyle='--', label='10% of the attractor size')
distance.set_xlabel('Lyapunov times')
distance.set_ylabel('error / attractor size')
distance.set_title(f'The forecast holds for {good:.1f} Lyapunov times')
distance.legend()
attractor.plot(truth[:, 0], truth[:, 2], color='0.7', linewidth=0.6, label='true flow')
attractor.plot(predicted[:, 0], predicted[:, 2], linewidth=0.6, label='forecast')
attractor.set_xlabel('x')
attractor.set_ylabel('z')
attractor.set_title('The forecast stays on the butterfly')
attractor.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the reservoir keeps the lags of every variable, clones, and
# forecasts the reference values.


STEP = 0.025


LYAPUNOV_TIME = 1 / 0.9056


VARIABLES = ['x', 'y', 'z']


def _lorenz_samples(samples=3000, step=STEP, method='RK23', tolerances=(1e-3, 1e-6)):
    """Return samples of the Lorenz flow on its attractor, by the integrator of Gauthier et al.

    by default.
    """

    def rate(_, values):
        """Return the Lorenz rates."""
        return [
            10.0 * (values[1] - values[0]),
            values[0] * (28.0 - values[2]) - values[1],
            values[0] * values[1] - 8.0 / 3.0 * values[2],
        ]

    times = step * np.arange(samples + 400)
    rtol, atol = tolerances
    found = solve_ivp(rate, (0.0, times[-1]), [1.0, 1.0, 1.0], t_eval=times, method=method, rtol=rtol, atol=atol)
    return found.y.T[400:]


def _forecast(system, steps, names=VARIABLES):
    """Return the variables of a run of the system, one row per step after the first."""
    trajectory = system.prepare().simulate(horizon=steps)
    return np.column_stack([trajectory.get_values(f'reservoir.{name}') for name in names])[1:]


def _identified(values, steps, names=VARIABLES, **settings):
    """Return the variables of a run of the system that `identify` fits with a next-generation reservoir."""
    times = np.arange(len(values), dtype=float)
    data = {name: (times, values[:, index]) for index, name in enumerate(names)}
    result = identify(data, method='reservoir', method_params=settings, validation=0.0)
    trajectory = result['system'].prepare().simulate(horizon=steps)
    return np.column_stack([trajectory.get_values(f'surrogate.{name}') for name in result['states'][: len(names)]])[1:]


check_system(NextGenerationReservoirSystem())

# The forecast stays within 10% of the attractor size for at least one Lyapunov time.
values = _lorenz_samples()
trained = 402
horizon = round(LYAPUNOV_TIME / STEP)
system = NextGenerationReservoirSystem(series=values[: trained + 1], step=STEP)
errors = np.linalg.norm(_forecast(system, horizon) - values[trained + 1 : trained + horizon + 1], axis=1)
assert errors.max() < 0.1 * np.ptp(values, axis=0).max()

# The forecast of the system agrees with that of the system `identify` fits within 1e-6.
values = _lorenz_samples()[:403]
horizon = round(LYAPUNOV_TIME / STEP)
expected = _identified(values, horizon, ridge=2.5e-6, standardize=False)
forecast = _forecast(NextGenerationReservoirSystem(series=values, step=STEP), horizon)
assert np.abs(forecast - expected).max() < 1e-6 * np.ptp(values, axis=0).max()

# The monomials of the readout stay in the order of the fitted node for three samples of two series.
times = 0.1 * np.arange(400.0)
values = np.column_stack([np.sin(times), np.cos(1.3 * times)])
expected = _identified(values, 20, ['u', 'w'], delay=3, order=3, ridge=1e-6)
system = NextGenerationReservoirSystem(
    series=values,
    variables=['u', 'w'],
    delay=3,
    order=3,
    ridge=1e-6,
    standardize=True,
)
assert np.abs(_forecast(system, 20, ['u', 'w']) - expected).max() < 1e-6

# An accurate series diverges under the small ridge on raw features and forecasts when standardized.
values = _lorenz_samples(method='DOP853', tolerances=(1e-10, 1e-10))
trained = 402
horizon = round(LYAPUNOV_TIME / STEP)
truth = values[trained + 1 : trained + horizon + 1]
limit = 0.1 * np.ptp(values, axis=0).max()
standardized = NextGenerationReservoirSystem(series=values[: trained + 1], standardize=True)
assert np.linalg.norm(_forecast(standardized, horizon) - truth, axis=1).max() < limit
forecast = _identified(values[: trained + 1], horizon, ridge=2.5e-6, standardize=False)
assert not np.linalg.norm(forecast - truth, axis=1).max() < limit

# The states are the variables and `delay - 1` lags of each, starting at the end of the series.
values = _lorenz_samples()[:400]
system = NextGenerationReservoirSystem(series=values, delay=3).prepare().system_
element = system.elements[0]
assert np.isclose(element.values['x'], values[-1, 0])
assert np.allclose([element.values['x[-1]'], element.values['x[-2]']], values[[-2, -3], 0])
assert [interaction.label for interaction in system.interactions] == VARIABLES
system.prepare()
assert system.states_[:3] == ('reservoir.x', 'reservoir.x[-1]', 'reservoir.x[-2]')
assert 'reservoir.x[-2]' in system.equations_['reservoir.x']
trajectory = system.simulate(horizon=2)
assert np.isclose(trajectory.get_values('reservoir.x_lag1')[1], values[-1, 0])
assert np.isclose(trajectory.get_values('reservoir.x_lag2')[2], values[-1, 0])

# The default system fits the flow it builds and keeps its forecast on the attractor.
trajectory = NextGenerationReservoirSystem(random_state=0).prepare().simulate(horizon=np.arange(201))
assert np.ptp(trajectory.get_values('reservoir.z')) > 20.0
assert np.abs(trajectory.get_values('reservoir.x')).max() < 40.0
assert isinstance(NextGenerationReservoirSystem(samples=400).prepare().system_, System)

# A clone keeps the values of the variables and of their lags.
values = np.sin(0.1 * np.arange(200.0))[:, None]
element = clone(NextGenerationReservoirSystem(series=values, variables=['v'])).prepare().system_.elements[0]
assert element.values.keys() == {'v', 'v[-1]'}
assert np.allclose([element.values['v'], element.values['v[-1]']], [values[-1, 0], values[-2, 0]])

# Test a forecast against the values recorded before the element moved to declared states.
values = np.sin(0.1 * np.arange(200.0))[:, None]
system = NextGenerationReservoirSystem(series=values, variables=['v'])
trajectory = system.prepare().simulate(horizon=np.arange(21.0))
last = [float(np.ravel(trajectory.get_values(path))[-1]) for path in ('reservoir.v', 'reservoir.v_lag1')]
assert np.allclose(last, [0.09103560049023797, 0.18999621778271003], rtol=1e-9, atol=0)
