"""Test the `_identify` module of `skcomplex.core.experiments`."""

import math
from typing import Annotated

import numpy as np
import pytest
import scipy.linalg
from sage.all__sagemath_symbolics import RealSet
from sklearn.metrics import max_error
from sklearn.preprocessing import PolynomialFeatures

from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.solvers import ScipyODESolver
from skcomplex.core.enums import FormKind
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import identify
from skcomplex.core.systems import System
from skcomplex.systems.biology.ecology import LotkaVolterraSystem
from skcomplex.systems.mathematics.dynamical_systems import LorenzSystem

from ...conftest import _horizon

MATRIX = np.asarray([[-0.1, 2.0, 0.0], [-2.0, -0.3, 0.5], [0.0, 0.0, -0.5]])
DRIVEN = np.asarray([[-0.1, 1.0], [-1.0, -0.2]])
DRIVE = np.asarray([0.0, 1.0])
STEP = 0.1
NAMES = ['linear.x', 'linear.y', 'linear.z']
LORENZ_TERMS = {
    (0, 'x'): -10.0,
    (0, 'y'): 10.0,
    (1, 'x'): 28.0,
    (1, 'y'): -1.0,
    (1, 'x z'): -1.0,
    (2, 'z'): -8 / 3,
    (2, 'x y'): 1.0,
}
LYAPUNOV_TIME = 1 / 0.906
LORENZ_STEP = 0.025
TRANSIENT = 5.0

pytestmark = pytest.mark.extra('learning')


class DrivenElement(Element):
    """Linear element driven by an input between -1 and 1."""

    def __init__(self, label: str, *, x=1.0, y=0.0, u: Annotated[float, RealSet.closed(-1, 1)] = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.u = u


def _linear_laws(s):
    """Return the rate laws `dx/dt = A x` of the linear element."""
    x, y, z = s.target.x, s.target.y, s.target.z
    return [
        RateLaw(x, float(MATRIX[0, 0]) * x + float(MATRIX[0, 1]) * y),
        RateLaw(y, float(MATRIX[1, 0]) * x + float(MATRIX[1, 1]) * y + float(MATRIX[1, 2]) * z),
        RateLaw(z, float(MATRIX[2, 2]) * z),
    ]


def _driven_laws(s):
    """Return the rate laws of the driven element."""
    x, y, u = s.target.x, s.target.y, s.target.u
    return [
        RateLaw(x, float(DRIVEN[0, 0]) * x + float(DRIVEN[0, 1]) * y + float(DRIVE[0]) * u),
        RateLaw(y, float(DRIVEN[1, 0]) * x + float(DRIVEN[1, 1]) * y + float(DRIVE[1]) * u),
    ]


def _held_input(seed):
    """Return a random piecewise-constant input, held over every 5 samples."""
    values = _held_values(seed)
    return lambda t: float(values[round(t / STEP + 1e-9) // 5])


def _driven_runs():
    """Return runs of the driven element under different random inputs, from different states."""
    solver = ScipyODESolver(method='DOP853', rtol=1e-12, atol=1e-12)
    return [
        System(
            elements=[DrivenElement('driven', x=start)],
            interactions=[Interaction('drive', roles={'target': 'driven'}, laws=_driven_laws)],
            solver=solver,
        )
        .prepare()
        .simulate(horizon=np.arange(201) * STEP, data={'driven.u': _held_data(seed, 20.0)['u']})
        for seed, start in enumerate((1.0, -2.0, 0.5))
    ]


def _one_sample_map():
    """Return the matrices of the map over one sample of the driven element under a held input."""
    block = np.zeros((3, 3))
    block[:2, :2] = DRIVEN
    block[:2, 2] = DRIVE
    flow = scipy.linalg.expm(block * STEP)
    return flow[:2, :2], flow[:2, 2:]


def _linear_trajectory():
    """Return a trajectory of the linear system `dx/dt = A x`, sampled every 0.05 for 10 time units."""
    solver = ScipyODESolver(method='DOP853', rtol=1e-12, atol=1e-12)
    system = System(
        elements=[Element('linear', values={'x': 1.0, 'y': 0.5, 'z': -1.0})],
        interactions=[Interaction('flow', roles={'target': 'linear'}, laws=_linear_laws)],
        solver=solver,
    )
    return system.prepare().simulate(horizon=_horizon(10, 0.05))


def _lorenz_trajectory():
    """Return a noise-free trajectory of the Lorenz system, sampled every 0.002 for 10 time units."""
    solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)
    return LorenzSystem(solver=solver).prepare().simulate(horizon=_horizon(10, 0.002))


def _lorenz_samples():
    """Return samples of the Lorenz attractor every 0.025 for 42 Lyapunov times after a transient."""
    solver = ScipyODESolver(method='DOP853', rtol=1e-9, atol=1e-9)
    until = TRANSIENT + 42 * LYAPUNOV_TIME
    trajectory = (
        LorenzSystem(solver=solver).prepare().simulate(horizon=np.arange(0.0, until + LORENZ_STEP / 2, LORENZ_STEP))
    )
    values = np.column_stack([trajectory.get_values(f'lorenz.{name}') for name in 'xyz'])
    return values[round(TRANSIENT / LORENZ_STEP) :]


def _sine_values():
    """Return two phases of a sine wave sampled at unit steps, one column per phase."""
    times = np.arange(600.0)
    return np.column_stack([np.sin(0.1 * times), np.cos(0.1 * times)])


def _damped_rotation():
    """Return a damped rotation of two variables, sampled every 0.05."""
    times = 0.05 * np.arange(200.0)
    return np.column_stack([np.exp(-0.5 * times) * np.cos(2 * times), np.exp(-0.5 * times) * np.sin(2 * times)])


def _data(values, labels=None, dt=1.0):
    """Return arrays as data over `time`, one variable per column, or a list of data for a list or a 3-D array."""
    if isinstance(values, list) or np.ndim(values) == 3:
        return [_data(run, labels, dt) for run in values]
    columns = np.asarray(values, dtype=float).reshape(len(values), -1)
    names = labels if labels is not None else [str(index) for index in range(columns.shape[1])]
    times = np.arange(len(columns)) * dt
    return {name: (times, columns[:, index]) for index, name in enumerate(names)}


def _held_values(seed):
    """Return the values of a random piecewise-constant input, one per block of 5 samples."""
    return np.random.default_rng(seed).uniform(-1.0, 1.0, 200)


def _held_data(seed, until):
    """Return the drive data of a random piecewise-constant input, changing every 5 samples up to `until`."""
    times = np.arange(0.0, until + STEP / 2, 5 * STEP)
    return {'u': (times, _held_values(seed)[: len(times)])}


def _run(result, until, dt=None, initial=None):
    """Return the states of a run of the identified system, one column per state and one row per frame."""
    names = [f'surrogate.{name}' for name in result['states']]
    initial_state = None if initial is None else dict(zip(names, map(float, initial), strict=True))
    horizon = until if dt is None else np.arange(round(until / dt) + 1) * dt
    trajectory = result['system'].prepare(initial_state).simulate(horizon=horizon)
    return np.column_stack([np.ravel(trajectory.get_values(name)) for name in names])


def _last_values(result, states, until, dt):
    """Return the last values of states of a run of the identified system from its start."""
    trajectory = result['system'].prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return [float(np.ravel(trajectory.get_values(f'surrogate.{state}'))[-1]) for state in states]


def _max_error_of_values(observed, predicted):
    """Return the largest error of every value, the `max_error` of scikit-learn over the flattened values."""
    return max_error(np.ravel(observed), np.ravel(predicted))


def _fit_labels(labels, dt=0.1):
    """Return the mode decomposition of decaying series of the given variables, sampled every `dt`."""
    times = np.arange(30) * dt
    values = np.exp(-np.outer(times, np.arange(1, len(labels) + 1)))
    return identify(_data(values, labels, dt=dt), method='dmd')


def _logistic_iterates(size: int = 300) -> np.ndarray:
    """Return iterates of the logistic map `x <- 3.7 x (1 - x)` from 0.3."""
    values = np.empty(size)
    values[0] = 0.3
    for t in range(size - 1):
        values[t + 1] = 3.7 * values[t] * (1 - values[t])
    return values


def test_identify_sindy_rediscovers_lorenz():
    """Test that SINDy recovers the seven terms of the Lorenz system with coefficients within 1%."""
    result = identify(_lorenz_trajectory())
    found = {
        (row, feature): value
        for row, values in enumerate(result['coefficients'])
        for feature, value in zip(result['features'], values, strict=True)
        if value
    }
    assert set(found) == set(LORENZ_TERMS)
    assert all(abs(found[term] / value - 1) < 0.01 for term, value in LORENZ_TERMS.items())


def test_identify_sindy_system_prepares_as_differential_equations():
    """Test that the system of SINDy prepares as differential equations, gets an ODE solver, and follows the run."""
    trajectory = _lorenz_trajectory()
    result = identify(trajectory)
    prepared = result['system'].prepare()
    assert prepared.form_ == FormKind.ODE
    assert isinstance(prepared.solver_, ScipyODESolver)
    run = prepared.simulate(horizon=_horizon(0.5, 0.002))
    assert np.allclose(run.get_values('surrogate.x'), trajectory.get_values('lorenz.x')[:251], atol=0.05)
    assert result['score_r2'] > 0.999


def test_identify_sindy_fits_an_array():
    """Test that SINDy fits the columns of an array with a degree-one library."""
    times = np.arange(0.0, 2.0, 0.001)
    result = identify(_data(np.exp(-2 * times), ['decay.n'], dt=0.001), method_params={'degree': 1})
    assert result['features'] == ['1', 'n']
    assert result['coefficients'].round(3).tolist() == [[0.0, -2.0]]
    assert result['labels'] == ['decay.n']
    assert result['states'] == ['n']


def test_identify_sindy_system_continues_lotka_volterra():
    """Test that the system of SINDy run from the last sample continues a Lotka-Volterra run for 50 steps."""
    solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)
    trajectory = LotkaVolterraSystem(solver=solver).prepare().simulate(horizon=_horizon(20, 0.01))
    names = ['prey.x', 'predators.x']
    values = np.column_stack([trajectory.get_values(name) for name in names])
    result = identify(_data(values[:1001], names, dt=0.01), method_params={'threshold': 0.01})
    assert isinstance(result['system'], System)
    forecast = _run(result, 0.5, 0.01, values[1000])[1:]
    assert np.allclose(forecast, values[1001:1051], rtol=0.01)


def test_identify_sindy_keeps_its_reference_values():
    """Test the run of the system of SINDy against the values recorded before it became an experiment."""
    result = identify(_data(_damped_rotation(), ['x', 'y'], dt=0.05), method_params={'degree': 1, 'threshold': 0.01})
    assert _last_values(result, ['x', 'y'], 1.0, 0.01) == pytest.approx(
        [-0.25163852889586635, 0.5533559045838776],
        rel=1e-9,
    )


def test_identify_dmd_recovers_linear_eigenvalues():
    """Test that the continuous eigenvalues of DMD equal those of the system matrix within 1e-6."""
    result = identify(_linear_trajectory(), method='dmd')
    expected = np.sort_complex(np.linalg.eigvals(MATRIX))
    assert np.abs(np.sort_complex(result['eigenvalues']) - expected).max() < 1e-6
    assert np.allclose(result['generator'], MATRIX, atol=1e-6)


def test_identify_dmd_system_prepares_as_differential_equations():
    """Test that the system of DMD prepares as differential equations with an ODE solver and runs as the series."""
    trajectory = _linear_trajectory()
    result = identify(trajectory, method='dmd')
    prepared = result['system'].prepare()
    assert prepared.form_ == FormKind.ODE
    assert isinstance(prepared.solver_, ScipyODESolver)
    solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-10)
    run = result['system'].set_params(solver=solver).prepare().simulate(horizon=_horizon(10, 0.05))
    assert np.allclose(run.get_values('surrogate.y'), trajectory.get_values('linear.y'), atol=1e-6)


def test_identify_dmd_system_continues_the_trajectory():
    """Test that the system of DMD run from the last sample continues the trajectory."""
    trajectory = _linear_trajectory()
    values = np.column_stack([trajectory.get_values(name)[:101] for name in NAMES])
    result = identify(_data(values, NAMES, dt=0.05), method='dmd')
    assert result['labels'] == NAMES
    assert result['states'] == ['x', 'y', 'z']
    forecast = _run(result, 2.5, 0.05, values[-1])[1:]
    assert np.allclose(forecast[:, 2], trajectory.get_values('linear.z')[101:151], atol=1e-6)


def test_identify_scores_the_held_out_samples():
    """Test that the scores of a linear system are perfect, and NaN when no sample is held out."""
    result = identify(_linear_trajectory(), method='dmd')
    assert result['score_r2'] == pytest.approx(1.0, abs=1e-10)
    assert result['score_rmse'] < 1e-8
    assert result['score_mae'] < 1e-8
    assert math.isnan(identify(_linear_trajectory(), method='dmd', validation=0.0)['score_r2'])


def test_identify_takes_metrics_by_name():
    """Test that `scoring` takes metrics of scikit-learn by name, and rejects what is no dict of functions."""
    result = identify(_linear_trajectory(), method='dmd', scoring={'worst': _max_error_of_values})
    assert [name for name in result if name.startswith('score_')] == ['score_worst']
    assert result['score_worst'] < 1e-8
    with pytest.raises(ValidationError, match='identify has scoring'):
        identify(_linear_trajectory(), method='dmd', scoring=['r2'])


def test_identify_dmd_rank_truncates_modes():
    """Test that a rank keeps that many modes."""
    result = identify(_linear_trajectory(), method='dmd', method_params={'rank': 2})
    assert result['modes'].shape == (3, 2)
    assert result['eigenvalues'].shape == (2,)


def test_identify_dmd_dictionary_lifts_observables():
    """Test that extended DMD runs on the observables of a dictionary, which become the states of the system."""
    result = identify(
        _linear_trajectory(),
        method='dmd',
        method_params={'dictionary': PolynomialFeatures(2, include_bias=False)},
        variables=['linear.x', 'linear.y'],
    )
    assert result['labels'] == ['linear.x', 'linear.y', 'linear.x^2', 'linear.x linear.y', 'linear.y^2']
    assert result['states'] == ['x', 'y', 'x_2', 'x_y', 'y_2']
    assert result['system'].prepare().states_ == tuple(f'surrogate.{name}' for name in result['states'])


def test_identify_fits_several_runs():
    """Test that DMD fits the pairs of several runs of the same system, given as a list or a 3-D array."""
    times = np.arange(0.0, 5.0, 0.1)
    runs = [(start * np.exp(-0.5 * times))[:, None] for start in (1.0, -2.0)]
    result = identify(_data(runs, ['x'], dt=0.1), method='dmd')
    stacked = identify(_data(np.stack(runs), ['x'], dt=0.1), method='dmd')
    assert stacked['eigenvalues'].tolist() == result['eigenvalues'].tolist()
    assert result['eigenvalues'].real.round(8).tolist() == [-0.5]
    assert result['system'].elements[0].values['x'] == 1.0


def test_identify_rejects_runs_of_other_variables():
    """Test that runs of different variables raise an error."""
    with pytest.raises(ValidationError, match='same variables'):
        identify([_linear_trajectory(), _data(np.zeros((10, 3)))], method='dmd')


def test_identify_rejects_no_run():
    """Test that an empty list of runs raises an error."""
    with pytest.raises(ValidationError, match='No series'):
        identify([], method='dmd')


def test_identify_rejects_a_validation_share_of_one():
    """Test that a validation share outside `[0, 1)` raises an error."""
    with pytest.raises(ValidationError, match='validation share'):
        identify(_data(np.zeros((10, 2))), validation=1.0)


def test_identify_rejects_an_unknown_method_and_setting():
    """Test that an unknown method and a setting of another method raise errors naming them."""
    with pytest.raises(ValidationError, match="method='koopman'"):
        identify(_data(np.zeros((10, 2))), method='koopman')
    with pytest.raises(ValidationError, match='degree'):
        identify(_data(np.zeros((10, 2))), method='dmd', method_params={'degree': 2})


def test_identify_dmd_recovers_the_map_with_an_input():
    """Test that the operator and the input matrix equal the one-sample map of a linear system within 1e-6."""
    result = identify(
        _driven_runs(),
        method='dmd',
        method_params={'inputs': ['driven.u']},
        variables=['driven.x', 'driven.y'],
        validation=0.0,
    )
    operator, input_matrix = _one_sample_map()
    assert result['states'] == ['x', 'y']
    assert result['inputs'] == ['u']
    assert np.abs(result['operator'] - operator).max() < 1e-6
    assert np.abs(result['input_matrix'] - input_matrix).max() < 1e-6


def test_identify_dmd_system_with_an_input_follows_drive_data():
    """Test that the system records an input given as drive data at every frame and its states follow the map."""
    result = identify(
        _driven_runs(),
        method='dmd',
        method_params={'inputs': ['driven.u']},
        variables=['driven.x', 'driven.y'],
        validation=0.0,
    )
    schedule = _held_input(7)
    solver = ScipyODESolver(method='DOP853', rtol=1e-11, atol=1e-11)
    prepared = result['system'].set_params(solver=solver).prepare()
    run = prepared.simulate(horizon=np.arange(51) * STEP, data={'surrogate.u': _held_data(7, 5.0)['u']})
    recorded = run.get_values('surrogate.u')
    assert np.allclose(recorded, [schedule(time) for time in run.times])
    states = np.column_stack([run.get_values('surrogate.x'), run.get_values('surrogate.y')])
    predicted = states[:-1] @ result['operator'].T + recorded[:-1, None] @ result['input_matrix'].T
    assert np.abs(states[1:] - predicted).max() < 1e-6


def test_identify_dmd_bounds_inputs_by_the_samples():
    """Test that an input is a parameter whose allowed values are its range in the samples, scored on held samples."""
    result = identify(
        _driven_runs(),
        method='dmd',
        method_params={'inputs': ['driven.u']},
        variables=['driven.x', 'driven.y'],
    )
    joined = np.concatenate([run.get_values('driven.u') for run in _driven_runs()])
    lower, upper = joined.min(), joined.max()
    assert result['system'].prepare().parameters_ == ('surrogate.u',)
    assert result['score_rmse'] < 1e-6
    outside = result['system'].set_params(surrogate__values={'x': 0.0, 'y': 0.0, 'u': 2 * upper - lower})
    with pytest.raises(ValidationError, match=r'surrogate\.u .* is not in its domain'):
        outside.prepare()


def test_identify_dmd_input_with_dictionary_excludes_the_input():
    """Test that the dictionary computes the observables of the variables that are not inputs."""
    result = identify(
        _driven_runs(),
        method='dmd',
        method_params={'inputs': ['driven.u'], 'dictionary': PolynomialFeatures(2, include_bias=False)},
        variables=['driven.x', 'driven.y'],
    )
    assert result['states'] == ['x', 'y', 'x_2', 'x_y', 'y_2']
    assert result['input_matrix'].shape == (5, 1)
    assert result['system'].prepare().parameters_ == ('surrogate.u',)


def test_identify_dmd_input_rank_truncates_modes():
    """Test that a rank keeps that many modes of the map with inputs."""
    result = identify(
        _driven_runs(),
        method='dmd',
        method_params={'rank': 1, 'inputs': ['driven.u']},
        variables=['driven.x', 'driven.y'],
    )
    assert result['modes'].shape == (2, 1)


def test_identify_dmd_rejects_an_input_outside_the_variables():
    """Test that an input that the series lacks raises an error naming it."""
    with pytest.raises(ValidationError, match=r'linear\.q'):
        identify(_linear_trajectory(), method='dmd', method_params={'inputs': ['linear.q']})


def test_identify_rejects_variables_the_data_lack():
    """Test that variables the data do not hold raise an error naming them."""
    with pytest.raises(ValidationError, match='no variable z'):
        identify(_data(np.zeros((10, 2)), ['x', 'y']), variables=['x', 'z'])


def test_identify_reads_the_spacing_of_a_trajectory_dataset():
    """Test that a trajectory converted to a dataset gives its frame spacing to the fit."""
    result = identify(_linear_trajectory().to_dataset(), method='dmd')
    operator = scipy.linalg.expm(np.array([[-0.5, 1.0, 0.0], [-1.0, -0.5, 0.0], [0.0, 0.0, -0.2]]) * 0.05)
    assert result['operator'].shape == operator.shape


def test_identify_rejects_uneven_times():
    """Test that a series at uneven times raises an error that names the run and the method."""
    data = {'x': ([0.0, 1.0, 3.0], [1.0, 0.5, 0.1])}
    with pytest.raises(ValidationError, match=r"run 0 .* 'dmd'"):
        identify(data, method='dmd')


def test_identify_rejects_data_without_time():
    """Test that data with no `time` coordinate raise an error."""
    with pytest.raises(ValidationError, match='no `time` coordinate'):
        identify({'x': 1.0}, method='dmd')


def test_identify_dmd_names_an_input_apart_from_the_states():
    """Test that an input with the last part of the name of a state gets a name of its own."""
    values = np.random.default_rng(0).normal(size=(50, 2))
    result = identify(_data(values, ['a.x', 'b.x']), method='dmd', method_params={'inputs': ['b.x']})
    assert result['inputs'] == ['x_input']


@pytest.mark.parametrize(
    ('labels', 'states'),
    [
        (['a.x', 'b.y'], ['x', 'y']),
        (['a.x', 'b.x'], ['a_x', 'b_x']),
        (['cells.n[0]', 'cells.n[1]'], ['n_0', 'n_1']),
        (['lambda', 'label'], ['lambda_', 'label_']),
        (['values'], ['values_']),
        (['0', '1'], ['v_0', 'v_1']),
    ],
)
def test_identify_names_states_after_variables(labels, states):
    """Test that the states take the last part of every label, or the whole label where those clash."""
    assert _fit_labels(labels)['states'] == states


def test_identify_dmd_keeps_its_reference_values():
    """Test the run of the system of DMD against the values recorded before it became an experiment."""
    result = identify(_data(_damped_rotation(), ['x', 'y'], dt=0.05), method='dmd')
    assert _last_values(result, ['x', 'y'], 1.0, 0.01) == pytest.approx(
        [-0.25240559441454513, 0.5515162392689774],
        rel=1e-9,
    )


def test_identify_reservoir_forecasts_lorenz_for_a_lyapunov_time():
    """Test that a next-generation reservoir fitted to 40 Lyapunov times forecasts within 10% for one of them."""
    values = _lorenz_samples()
    trained = round(40 * LYAPUNOV_TIME / LORENZ_STEP)
    horizon = round(LYAPUNOV_TIME / LORENZ_STEP)
    result = identify(_data(values[: trained + 1], ['x', 'y', 'z'], dt=LORENZ_STEP), method='reservoir')
    forecast = _run(result, horizon)[1:, :3]
    errors = np.linalg.norm(forecast - values[trained + 1 : trained + horizon + 1], axis=1)
    assert errors.max() < 0.1 * np.ptp(values, axis=0).max()


def test_identify_reservoir_runs_under_discrete_time():
    """Test that the system of a reservoir prepares as a discrete map whose steps apply the readout once each."""
    result = identify(_data(_sine_values(), ['x', 'y']), method='reservoir')
    prepared = result['system'].prepare()
    assert prepared.form_ == FormKind.DISCRETE
    run = prepared.simulate(horizon=10)
    assert np.allclose(run.get_values('surrogate.x')[1:], np.sin(0.1 * np.arange(600.0, 610.0)), atol=0.01)


def test_identify_reservoir_holds_memory_as_states():
    """Test that the states of the system are the variables and then the window of the reservoir."""
    result = identify(_data(_sine_values(), ['x', 'y']), method='reservoir', method_params={'delay': 3})
    assert result['states'] == ['x', 'y', *(f'memory_{index}' for index in range(6))]
    assert result['score_r2'] > 0.999


def test_identify_reservoir_echo_state_network_continues_a_sine():
    """Test that an echo state network continues a sine wave."""
    result = identify(
        _data(_sine_values(), ['x', 'y']),
        method='reservoir',
        method_params={'kind': 'echo_state', 'units': 100},
        validation=0.0,
        random_state=0,
    )
    assert len(result['states']) == 102
    expected = np.sin(0.1 * np.arange(600.0, 619.0))
    assert np.allclose(_run(result, 19)[1:, 0], expected, atol=0.05)


def test_identify_reservoir_rejects_an_unknown_kind():
    """Test that an unknown reservoir kind raises an error."""
    with pytest.raises(ValidationError, match='unknown'):
        identify(_data(np.zeros((10, 1))), method='reservoir', method_params={'kind': 'liquid'})


def test_identify_reservoir_rejects_series_shorter_than_the_warmup():
    """Test that series with no sample after the warmup raise an error."""
    with pytest.raises(ValidationError, match='warmup'):
        identify(_data(_sine_values(), ['x', 'y']), method='reservoir', method_params={'warmup': 600})


def test_identify_reservoir_reads_the_variables_as_they_are_without_standardizing():
    """Test that the setting leaves the mean at 0 and the scale at 1, and the system still follows a sine wave."""
    result = identify(_data(_sine_values(), ['u', 'v']), method='reservoir', method_params={'standardize': False})
    assert result['mean'].tolist() == [0.0, 0.0]
    assert result['scale'].tolist() == [1.0, 1.0]
    assert _run(result, 10)[-1, 0] == pytest.approx(np.sin(0.1 * 609), abs=0.01)


def test_identify_reservoir_keeps_its_reference_values():
    """Test the run of the system of a reservoir against the values recorded before it became an experiment."""
    result = identify(
        _data(_damped_rotation(), ['x', 'y'], dt=0.05),
        method='reservoir',
        method_params={'ridge': 1e-6},
        validation=0.0,
    )
    assert _last_values(result, ['x', 'y'], 10, 1) == pytest.approx(
        [-0.0024828568048470227, 0.004773226924693426],
        rel=1e-9,
    )


def test_identify_logs_its_scores_when_verbose(caplog):
    """Test that `verbose=1` logs the fit and the scores, and that the default logs nothing."""
    with caplog.at_level('INFO', logger='skcomplex'):
        identify(_data(_damped_rotation(), ['x', 'y'], dt=0.05), method='dmd')
    assert not caplog.records
    identify(_data(_damped_rotation(), ['x', 'y'], dt=0.05), method='dmd', verbose=1)
    assert any('scores r2' in record.getMessage() for record in caplog.records)


def test_identify_sindy_discrete_recovers_logistic_map():
    """Test that the discrete fit of SINDy recovers the logistic map `3.7 x - 3.7 x^2` and predicts its samples."""
    result = identify(_data(_logistic_iterates(), ['x']), method_params={'degree': 2, 'discrete': True})
    assert result['features'] == ['1', 'x', 'x^2']
    assert result['coefficients'] == pytest.approx(np.array([[0.0, 3.7, -3.7]]), abs=1e-6)
    assert result['score_r2'] > 0.999


def test_identify_sindy_discrete_runs_as_map():
    """Test that the system of the discrete fit prepares under discrete time and iterates the map once per step."""
    result = identify(_data(_logistic_iterates(), ['x']), method_params={'degree': 2, 'discrete': True})
    prepared = result['system'].prepare()
    assert prepared.form_ == FormKind.DISCRETE
    run = prepared.simulate(horizon=10)
    assert run.get_values('surrogate.x') == pytest.approx(_logistic_iterates(11), abs=1e-6)


def test_identify_sindy_continuous_unchanged():
    """Test that the continuous fit of SINDy on the logistic map keeps the rate law it fitted before."""
    result = identify(_data(_logistic_iterates(), ['x']), method_params={'degree': 2})
    assert result['coefficients'] == pytest.approx(np.array([[-0.484, 1.908, -1.603]]), abs=1e-3)
