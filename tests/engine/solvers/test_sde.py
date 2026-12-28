"""Test the solver of stochastic differential equations."""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.engine.backends import BaseBackend, NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import SDESolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role, Step, WienerProcess

from ...conftest import _horizon


def _gbm_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the drift `mu * S` and the noise `sigma * S dW` of the price."""
    price = s.get_value('s.price')
    return [
        DynamicLaw(target=price, rate=s.get_value('mu') * price),
        DynamicLaw(target=price, noise=s.get_value('sigma') * price),
    ]


def _gbm(*, price: float = 1.0, mu: float = 0.05, sigma: float = 0.2, backend: BaseBackend | str = 'auto') -> System:
    """Return the price `s.price` of an asset that follows geometric Brownian motion."""
    gbm = Interaction('gbm', roles={'target': 's'}, constants={'mu': mu, 'sigma': sigma}, laws=_gbm_laws)
    return System(components=[Element('s', values={'price': price}), gbm], backend=backend)


class DriveInteraction(Interaction):
    """Unit noise on two elements from the two processes of Wiener processes."""

    def __init__(self, label: str, *, first: Role, second: Role, noise: WienerProcess) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of both elements."""
        super()._prepare(context)
        dw = context.get_value('noise').dW
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context.get_value(f'{self.first}.n'), noise=1.0, noise_params={'process': dw[0]}),
            DynamicLaw(target=context.get_value(f'{self.second}.n'), noise=1.0, noise_params={'process': dw[1]}),
        ]


def _correlated(covariance: npt.ArrayLike, backend: object) -> System:
    """Return two holdings driven by Wiener processes of a covariance."""
    noise = ('market', 2, covariance)
    return System(
        components=[
            Element('a', values={'n': 0.0}),
            Element('b', values={'n': 0.0}),
            DriveInteraction('drive', first='a', second='b', noise=noise),
        ],
        solver=SDESolver(dt=1.0),
        backend=backend,
    )


@pytest.mark.slow
def test_euler_maruyama_without_noise_matches_ode():
    """Test that zero noise reduces Euler-Maruyama to the deterministic solution."""
    problem = _gbm(price=1.0, mu=1.0, sigma=0.0).prepare()._problem
    stepper = SDESolver(dt=1e-4)
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))
    state = stepper.apply(Step(0.0, problem.initial_state, problem.initial_constants, 1.0)).state_
    assert state[0] == pytest.approx(np.e, rel=1e-3)


def test_euler_maruyama_nonpositive_dt_raises_error():
    """Test that the internal step must be positive."""
    problem = _gbm().prepare()._problem
    with pytest.raises(ValidationError, match=r'dt of SDESolver is 0\.0'):
        SDESolver(dt=0.0).prepare(dataclasses.replace(problem, random_state=np.random.default_rng(0)))


def test_euler_maruyama_same_seed_on_both_backends():
    """Test that geometric Brownian motion from 0.1 to 0.4 takes three steps on both backends and ends equal."""
    states = []
    for backend in (NumpyBackend(), NumbaBackend()):
        problem = _gbm(price=100.0, backend=backend).prepare()._problem
        rng = np.random.default_rng(0)
        stepper = SDESolver(dt=0.1)
        stepper.prepare(dataclasses.replace(problem, random_state=rng))
        states.append(stepper.apply(Step(0.1, problem.initial_state, problem.initial_constants, 0.4)).state_)
        three_steps = np.random.default_rng(0)
        for _ in range(3):
            three_steps.normal(0.0, 0.1, size=1)
        assert rng.bit_generator.state == three_steps.bit_generator.state
    np.testing.assert_allclose(states[0], states[1], rtol=1e-12)


def _common_noise(s):
    """Return the noise of both values of the pair from one process."""
    return [
        DynamicLaw(target=s.get_value('pair.x'), noise=1.0, noise_params={'process': 'common'}),
        DynamicLaw(target=s.get_value('pair.y'), noise=1.0, noise_params={'process': 'common'}),
    ]


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend], ids=['numpy', 'numba'])
@pytest.mark.parametrize('method', ['euler-maruyama', 'heun'])
def test_shared_process_keeps_difference(backend, method):
    """Test that one process driving two states keeps their difference at every frame, with correlation 1."""
    system = System(
        components=[
            Element('pair', values={'x': 1.0, 'y': 1.0}),
            Interaction('noise', roles={'target': 'pair'}, laws=_common_noise),
        ],
        solver=SDESolver(method=method, dt=0.01),
        backend=backend(),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=_horizon(5, 0.1))
    np.testing.assert_array_equal(trajectory.get_values('pair.x'), trajectory.get_values('pair.y'))
    assert np.corrcoef(trajectory.get_values('pair.x'), trajectory.get_values('pair.y'))[0, 1] == pytest.approx(1.0)


@pytest.mark.slow
@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend], ids=['numpy', 'numba'])
def test_correlated_increments_reproduce_covariance(backend):
    """Test that the frame increments of two states driven by Wiener processes have its covariance within 0.1."""
    covariance = [[1.0, 0.6], [0.6, 2.0]]
    trajectory = (
        _correlated(covariance, backend()).set_params(random_state=0).prepare().simulate(horizon=np.arange(10001.0))
    )
    increments = np.diff(np.stack([trajectory.get_values('a.n'), trajectory.get_values('b.n')]), axis=1)
    np.testing.assert_allclose(np.cov(increments), covariance, atol=0.1)


def test_shared_stratonovich_process_has_exact_mean():
    """Test that `dX = s Y o dW`, `dY = s X o dW` on one process has the mean `(X0 + Y0) exp(s^2 / 2)` at time 1."""
    sigma = 0.5

    def cross_noise(s):
        """Return the noise of each value driven by the other one."""
        x, y = s.target.x, s.target.y
        return [
            DynamicLaw(target=x, noise=sigma * y, noise_params={'convention': 'stratonovich', 'process': 'common'}),
            DynamicLaw(target=y, noise=sigma * x, noise_params={'convention': 'stratonovich', 'process': 'common'}),
        ]

    system = System(
        components=[
            Element('crosses', values={'x': np.ones(4000), 'y': np.full(4000, 0.5)}, n_members=4000),
            Interaction('noise', roles={'target': 'crosses'}, laws=cross_noise),
        ],
        solver=SDESolver(dt=0.01),
        random_state=0,
    )
    state = system.prepare().simulate(horizon=np.arange(2.0)).states[-1]
    totals = state[:4000] + state[4000:]
    error = totals.std() / math.sqrt(totals.size)
    assert abs(totals.mean() - 1.5 * math.exp(sigma**2 / 2)) < 2 * error
