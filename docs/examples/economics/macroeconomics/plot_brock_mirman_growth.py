"""
# Brock-Mirman stochastic growth

A representative household with logarithmic utility owns a firm whose productivity jumps between a low and a high
level. With full depreciation its optimal consumption is a fixed share `1 - alpha beta` of output, so capital follows
the map `K' = alpha beta z K^alpha` and fluctuates around a stationary distribution.
"""

# %%
# The economy starts with a capital of 0.2, `alpha = 1/3`, `beta = 0.95`, and a productivity of 0.9 or 1.1 that keeps
# its level with probability 0.9, for 200 periods. The default blueprint shows the capital and the regime.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class StochasticGrowthElement(Element):
    """Representative economy with capital and a productivity regime.

    The saving of `BrockMirmanGrowthSystem` holds the technology and the productivities of the regimes, and a Markov
    chain moves the regime.

    Args:
        label:
            The label of the economy.

        K:
            The capital.

        regime:
            The productivity regime, 0 for low and 1 for high.
    """

    def __init__(
        self,
        label: str,
        *,
        K: Annotated[float, RealSet.open(0, oo)] = 0.2,
        regime: Annotated[float, NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.K = K
        self.regime = regime


def _get_productivity(economy: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the productivity of the current regime of an economy, `z_low` or `z_high` of `rates`."""
    return rates.z_low + (rates.z_high - rates.z_low) * economy.regime


def _get_output(economy: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the output `z K^alpha` of an economy, with the technology of `rates`."""
    return _get_productivity(economy, rates) * economy.K**rates.alpha


def _get_consumption(economy: SimpleNamespace, rates: SimpleNamespace) -> Expression:
    """Return the optimal consumption `(1 - alpha beta) Y` of an economy, with the constants of `rates`."""
    return (1 - rates.alpha * rates.beta) * _get_output(economy, rates)


def _get_rates(s: SimpleNamespace) -> SimpleNamespace:
    """Return the constants of the saving that its laws read by path, as the namespace the helpers take."""
    return SimpleNamespace(**{name: s.get_value(name) for name in ('alpha', 'beta', 'z_low', 'z_high')})


def _observe_productivity(s: SimpleNamespace) -> Expression:
    """Return the productivity of the economy of the namespace of the system, with the constants of its saving."""
    return _get_productivity(s.economy, s.saving)


def _observe_output(s: SimpleNamespace) -> Expression:
    """Return the output of the economy of the namespace of the system, with the constants of its saving."""
    return _get_output(s.economy, s.saving)


def _observe_consumption(s: SimpleNamespace) -> Expression:
    """Return the consumption of the economy of the namespace of the system, with the constants of its saving."""
    return _get_consumption(s.economy, s.saving)


OBSERVABLES = (
    Observable('economy.productivity', _observe_productivity),
    Observable('economy.output', _observe_output),
    Observable('economy.consumption', _observe_consumption),
)


class BrockMirmanGrowthSystem(BaseSystem):
    """The Brock-Mirman economy.

    It is the optimal growth of a representative agent whose productivity is Markov. A representative consumer maximises
    `E_0 sum_t beta^t ln C_t` subject to `K_{t+1} = Y_t - C_t`, with full depreciation and the output
    `Y_t = z_t K_t^alpha` of a representative firm, whose productivity `z_t` follows a Markov chain. The solution is the
    linear consumption rule `C_t = (1 - alpha beta) Y_t`, `C = 0.68 Y` for `alpha = 1/3` and `beta = 0.95`, so the
    capital follows `K_{t+1} = alpha beta z_t K_t^alpha` and `ln K` is a stationary autoregression around
    `(ln(alpha beta) + E ln z) / (1 - alpha)`. This is the standard model that Caiani et al. (2016, Section 1.1.4, Eqs.
    1.3 to 1.9) compare with an agent-based economy. The source leaves the chain open, so the productivity takes two
    levels that stay with the probability `persistence`.

    The system has the capital `economy.K` and the regime `economy.regime`. The observables of the system are
    `economy.productivity`, `economy.output`, and `economy.consumption`.

    Args:
        K:
            The initial capital.

        alpha:
            The capital share of the technology.

        beta:
            The discount factor of the household.

        z_low:
            The low productivity.

        z_high:
            The high productivity.

        persistence:
            The probability that the productivity keeps its level from one period to the next.

        regime:
            The initial regime, 0 for the low and 1 for the high productivity.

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
        - Caiani et al. 2016 §1.1.4
        - Brock and Mirman 1972
    """

    _topics = ('optimal growth', 'representative agent', 'markov chain', 'productivity shocks', 'discrete map')

    def __init__(
        self,
        *,
        K: float = 0.2,
        alpha: float = 1 / 3,
        beta: float = 0.95,
        z_low: float = 0.9,
        z_high: float = 1.1,
        persistence: float = 0.9,
        regime: int = 0,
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
        self.K = K
        self.alpha = alpha
        self.beta = beta
        self.z_low = z_low
        self.z_high = z_high
        self.persistence = persistence
        self.regime = regime

    def _check(self) -> None:
        """Raise an error for a share, a discount factor, or a productivity the system cannot take.

        Raises:
            ValidationError:
                The capital share or the discount factor lies outside `(0, 1)`, or a productivity is not positive,
                named in the message.
        """
        super()._check()
        for name, value in (('alpha', self.alpha), ('beta', self.beta)):
            if not 0 < value < 1:
                error_msg = f'The {name} of the system {self.label!r} must lie in (0, 1), not {value!r}.'
                raise ValidationError(error_msg)
        for name, value in (('z_low', self.z_low), ('z_high', self.z_high)):
            if value <= 0:
                error_msg = f'The {name} of the system {self.label!r} must be positive, not {value!r}.'
                raise ValidationError(error_msg)

    @staticmethod
    def _draw_regime(regime: Expression, chain: Sequence[Sequence[float]]) -> Expression:
        """Return the next regime drawn from the row of the Markov chain that the current regime selects."""
        weights = [
            sum(where(regime == row, chain[row][column], 0) for row in range(len(chain)))
            for column in range(len(chain[0]))
        ]
        return draw('productivity', 'categorical', weights=weights)

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        chain = ((self.persistence, 1 - self.persistence), (1 - self.persistence, self.persistence))
        return System(
            self.label,
            components=[
                StochasticGrowthElement('economy', K=self.K, regime=self.regime),
                Interaction(
                    'saving',
                    constants={'alpha': self.alpha, 'beta': self.beta, 'z_low': self.z_low, 'z_high': self.z_high},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('economy.K'),
                            update=s.get_value('alpha')
                            * s.get_value('beta')
                            * _get_output(s.get_value('economy'), _get_rates(s)),
                        ),
                    ],
                ),
                Interaction(
                    'productivity',
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('economy.regime'),
                            update=self._draw_regime(s.get_value('economy.regime'), chain),
                        ),
                    ],
                ),
            ],
        )


SYSTEM = 'brock_mirman_growth'
ALPHA, BETA = 1 / 3, 0.95

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = BrockMirmanGrowthSystem().prepare().simulate(horizon=200, observers=[observer])
long_run = BrockMirmanGrowthSystem().prepare().simulate(horizon=5000)

# %%
# Consumption rule and the stationary capital
# -------------------------------------------
# Consumption should be `0.68` of output in every period, and `ln K` should average
# `(ln(alpha beta) + E ln z) / (1 - alpha)` over a long run, between the steady states of the two productivities.

fig, (rule, stationary) = plt.subplots(1, 2, figsize=(10, 4))
rule.plot(trajectory.get_values('economy.output'), trajectory.get_values('economy.consumption'), 'o', ms=3)
outputs = np.linspace(0, trajectory.get_values('economy.output').max(), 2)
rule.plot(outputs, (1 - ALPHA * BETA) * outputs, 'k--', lw=0.8, label='C = (1 - alpha beta) Y')
rule.set_xlabel('output Y')
rule.set_ylabel('consumption C')
rule.set_title('The optimal consumption rule')
rule.legend()
logs = np.log(long_run.get_values('economy.K')[100:])
stationary.hist(logs, bins=40, density=True)
for z in (0.9, 1.1):
    stationary.axvline(np.log(ALPHA * BETA * z) / (1 - ALPHA), color='black', linestyle=':', lw=0.8)
stationary.axvline((np.log(ALPHA * BETA) + 0.5 * np.log(0.99)) / (1 - ALPHA), color='red', lw=1.0, label='mean')
stationary.set_xlabel('ln K')
stationary.set_ylabel('density')
stationary.set_title('Stationary distribution of capital')
stationary.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. Without shocks capital reaches `(alpha beta)^(1 / (1 - alpha))` and the economy
# consumes `1 - alpha beta` of its output, and with shocks `ln K` fluctuates around its stationary mean.

check_system(BrockMirmanGrowthSystem())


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


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


alpha, beta = 1 / 3, 0.95
observables = BrockMirmanGrowthSystem().prepare().observables_
trajectory = _run(BrockMirmanGrowthSystem(z_low=1.0, z_high=1.0).prepare().system_, 60, observables=observables)
assert math.isclose(trajectory.get_values('economy.K')[-1], (alpha * beta) ** (1 / (1 - alpha)), rel_tol=1e-6)
ratio = trajectory.get_values('economy.consumption') / trajectory.get_values('economy.output')
np.testing.assert_allclose(ratio, np.full(len(ratio), 1 - alpha * beta), rtol=1e-6, atol=1e-12)

trajectory = _run(BrockMirmanGrowthSystem().prepare().system_, 4000, observables=observables)
capital, productivity = trajectory.get_values('economy.K'), trajectory.get_values('economy.productivity')
np.testing.assert_allclose(
    capital[1:],
    alpha * beta * productivity[:-1] * capital[:-1] ** alpha,
    rtol=1e-6,
    atol=1e-12,
)
assert set(np.round(productivity, 6)) == {0.9, 1.1}
expected = (np.log(alpha * beta) + 0.5 * np.log(0.9 * 1.1)) / (1 - alpha)
assert abs(np.log(capital[100:]).mean() - expected) <= 0.02
