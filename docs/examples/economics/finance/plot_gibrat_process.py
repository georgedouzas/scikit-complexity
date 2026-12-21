"""
# Gibrat process

Gibrat's law of proportionate effect: every firm grows each period by a random factor independent of its size. The
logarithm of a size is then a sum of independent increments, so the sizes spread into a lognormal distribution whose
variance grows linearly in time, and the largest firm pulls ever further ahead of the mean.
"""

# %%
# A thousand firms of size 100 grow by normal factors of mean 1.02 and standard deviation 0.05 for 150 periods. The
# default blueprint shows the mean and the largest size.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from shared.checks import check_system, expect_error
from shared.economics.growth_processes import OBSERVABLES, GibratFirmElement, GibratGrowthInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class GibratProcessSystem(BaseSystem):
    """Firms that grow by Gibrat's law of proportionate effect.

    The law makes their sizes lognormal. The growth factor is normal by default. With `factors`, it follows a discrete
    law, such as the multiplicative gamble of the factors 1.5 and 0.6 with equal weights, whose mean size grows as
    `1.05^t` while the median size shrinks as `0.9^(t/2)`. The system has the group `firms`, the mean size
    `mean_size`, and the largest size `max_size`.

    Args:
        n_firms:
            The number of firms.

        x:
            The initial size of every firm.

        mu:
            The mean of the normal growth factor, unused with `factors`.

        sigma:
            The standard deviation of the normal growth factor, unused with `factors`.

        factors:
            The values of a discrete law of the growth factor, or `None` for the normal law.

        weights:
            The probabilities of the factors, which sum to 1, or `None` for equal probabilities.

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

    Raises:
        ValidationError:
            The weights come without factors, differ in number from them, are negative, or do not sum to 1.

    References:
        - Caiani et al. 2016
        - Thurner et al. 2018
        - Gibrat 1931
    """

    _topics = ('multiplicative process', 'lognormal', 'agents')

    def __init__(
        self,
        *,
        n_firms: int = 200,
        x: float = 100.0,
        mu: float = 1.02,
        sigma: float = 0.05,
        factors: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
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
        self.n_firms = n_firms
        self.x = x
        self.mu = mu
        self.sigma = sigma
        self.factors = factors
        self.weights = weights

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = GibratFirmElement('firms', x=self.x, previous=self.x, n_members=self.n_firms)
        growth = GibratGrowthInteraction(
            'growth',
            target='firms',
            mu=self.mu,
            sigma=self.sigma,
            factors=None if self.factors is None else tuple(float(factor) for factor in self.factors),
            weights=None if self.weights is None else tuple(float(weight) for weight in self.weights),
        )
        return System(self.label, elements=[firms], interactions=[growth])


SYSTEM = 'gibrat_process'
N_FIRMS, SIZE, MU, SIGMA, STEPS = 1000, 100.0, 1.02, 0.05, 150

system = GibratProcessSystem(n_firms=N_FIRMS, x=SIZE, mu=MU, sigma=SIGMA, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Lognormal sizes
# ---------------
# With `m` and `v` the mean and the variance of the logarithm of one growth factor, computed here by Gauss-Hermite
# quadrature, `log x_t` is normal with mean `log x_0 + m t` and variance `v t`. The histogram of the final log sizes
# should follow that normal density, and the variance of the log sizes should grow along the line `v t`.

nodes, weights = np.polynomial.hermite_e.hermegauss(40)
logs = np.log(MU + SIGMA * nodes)
m = weights @ logs / weights.sum()
v = weights @ (logs - m) ** 2 / weights.sum()
sizes = np.array([trajectory.get_agents('firms', frame).values['x'] for frame in range(STEPS + 1)])
grid = np.linspace(np.log(sizes[-1]).min(), np.log(sizes[-1]).max(), 200)
fig, (density, spread) = plt.subplots(1, 2, figsize=(10, 4))
density.hist(np.log(sizes[-1]), bins=40, density=True, alpha=0.5, label='simulation')
density.plot(grid, stats.norm.pdf(grid, np.log(SIZE) + m * STEPS, np.sqrt(v * STEPS)), 'k', label='theory')
density.set_xlabel('log size')
density.set_ylabel('density')
density.set_title(f'Log sizes after {STEPS} periods are normal')
density.legend()
spread.plot(trajectory.times, np.log(sizes).var(axis=1), label='simulation')
spread.plot(trajectory.times, v * trajectory.times, 'k--', lw=0.8, label='v t')
spread.set_xlabel('period t')
spread.set_ylabel('variance of log size')
spread.set_title('The spread grows linearly')
spread.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. The sizes become lognormal, the gamble grows the mean and shrinks the median,
# the factors follow their weights, weights that are no law are rejected, and the growth holds its factor law.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, dt=None, observables=(), invariants=None):
    """Return the trajectory of a system with its observables and invariants, seeded with 0 unless it holds a seed."""
    settings = {name: value for name, value in {'observables': observables, 'invariants': invariants}.items() if value}
    if system.get_params(deep=False).get('random_state') is None:
        settings['random_state'] = 0
    return system.set_params(**settings).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of the agents of a group at a frame."""
    return trajectory.get_agents(group, frame).values


def _sizes(system, until):
    """Return the sizes of the firms of a growth process at the last frame, recording its size observables."""
    return _agents(_run(system.prepare().system_, until, observables=OBSERVABLES), 'firms', until)['x']


check_system(GibratProcessSystem(n_firms=N_FIRMS, x=SIZE, mu=MU, sigma=SIGMA, random_state=0))

logs = np.log(_sizes(GibratProcessSystem(n_firms=1000), 100))
assert math.isclose(logs.std(), np.sqrt(100) * 0.05 / 1.02, rel_tol=0.1)
assert abs(float(np.mean((logs - logs.mean()) ** 3)) / logs.std() ** 3) < 0.3

gamble = _run(GibratProcessSystem(n_firms=20000, x=1.0, factors=(1.5, 0.6), weights=(0.5, 0.5)), 20)
sizes = gamble.get_values('firms.x')[-1]
assert math.isclose(sizes.mean(), 1.05**20, rel_tol=0.15)
assert math.isclose(np.median(sizes), 0.9**10, rel_tol=1e-6)

weighted = GibratProcessSystem(n_firms=5000, x=1.0, factors=(2.0, 1.0, 0.5), weights=(0.2, 0.3, 0.5))
sizes = _run(weighted, 1).get_values('firms.x')[-1]
assert set(sizes.tolist()) == {2.0, 1.0, 0.5}
assert math.isclose((sizes == 0.5).mean(), 0.5, abs_tol=0.03)
assert math.isclose((sizes == 2.0).mean(), 0.2, abs_tol=0.03)

for factors, weights, match in (
    ((1.5, 0.6), (0.5, 0.4), 'sum to 1'),
    ((1.5, 0.6), (1.0,), 'one weight per factor'),
    (None, (1.0,), 'factor'),
):
    with expect_error(ValidationError, match):
        GibratProcessSystem(n_firms=5, factors=factors, weights=weights).prepare()

built = GibratProcessSystem(n_firms=200, sigma=0.0).prepare().system_
assert built.get_params()['growth__mu'] == 1.02
sizes = _run(built.set_params(growth__mu=1.5), 2).get_values('firms.x')[-1]
assert np.allclose(sizes, 100.0 * 1.5**2, rtol=1e-6, atol=1e-12)
