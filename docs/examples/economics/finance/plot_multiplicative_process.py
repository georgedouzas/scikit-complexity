"""
# Levy-Solomon multiplicative process

Firms grow by random proportional factors, as in Gibrat's law, but no firm may shrink below a fixed fraction of the
mean size. The reflecting floor turns the ever-widening lognormal into a stationary distribution of relative sizes
with a power-law, Pareto tail, whose exponent is set by the floor alone.
"""

# %%
# Two thousand firms grow by normal factors of mean 1 and standard deviation 0.2, with a floor at 30 percent of the
# mean size of the previous period, for 250 periods. The default blueprint shows the mean and the largest size: the
# mean drifts up as the floor pushes the small firms up, and the largest firm leaps when a lucky run of growth carries
# it into the tail.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.economics.growth_processes import OBSERVABLES, GibratFirmElement, GibratFirmView, GibratGrowthInteraction
from skcomplex.core.analysis import distribution
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class ReflectingFloorInteraction(Interaction):
    """Lower bound on the sizes of a group at a fraction of their mean.

    The mean is taken before the step, `x = max(x, c <x_{t-1}>)`. It is a rule of the system that raises every size
    below the floor to the floor, the mean of the values `previous` of the group times `c`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of firms.

        c:
            The fraction of the previous mean size below which no size falls.

        phase:
            The phase of the step the floor acts in, or `None` for the default phase.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.c = c
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the floor of the sizes as the rule of the system, in its phase.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._raise, phase=self.phase)]

    def _raise(self, system: SystemView) -> None:
        """Raise every size below `c` times the mean size of the group before the step to that floor."""
        firms = cast(list[GibratFirmView], system.get_agents('target'))
        floor = system.get_parameter('c') * float(np.mean([firm.previous for firm in firms]))
        for firm in firms:
            firm.x = max(firm.x, floor)


class MultiplicativeProcessSystem(BaseSystem):
    """Levy and Solomon's multiplicative process.

    Its floor at a fraction of the mean makes a power-law tail. Every size is multiplied by a normal growth factor and
    then raised to `c` times the mean size of the step before if it fell below it. With `c = 0` the process is Gibrat's.
    The system has the group `firms`, the mean size `mean_size`, and the largest size `max_size`.

    Args:
        n_firms:
            The number of firms.

        x:
            The initial size of every firm.

        mu:
            The mean of the growth factor.

        sigma:
            The standard deviation of the growth factor.

        c:
            The fraction of the previous mean size below which no size falls.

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
        - Caiani et al. 2016
        - Thurner et al. 2018
        - Levy and Solomon 1996
    """

    _topics = ('multiplicative process', 'power law', 'agents')

    def __init__(
        self,
        *,
        n_firms: int = 200,
        x: float = 100.0,
        mu: float = 1.02,
        sigma: float = 0.05,
        c: float = 0.9,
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
        self.c = c

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = GibratFirmElement('firms', x=self.x, previous=self.x, n_members=self.n_firms)
        return System(
            self.label,
            elements=[firms],
            interactions=[
                GibratGrowthInteraction('growth', target='firms', mu=self.mu, sigma=self.sigma),
                ReflectingFloorInteraction('floor', target='firms', c=self.c),
            ],
        )


SYSTEM = 'multiplicative_process'
N_FIRMS, MU, SIGMA, FLOOR, STEPS = 2000, 1.0, 0.2, 0.3, 250

system = MultiplicativeProcessSystem(n_firms=N_FIRMS, mu=MU, sigma=SIGMA, c=FLOOR, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Pareto tail of the relative sizes
# ---------------------------------
# Levy and Solomon showed that the relative sizes `w = x / <x>` settle into a distribution whose complementary
# cumulative distribution falls as `w^-alpha` with `alpha = 1 / (1 - c)`, about 1.43 here. Pooling the last 100
# periods, the tail should run parallel to that line on log-log axes, while the log sizes spread no further.

sizes = np.array([trajectory.get_agents('firms', frame).values['x'] for frame in range(STEPS + 1)])
relative = sizes / sizes.mean(axis=1, keepdims=True)
ccdf = distribution(relative[-100:].ravel(), kind='ccdf')
values, probabilities = ccdf.support, ccdf.survival
alpha = 1 / (1 - FLOOR)
fig, (tail, spread) = plt.subplots(1, 2, figsize=(10, 4))
tail.loglog(values, probabilities, label='simulation')
tail.loglog(values, (values / FLOOR) ** -alpha, 'k--', lw=0.8, label=f'w^-{alpha:.2f}')
tail.set_ylim(probabilities.min(), 1.5)
tail.set_xlabel('relative size w = x / <x>')
tail.set_ylabel('P(W > w)')
tail.set_title('A power-law tail of relative sizes')
tail.legend()
spread.plot(trajectory.times, np.log(relative).std(axis=1))
spread.set_xlabel('period t')
spread.set_ylabel('standard deviation of log w')
spread.set_title('The distribution becomes stationary')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. No size falls below the fraction `c` of the previous mean, and the floor fattens
# the upper tail against free Gibrat growth.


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


check_system(MultiplicativeProcessSystem(n_firms=N_FIRMS, mu=MU, sigma=SIGMA, c=FLOOR, random_state=0))

floored_run = _run(MultiplicativeProcessSystem(n_firms=300).prepare().system_, 100, observables=OBSERVABLES)
for frame in (10, 50, 100):
    previous = _agents(floored_run, 'firms', frame)['previous']
    assert _agents(floored_run, 'firms', frame)['x'].min() >= 0.9 * previous.mean() - 1e-9
free_growth = System(
    elements=[GibratFirmElement('firms', x=100.0, previous=100.0, n_members=300)],
    interactions=[GibratGrowthInteraction('growth', target='firms', mu=1.02, sigma=0.05)],
)
free_run = _run(free_growth, 100, observables=OBSERVABLES)
free = _agents(free_run, 'firms', 100)['x']
floored = _agents(floored_run, 'firms', 100)['x']
assert floored.max() / np.median(floored) > 1.0
assert floored.min() / np.median(floored) > free.min() / np.median(free)
