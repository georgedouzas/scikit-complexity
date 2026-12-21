"""
# Kesten process

Each firm's size is multiplied by a random factor and then receives a small random addition, `x' = lambda x + b`.
The factors shrink the sizes on average, the additions keep them away from zero, and the balance of the two produces
a stationary distribution with a power-law tail, even though no factor is drawn from a heavy-tailed law.
"""

# %%
# Three thousand firms of size 100 draw `lambda` uniformly from `[0.48, 1.48]` and `b` uniformly from `[0, 1]` every
# period, for 250 periods. The mean of `log lambda` is negative, so typical firms shrink towards the stationary mean
# size `<b> / (1 - <lambda>) = 25`. The default blueprint shows the mean and the largest size, which keeps leaping
# with rare runs of large factors.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.optimize import brentq

from shared.checks import check_system, expect_error
from shared.economics.growth_processes import OBSERVABLES
from skcomplex.core.analysis import distribution
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class KestenFirmView(AgentViewProtocol, Protocol):
    """Firm of Kesten's process as its rule sees it, with its size `x`."""

    x: float


class KestenFirmElement(Element):
    """Firm whose size follows Kesten's process, `x = lambda x + b`.

    The `lambda` and `b` are uniform random, between the bounds the growth holds.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial size.

        n_members:
            The number of members, or `None` for one.
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 100.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class KestenGrowthInteraction(Interaction):
    """Growth of the sizes of firms by Kesten's process, `x = lambda x + b`.

    Every step every firm multiplies its size by a factor drawn uniformly between `lambda_low` and `lambda_high` and
    adds a term drawn uniformly between `b_low` and `b_high`.

    Args:
        label:
            The label of the interaction.

        target:
            The firms, with their sizes `x`.

        lambda_low:
            The lower bound of the multiplicative factor.

        lambda_high:
            The upper bound of the multiplicative factor.

        b_low:
            The lower bound of the additive term.

        b_high:
            The upper bound of the additive term.

    Raises:
        ValidationError:
            A lower bound exceeds its upper bound.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'firms',
        lambda_low: Annotated[float, RealSet.closed_open(0, oo)] = 0.48,
        lambda_high: Annotated[float, RealSet.closed_open(0, oo)] = 1.48,
        b_low: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        b_high: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.lambda_low = lambda_low
        self.lambda_high = lambda_high
        self.b_low = b_low
        self.b_high = b_high

    def _check(self) -> None:
        """Raise an error for a lower bound above its upper bound.

        Raises:
            ValidationError:
                A lower bound exceeds its upper bound.
        """
        super()._check()
        for low, high, name in ((self.lambda_low, self.lambda_high, 'lambda'), (self.b_low, self.b_high, 'b')):
            if low > high:
                error_msg = f'The bounds of `{name}` of {self.label!r} are {low!r} and {high!r}. Give low <= high.'
                raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the sizes as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._grow)]

    def _grow(self, system: SystemView) -> None:
        """Multiply the size of every firm by a random factor and add a random term."""
        firms = cast(list[KestenFirmView], system.get_agents('target'))
        sizes = []
        lambda_low, lambda_high = system.get_parameter('lambda_low'), system.get_parameter('lambda_high')
        b_low, b_high = system.get_parameter('b_low'), system.get_parameter('b_high')
        for firm in firms:
            factor = float(system.random_state.uniform(lambda_low, lambda_high))
            sizes.append(factor * firm.x + float(system.random_state.uniform(b_low, b_high)))

        for firm, size in zip(firms, sizes, strict=True):
            firm.x = size


class KestenProcessSystem(BaseSystem):
    """Firms whose sizes follow Kesten's process.

    It is a random multiplicative factor plus a random positive term. When the factor shrinks sizes on average, the
    additive term reinjects them, and the stationary distribution has a power-law tail. The system has the group
    `firms`, the mean size `mean_size`, and the largest size `max_size`.

    Args:
        n_firms:
            The number of firms.

        x:
            The initial size of every firm.

        lambda_low:
            The lower bound of the multiplicative factor.

        lambda_high:
            The upper bound of the multiplicative factor.

        b_low:
            The lower bound of the additive term.

        b_high:
            The upper bound of the additive term.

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
        - Kesten 1973
    """

    _topics = ('multiplicative process', 'power law', 'agents')

    def __init__(
        self,
        *,
        n_firms: int = 200,
        x: float = 100.0,
        lambda_low: float = 0.48,
        lambda_high: float = 1.48,
        b_low: float = 0.0,
        b_high: float = 1.0,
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
        self.lambda_low = lambda_low
        self.lambda_high = lambda_high
        self.b_low = b_low
        self.b_high = b_high

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = KestenFirmElement('firms', x=self.x, n_members=self.n_firms)
        growth = KestenGrowthInteraction(
            'growth',
            target='firms',
            lambda_low=self.lambda_low,
            lambda_high=self.lambda_high,
            b_low=self.b_low,
            b_high=self.b_high,
        )

        return System(self.label, elements=[firms], interactions=[growth])


SYSTEM = 'kesten_process'
N_FIRMS, LOW, HIGH, STEPS = 3000, 0.48, 1.48, 250

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = KestenProcessSystem(n_firms=N_FIRMS, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Tail exponent
# -------------
# Kesten's theorem gives the tail `P(X > x) ~ x^-alpha`, where `alpha` solves `<lambda^alpha> = 1`. For uniform
# factors, `<lambda^alpha> = (HIGH^(alpha + 1) - LOW^(alpha + 1)) / ((alpha + 1) (HIGH - LOW))`, which gives `alpha`
# close to 1.4. Pooling the sizes of the last 100 periods, the tail of the complementary cumulative distribution should
# run parallel to `x^-alpha`, and the mean size should relax to 25.


def moment(alpha):
    """Return `<lambda^alpha> - 1` for uniform factors."""
    return (HIGH ** (alpha + 1) - LOW ** (alpha + 1)) / ((alpha + 1) * (HIGH - LOW)) - 1


alpha = brentq(moment, 0.1, 10.0)
sizes = np.array([trajectory.get_agents('firms', frame).values['x'] for frame in range(STEPS - 100, STEPS + 1)])
ccdf = distribution(sizes.ravel(), kind='ccdf')
values, probabilities = ccdf.support, ccdf.survival
anchor = np.searchsorted(values, 100.0)
fig, (tail, mean) = plt.subplots(1, 2, figsize=(10, 4))
tail.loglog(values, probabilities, label='simulation')
tail.loglog(values, probabilities[anchor] * (values / values[anchor]) ** -alpha, 'k--', lw=0.8, label=f'x^-{alpha:.2f}')
tail.set_ylim(probabilities.min(), 1.5)
tail.set_xlabel('size x')
tail.set_ylabel('P(X > x)')
tail.set_title('A power-law tail from bounded factors')
tail.legend()
mean.semilogy(trajectory.times, trajectory.get_values('mean_size'), label='mean size')
mean.axhline(0.5 / (1 - (LOW + HIGH) / 2), color='black', linestyle='--', lw=0.8, label='<b> / (1 - <lambda>)')
mean.set_xlabel('period t')
mean.set_ylabel('mean size')
mean.set_title('The mean relaxes to its stationary value')
mean.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must. The sizes settle positive and far below the initial size with a fat upper tail,
# and the growth holds its bounds and rejects a lower bound above the upper.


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


check_system(KestenProcessSystem(n_firms=N_FIRMS, random_state=0))

settled = _run(KestenProcessSystem(n_firms=500).prepare().system_, 100, observables=OBSERVABLES)
sizes = _agents(settled, 'firms', 100)['x']
assert sizes.min() > 0
assert np.median(sizes) < 25.0
assert sizes.max() > 10 * np.median(sizes)

fixed = KestenProcessSystem(n_firms=50, lambda_low=1.0, lambda_high=1.0, b_low=2.0, b_high=2.0).prepare().system_
assert fixed.get_params()['growth__b_high'] == 2.0
assert np.allclose(_run(fixed, 1).get_values('firms.x')[-1], 102.0, rtol=1e-6, atol=1e-12)
with expect_error(ValidationError, 'low <= high'):
    KestenProcessSystem(lambda_low=2.0, lambda_high=1.0).prepare()
