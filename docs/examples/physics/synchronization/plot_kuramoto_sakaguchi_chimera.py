"""
# Kuramoto-Sakaguchi chimera

Two populations of identical phase oscillators, coupled more strongly within than between them and with a phase lag
close to a quarter turn, split into a chimera: one population locks into perfect synchrony while the other keeps
drifting, its order rising and falling in a slow breathing rhythm.
"""

# %%
# Each population has 32 oscillators. The first starts nearly synchronized and the second spread over the circle, but
# for these initial phases it is the second that locks and the first that drifts. The system's blueprint shows the
# phases of each population against the index of the oscillator, colored around the cycle of phases, the first
# population first: a loose cluster of one color with stragglers spread over the circle.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, sin

from shared.checks import check_system
from shared.physics.oscillators import order_parameter
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class PopulationCouplingInteraction(Interaction):
    """Kuramoto-Sakaguchi coupling of a population to the mean of a population of one size.

    Oscillator `i` of the target turns as `theta_i' += (K / N) sum_j sin(theta_j - theta_i - alpha)`, a sum over every
    member `j` of the source, the oscillator itself included when the source is the target. The coupling reads the
    sums of `sin theta` and `cos theta` of the source once, so it costs time linear in the size of the populations, as
    for two groups of fireflies or two hemispheres of a brain.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the population whose phases the coupling turns.

        source:
            The path of the population whose phases the coupling reads, of the size of the target.

        K:
            The coupling strength.

        alpha:
            The phase lag.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, source: Role, K: float = 1.0, alpha: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.K = K
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases of the target from the sums of the source.

        Args:
            context:
                The namespace of the target, the source, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta, phases = context.target.theta, context.source.theta
        shifted = theta + context.alpha
        sines, cosines = reduction(sin(phases)), reduction(cos(phases))
        rate = context.K * (sines * cos(shifted) - cosines * sin(shifted)) / reduction(1, kind='count')
        self.laws_ = [RateLaw(theta.diff(context.t), rate)]


class KuramotoSakaguchiChimeraSystem(BaseSystem):
    """Two populations of identical phase oscillators with phase lag.

    One population synchronizes and one drifts.

    Oscillator `i` of population `p` follows `theta_i' = sum_q (K_pq / N) sum_j sin(theta_j - theta_i - alpha)`, with
    the stronger coupling `mu = (1 + A) / 2` inside a population, the weaker `nu = (1 - A) / 2` between them, and the
    lag `alpha = pi / 2 - beta`. Every population reads the means of `cos theta` and `sin theta` of both populations.
    The first population starts nearly synchronized and the second spread over the circle. The populations settle in a
    chimera, where one is fully synchronized and the other keeps drifting with a partial order parameter, which breathes
    for `A = 0.2`. Which population ends up coherent depends on the initial phases. The system has the phases
    `first.theta` and `second.theta` and the order parameters `first_order` and `second_order`.

    Args:
        n_oscillators:
            The number of oscillators of every population.

        A:
            The disparity of the couplings inside and between the populations.

        beta:
            The distance of the phase lag from `pi / 2`.

        spread:
            The width of the initial phases of the first population.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial phases.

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
        - Abrams et al. 2008
        - Jensen 2023
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'chimera')

    def __init__(
        self,
        *,
        n_oscillators: int = 32,
        A: float = 0.2,
        beta: float = 0.1,
        spread: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            *order_parameter('first_order', 'first'),
            *order_parameter('second_order', 'second'),
        ),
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
        self.n_oscillators = n_oscillators
        self.A = A
        self.beta = beta
        self.spread = spread

    def _build_system(self) -> System:
        """Return the system of two populations of identical phase oscillators with phase lag."""
        rng = check_random_state(self.random_state)
        alpha, mu, nu = math.pi / 2 - self.beta, (1 + self.A) / 2, (1 - self.A) / 2
        first = rng.normal(0.0, self.spread, self.n_oscillators)
        second = rng.uniform(0, 2 * math.pi, self.n_oscillators)
        populations = [
            Element('first', values={'theta': first}, n_members=self.n_oscillators),
            Element('second', values={'theta': second}, n_members=self.n_oscillators),
        ]
        interactions = [
            PopulationCouplingInteraction(
                f'{target}_from_{source}',
                target=target,
                source=source,
                K=mu if target == source else nu,
                alpha=alpha,
            )
            for target in ('first', 'second')
            for source in ('first', 'second')
        ]
        return System(self.label, elements=populations, interactions=interactions)


SYSTEM = 'kuramoto_sakaguchi_chimera'

system = KuramotoSakaguchiChimeraSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(301.0))

# %%
# Order parameters
# ----------------
# The order parameter `|<exp(i θ)>|` of the synchronized population should stay at 1, while that of the drifting one
# should oscillate well below it, between about 0.58 and 0.83 here, the breathing chimera that Abrams and coworkers
# found for `A = 0.2`.


def order(population):
    """Return the order parameter of a population at every frame."""
    phases = np.asarray(trajectory.get_values(f'{population}.theta'))
    return np.abs(np.exp(1j * phases).mean(axis=1))


times = trajectory.times
fig, ax = plt.subplots(figsize=(7, 4))
for population in ('first', 'second'):
    ax.plot(times, order(population), label=f'{population} population')
ax.set_ylim(0, 1.05)
ax.set_xlabel('time')
ax.set_ylabel('order parameter')
ax.set_title('One population locks while the other breathes')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and every population reads both populations while one
# synchronizes and the other drifts.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(KuramotoSakaguchiChimeraSystem())
chimera = KuramotoSakaguchiChimeraSystem(random_state=0)
assert {(item.target, item.source) for item in chimera.prepare().system_.interactions} == {
    (target, source) for target in ('first', 'second') for source in ('first', 'second')
}
run = _run(chimera, 200.0, 5.0, solver=ScipyODESolver())
first, second = _series(run, 'first_order', 'second_order')
assert max(first[-1], second[-1]) > 0.99
assert 0.3 < min(first[-1], second[-1]) < 0.95
