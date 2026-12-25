"""
# Stochastic on-off intermittency

At the bifurcation point, each variable rests near zero for long laminar phases of very different durations, broken
by short bursts in which it rises to values of order one and falls back.
"""

# %%
# The example builds `OnOffIntermittencySystem` with two independent realizations at the bifurcation point
# `epsilon = 0`, with noise intensity `D = 1/2`, and simulates it for 600 time units in the Stratonovich convention. The
# observer saves every frame with the default blueprint, whose primary view holds the two variables.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import distribution, events
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, NoiseLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

ON_OFF_INTERMITTENCY_SOLVER = SDESolver(method='heun', dt=0.01)


class IntermittentVariableElement(Element):
    """Positive variables `x`, one per realization.

    Args:
        label:
            The label of the variables.

        x:
            The initial value, positive, one per realization or shared.

        n_members:
            The number of realizations, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class IntermittencyInteraction(Interaction):
    """The drive of a positive variable across the bifurcation at `epsilon = 0` by a multiplicative noise.

    The variable follows `dx = (epsilon x - x³) dt + sqrt(2 D) x dW` in the Stratonovich convention.

    Args:
        label:
            The label of the interaction.

        target:
            The variables the drive moves.

        epsilon:
            The control parameter, the distance from the bifurcation.

        D:
            The noise intensity, positive.
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(self, label: str, *, target: Role = 'variables', epsilon: float = 0.0, D: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift and the multiplicative noise of the variable as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, rate=context.epsilon * x - x**3),
            DynamicLaw(target=x, noise=sqrt(2 * context.D) * x, noise_params={'convention': 'stratonovich'}),
        ]


class OnOffIntermittencySystem(BaseSystem):
    """Stochastic on-off intermittency, `dx/dt = (epsilon + xi) x - x^3`.

    The noise `xi` is Stratonovich white noise.

    The noise has the correlation `<xi(t) xi(t')> = 2 D delta(t - t')`. The variable `y = ln x` diffuses freely while
    `x` is small and is pushed back by `-exp(2 y)` once `x` grows, so near the bifurcation `epsilon = 0` the variable
    rests close to 0 for long laminar phases, whose durations are distributed as `tau^(-3/2)`, between bursts where `x`
    is of order 1. For `epsilon > 0` the power law is cut off beyond durations of order `D / epsilon^2`. The system has
    the values `variables.x`.

    Args:
        n_realizations:
            The number of independent realizations.

        epsilon:
            The control parameter, the distance from the bifurcation.

        D:
            The noise intensity.

        x:
            The initial value of every realization.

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
            The solver of the problem, by default the one tuned for the system, or `'auto'` for the one the system
            chooses.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin 2021
        - Platt, Spiegel, and Tresser 1993
        - Heagy, Platt, and Hammel 1994
    """

    _topics = ('noise', 'sde', 'multiplicative noise', 'intermittency', 'bifurcation')

    def __init__(
        self,
        *,
        n_realizations: int = 20,
        epsilon: float = 0.0,
        D: float = 0.5,
        x: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ON_OFF_INTERMITTENCY_SOLVER,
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
        self.n_realizations = n_realizations
        self.epsilon = epsilon
        self.D = D
        self.x = x

    def _build_system(self) -> System:
        """Return the system of the variables and their drive."""
        return System(
            self.label,
            elements=[IntermittentVariableElement('variables', x=self.x, n_members=self.n_realizations)],
            interactions=[IntermittencyInteraction('drift', target='variables', epsilon=self.epsilon, D=self.D)],
        )


SYSTEM = 'on_off_intermittency'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = OnOffIntermittencySystem(n_realizations=2, epsilon=0.0, D=0.5).prepare().system_
system.set_params(solver=SDESolver(dt=0.01)).prepare()
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(300) * 2.0)

# %%
# Durations of the laminar phases
# -------------------------------
# While `x` is small, `y = ln x` performs a free random walk, and the nonlinearity pushes it back once `x` reaches
# order one, so `y` behaves as a random walk with a reflecting wall near 0. A laminar phase is an excursion of this
# walk away from the wall, and the first return times of a random walk are distributed as `tau^(-3/2)`. The durations
# of the phases below `x = 0.05` in 50 realizations should follow this power law over two decades, and `ln x` of the
# run above should wander far below 0 and never far above it.

ensemble = OnOffIntermittencySystem(n_realizations=50).prepare().system_
ensemble = (
    ensemble.set_params(solver=SDESolver(dt=0.02))
    .set_params(random_state=1)
    .prepare()
    .simulate(horizon=np.arange(5001) * 0.1)
)
values = ensemble.get_values('variables.x')
step = float(np.median(np.diff(ensemble.times)))
durations = step * np.concatenate(
    [events(-values[:, index], kind_params={'threshold': -0.05}).durations[1:-1] for index in range(values.shape[1])],
)
histogram = distribution(durations[durations >= 0.5], kind='histogram', kind_params={'bins': 12, 'log': True})
edges, density = histogram.edges, histogram.density
centers = np.sqrt(edges[1:] * edges[:-1])

fig, (laminar, logarithm) = plt.subplots(1, 2, figsize=(10, 4))
laminar.loglog(centers, density, 'o', label='simulated')
closest = np.argmin(np.abs(centers - 1.0))
laminar.loglog(centers, density[closest] * (centers / centers[closest]) ** -1.5, 'k--', label='tau^(-3/2)')
laminar.set_xlabel('duration of a laminar phase')
laminar.set_ylabel('probability density')
laminar.set_title('Laminar phases have power-law durations')
laminar.legend()
logarithm.plot(trajectory.times, np.log(trajectory.get_values('variables.x')[:, 0]))
logarithm.axhline(0.0, color='grey', linestyle='--')
logarithm.set_xlabel('time')
logarithm.set_ylabel('ln x')
logarithm.set_title('ln x is a random walk below a wall')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the laminar phases at the bifurcation last as
# `tau^(-3/2)`.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _laminar_durations(values, threshold, dt):
    """Return the durations of the complete phases below a threshold of every column of a series."""
    durations = []
    for column in values.T:
        edges = np.diff(np.r_[0, (column < threshold).astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        durations.extend(((ends - starts) * dt)[1:-1])
    return np.array(durations)


check_system(OnOffIntermittencySystem(n_realizations=2, epsilon=0.0, D=0.5))

# Check that the laminar phases at the bifurcation have durations distributed as tau^(-3/2).
system = OnOffIntermittencySystem(n_realizations=50, epsilon=0.0).prepare().system_
trajectory = (
    system.set_params(solver=SDESolver(dt=0.02)).set_params(random_state=0).prepare().simulate(_horizon(500, 0.1))
)
values = trajectory.get_values('variables.x')
durations = _laminar_durations(values, 0.05, 0.1)
edges = np.logspace(0, 2, 9)
counts, _ = np.histogram(durations, edges)
slope = np.polyfit(np.log(np.sqrt(edges[1:] * edges[:-1])), np.log(counts / np.diff(edges)), 1)[0]
np.testing.assert_allclose(slope, -1.5, rtol=0.0, atol=0.15)
assert np.mean(values < 0.05) > 0.5
