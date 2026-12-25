"""
# Random two-branch interval map

At every step a coin decides which of two maps of the unit interval acts: `(1 + x) / 2`, which halves the distance to
1, or `mu x²`, which pulls towards 0. Neither branch alone is chaotic, yet the orbits never settle and fill a
stationary distribution whose shape the coin and `mu` set.
"""

# %%
# Two hundred orbits iterate 200 steps with `p1 = 0.5` and `mu = 1`, and the system logs their values as time series,
# which the blueprint shows.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import draw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state


class RandomBranchMapElement(Element):
    """Values `x` of a random interval map, one per orbit.

    Args:
        label:
            The label of the orbits.

        x:
            The initial value, between 0 and 1, one per orbit or shared.

        n_members:
            The number of orbits, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed(0, 1)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class RandomBranchMapInteraction(Interaction):
    """The random map that applies `(1 + x) / 2` with probability `p1` and `mu x²` otherwise.

    Args:
        label:
            The label of the interaction.

        target:
            The orbits whose values the map moves.

        p1:
            The probability of the branch `(1 + x) / 2`.

        mu:
            The coefficient of the branch `mu x²`, between 0 and 1.
    """

    _law_classes = (UpdateLaw,)

    _draws = True

    def __init__(self, label: str, *, target: Role = 'orbits', p1: float = 0.5, mu: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.p1 = p1
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the value by the branch drawn in the step as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        first = draw('branch', 'bernoulli', p=context.p1)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, update=first * (1 + x) / 2 + (1 - first) * context.mu * x**2),
        ]


class RandomBranchMapSystem(BaseSystem):
    """Orbits of a random map of `[0, 1]`.

    The map has the two branches `(1 + x) / 2` and `mu x²`.

    At every step each orbit applies `(1 + x) / 2` with probability `p1` and `mu x²` otherwise (Dilão 2023, Exercise
    5.10). The first branch pulls towards 1 and the second towards 0, so the orbits settle on a stationary
    distribution whose shape changes with `p1` and `mu`. For `mu = 0` the second branch resets the orbit to 0, and
    the stationary mean is `p1 / (2 - p1)`. For `mu = 1` both branches fix `x = 1`, which attracts the orbits once
    `p1 > 1/2`, since there the first branch halves the distance to 1 and the second doubles it.

    The system has the group `orbits` of state `x`.

    Args:
        n_orbits:
            The number of independent orbits.

        p1:
            The probability of the branch `(1 + x) / 2`.

        mu:
            The coefficient of the branch `mu x²`, between 0 and 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Dilão 2023
    """

    _topics = ('random map', 'iterated function system', 'interval map', 'stationary distribution')

    def __init__(
        self,
        *,
        n_orbits: int = 200,
        p1: float = 0.5,
        mu: float = 1.0,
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
        self.n_orbits = n_orbits
        self.p1 = p1
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of the orbits and their random map."""
        start = check_random_state(self.random_state).uniform(0.0, 1.0, self.n_orbits)
        return System(
            self.label,
            elements=[RandomBranchMapElement('orbits', x=start, n_members=self.n_orbits)],
            interactions=[RandomBranchMapInteraction('map', target='orbits', p1=self.p1, mu=self.mu)],
        )


SYSTEM = 'random_branch_map'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/orbits', name='orbits', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    RandomBranchMapSystem(n_orbits=20, random_state=0).prepare().simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Bifurcation diagram over the coin
# ---------------------------------
# For every probability `p1` the values of 300 orbits after 100 steps sample the stationary distribution (Dilão,
# Exercise 5.10). It should move from 0 at `p1 = 0` to 1 at `p1 = 1`, spread widest in between, and lie lower for a
# smaller `mu`, whose branch pulls harder towards 0. For `mu = 0` its mean is `p1 / (2 - p1)`. For `mu = 1` both
# branches fix `x = 1`, where the first halves the distance to 1 and the second doubles it, so the orbits collapse
# onto 1 once `p1` passes 1/2, a transition that the random choice of the branch alone makes.

probabilities = np.linspace(0.0, 1.0, 41)
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for axis, mu in zip(axes, (0.0, 0.5, 1.0), strict=True):
    means = []
    for p1 in probabilities:
        run = RandomBranchMapSystem(n_orbits=300, p1=p1, mu=mu, random_state=0).prepare().simulate(horizon=100)
        x = run.get_values('orbits.x')[-1]
        axis.plot(np.full_like(x, p1), x, ',', color='C0')
        means.append(x.mean())
    axis.plot(probabilities, means, color='C3', label='mean')
    if mu == 0.0:
        axis.plot(probabilities, probabilities / (2 - probabilities), 'k:', label='p1 / (2 - p1)')
    if mu == 1.0:
        axis.axvline(0.5, color='black', linestyle=':', label='p1 = 1/2')
    axis.set_xlabel('probability p1')
    axis.set_title(f'mu = {mu}')
    axis.legend()
axes[0].set_ylabel('x after 100 steps')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the random branch map settles, spreads, or is attracted
# to 1 as its parameters say.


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


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(RandomBranchMapSystem(n_orbits=20, random_state=0))

# Check that with `mu = 0` the orbits settle on the stationary mean `p1 / (2 - p1)`.
x = _run(RandomBranchMapSystem(n_orbits=2000, p1=0.6, mu=0.0, random_state=0), 100).get_values('orbits.x')[50:]
np.testing.assert_allclose(x.mean(), 0.6 / 1.4, rtol=0.0, atol=0.01)

# Check that both branches map `[0, 1]` into itself for `mu <= 1`, and that the orbits spread over it.
x = _run(RandomBranchMapSystem(n_orbits=500, p1=0.5, mu=1.0, random_state=0), 200).get_values('orbits.x')[20:]
assert x.min() >= 0
assert x.max() <= 1
assert np.std(x) > 0.1

# Check that for `mu = 1` the common fixed point 1 attracts the orbits for `p1 > 1/2` and repels them below.
above = _run(RandomBranchMapSystem(n_orbits=200, p1=0.7, mu=1.0, random_state=0), 300).get_values('orbits.x')[-1]
below = _run(RandomBranchMapSystem(n_orbits=200, p1=0.3, mu=1.0, random_state=0), 300).get_values('orbits.x')[-1]
np.testing.assert_allclose(above, 1.0, atol=1e-6)
assert below.mean() < 0.5
