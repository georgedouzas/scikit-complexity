"""
# Ehrenfest urn

Forty numbered balls start in the first of two boxes, and at every step a ball drawn at random moves to the other box.
The count of the first box falls quickly toward twenty, half the balls, and then fluctuates around it without ever
returning near forty, although every step can be undone. The view shows the count of the first box over 250 steps.
"""

# %%
# The example builds `EhrenfestUrnSystem` with 40 balls, all in the first box. One step moves one ball, and the
# blueprint shows the count over the whole run.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import draw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class EhrenfestMoveInteraction(Interaction):
    """Move of one ball drawn at random between the two boxes of the Ehrenfest urn.

    The count `n` of the first box falls by one with probability `n / n_balls` and rises by one otherwise.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the urn, whose value `n` counts the balls of the first box.

        n_balls:
            The number of balls.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, n_balls: Annotated[float, RealSet.open(0, oo)] = 40) -> None:
        super().__init__(label)
        self.target = target
        self.n_balls = n_balls

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the move of one ball, out of the first box with probability `n / n_balls` and into it otherwise.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        n = context.target.n
        self.laws_ = [UpdateLaw(n, n + 1 - 2 * draw('pick', 'bernoulli', p=n / context.n_balls))]


class EhrenfestUrnSystem(BaseSystem):
    """The Ehrenfest urn system.

    Balls move one at a time between two boxes, and the system relaxes to equal counts.

    At every step one of the `N` numbered balls is drawn at random and moved to the other box, so the count `n` of the
    first box falls by one with probability `n / N` and rises by one otherwise. Started with all balls in the first box,
    the count relaxes to `N / 2` with the exponential mean `N / 2 + (n_0 - N / 2) (1 - 2 / N)^t`, and then fluctuates
    around it: the chain is reversible, yet the relaxation looks irreversible. Its stationary distribution is the
    binomial distribution of `N` balls with probability one half. The system has the count `urn.n` of balls in the first
    box.

    Args:
        n_balls:
            The number of balls `N`.

        in_first:
            The initial number of balls in the first box, or `None` for all of them.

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
        - Ehrenfest and Ehrenfest 1907
        - Barsky 2020
        - Kac 1947
    """

    _topics = ('markov chain', 'irreversibility', 'entropy', 'discrete map')

    def __init__(
        self,
        *,
        n_balls: int = 40,
        in_first: int | None = None,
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
        self.n_balls = n_balls
        self.in_first = in_first

    def _build_system(self) -> System:
        """Return the urn and the move of its balls."""
        n = self.n_balls if self.in_first is None else self.in_first
        return System(
            self.label,
            elements=[Element('urn', values={'n': n})],
            interactions=[EhrenfestMoveInteraction('move', target='urn', n_balls=self.n_balls)],
        )


SYSTEM = 'ehrenfest_urn'
BALLS = 40

# The view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/urn/n', name='balls in the first box', axis_x=whole_run),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = EhrenfestUrnSystem(n_balls=BALLS, random_state=0).prepare().simulate(observers=[observer], horizon=250)

# %%
# Relaxation and the binomial distribution
# ----------------------------------------
# The mean count relaxes as `N / 2 + (N / 2) (1 - 2 / N)^t`, so the mean over 200 urns should follow that curve. Once
# relaxed, the count of one long run should be distributed as the binomial distribution of `N` balls with
# probability one half, of mean `N / 2` and variance `N / 4`.

steps = np.arange(301)
urns = np.array(
    [
        EhrenfestUrnSystem(n_balls=BALLS, random_state=seed).prepare().simulate(horizon=300).get_values('urn.n')
        for seed in range(200)
    ],
)
counts = np.asarray(
    EhrenfestUrnSystem(n_balls=BALLS, random_state=1).prepare().simulate(horizon=20000).get_values('urn.n'),
)
relaxed = counts[400:].astype(int)
values = np.arange(BALLS + 1)

fig, (relaxation, distribution) = plt.subplots(1, 2, figsize=(10, 4))
relaxation.plot(steps, urns.mean(axis=0), label='mean of 200 urns')
relaxation.plot(steps, BALLS / 2 + BALLS / 2 * (1 - 2 / BALLS) ** steps, 'k--', label='N/2 + (N/2)(1 - 2/N)^t')
relaxation.set_xlabel('step')
relaxation.set_ylabel('balls in the first box')
relaxation.set_title('Exponential relaxation of the mean')
relaxation.legend()
distribution.bar(values, np.bincount(relaxed, minlength=BALLS + 1) / relaxed.size, label='one run, after relaxation')
distribution.plot(values, [math.comb(BALLS, k) / 2**BALLS for k in values], 'ko-', markersize=3, label='binomial')
distribution.set_xlabel('balls in the first box')
distribution.set_ylabel('frequency')
distribution.set_title(f'Mean {relaxed.mean():.1f}, variance {relaxed.var():.1f}')
distribution.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the urn started full relaxes to the binomial distribution
# of mean `N / 2` and variance `N / 4`.

check_system(EhrenfestUrnSystem(n_balls=BALLS, random_state=0))
counts = np.asarray(
    EhrenfestUrnSystem(n_balls=40, random_state=0).prepare().simulate(horizon=20000).get_values('urn.n'),
)
assert counts[0] == 40
np.testing.assert_allclose(counts[:30], 20 + 20 * (1 - 2 / 40) ** np.arange(30), atol=8)
frequencies = np.bincount(counts[400:].astype(int), minlength=41) / counts[400:].size
binomial = np.array([math.comb(40, k) for k in range(41)]) / 2**40
assert np.abs(frequencies - binomial).max() < 0.02
np.testing.assert_allclose([counts[400:].mean(), counts[400:].var()], [20, 10], rtol=0.1)
