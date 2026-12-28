"""
# Cascade classifier

Particles fed into the middle of a column of ten stages are carried up or down by the air flow from stage to stage.
With 60% of the material going up at every stage, the stages fill to a steady profile, and most of the feed leaves
at the top as the fine product.
"""

# %%
# The example builds `CascadeClassifierSystem` with ten stages, the upward fraction `k = 0.6`, and a unit feed into
# the middle stage, and runs for 50 time units. The blueprint shows the accumulated fine and coarse products in one time
# series view, where the fine product grows faster.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class StageElement(Element):
    """Stage of a process, a stock of material `m`.

    Args:
        label:
            The label of the stage.

        m:
            The initial material of the stage.
    """

    def __init__(self, label: str, *, m: Annotated[object, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.m = m


class FeedInteraction(Interaction):
    """Constant feed of material into a stage, at the rate `feed`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the stage that receives the feed.

        feed:
            The feed rate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        feed: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.feed = feed

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the constant feed of the stage.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.m').diff(context.get_value('time')),
                rate=context.get_value('feed'),
            ),
        ]


class StageSplitInteraction(Interaction):
    """Material that leaves a stage at unit rate, a fraction `k` upwards and `1 - k` downwards.

    The flow `up` carries `k m` to the stage above and the flow `down` carries `(1 - k) m` to the stage below.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the stage the material leaves.

        above:
            The path of the stage above.

        below:
            The path of the stage below.

        k:
            The distribution coefficient, the fraction of material moving up.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        above: Role,
        below: Role,
        k: Annotated[float, RealSet.closed(0, 1)] = 0.6,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.above = above
        self.below = below
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows up and down out of the stage.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        m = s.get_value(f'{self.target}.m')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target={m: -1, s.get_value(f'{self.above}.m'): +1}, rate=s.get_value('k') * m, label='up'),
            DynamicLaw(
                target={m: -1, s.get_value(f'{self.below}.m'): +1},
                rate=(1 - s.get_value('k')) * m,
                label='down',
            ),
        ]


class CascadeClassifierSystem(BaseSystem):
    """A cascade classifier, a column of stages that separates particles.

    An air flow separates them. The particles separated are of a narrow size class. Material leaves every stage at unit
    rate, a fraction `k` upwards and `1 - k` downwards. The top stage releases into the fine product and the bottom
    stage into the coarse product. Material of one size class is fed into one stage at a constant rate. At steady state
    the share of the feed that ends in the fine product is
    `F_f = (1 - ((1 - k) / k)^(z + 1 - i)) / (1 - ((1 - k) / k)^(z + 1))` for `z` stages and feeding at stage `i`
    counted from the top, Barsky's fractional extraction.

    The system has the material `stage_<i>.m` of each stage from the top, and the accumulated products `fine.m` and
    `coarse.m`.

    Args:
        n_stages:
            The number of stages `z`.

        k:
            The distribution coefficient, the fraction of material moving up from a stage.

        feed_stage:
            The stage that receives the feed, counted from 1 at the top, or `None` for the middle stage.

        feed:
            The feed rate.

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
        - Barsky 2020
    """

    _topics = ('separation', 'cascade', 'stocks and flows', 'ode')

    def __init__(
        self,
        *,
        n_stages: int = 10,
        k: float = 0.6,
        feed_stage: int | None = None,
        feed: float = 1.0,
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
        self.n_stages = n_stages
        self.k = k
        self.feed_stage = feed_stage
        self.feed = feed

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        entry = (self.n_stages + 1) // 2 if self.feed_stage is None else self.feed_stage
        stages = [StageElement(f'stage_{index}') for index in range(1, self.n_stages + 1)]
        labels = ['fine', *(stage.label for stage in stages), 'coarse']
        interactions = [
            FeedInteraction('feed', target=f'stage_{entry}', feed=self.feed),
            *(
                StageSplitInteraction(
                    f'split_{index}',
                    target=labels[index],
                    above=labels[index - 1],
                    below=labels[index + 1],
                    k=self.k,
                )
                for index in range(1, self.n_stages + 1)
            ),
        ]
        return System(
            self.label,
            components=[StageElement('fine'), *stages, StageElement('coarse'), *interactions],
        )


SYSTEM = 'cascade_classifier'

products = rrb.TimeSeriesView(
    origin='/',
    contents=['/fine/m', '/coarse/m'],
    name='products',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    products,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = CascadeClassifierSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(101) * 0.5, observers=[observer])

# %%
# Barsky's fractional extraction
# ------------------------------
# At steady state the share of the feed that leaves as the fine product should be
# `F_f = (1 - ((1 - k) / k)^(z + 1 - i)) / (1 - ((1 - k) / k)^(z + 1))` for `z` stages fed at stage `i` from the top.
# The rate of growth of the fine product at the end of a long run, against the unit feed, should follow this curve for
# every upward fraction `k`.

z = 10
fractions = np.linspace(0.3, 0.7, 9)
shares = []
for k in fractions:
    run = CascadeClassifierSystem(k=float(k)).prepare().simulate(horizon=np.arange(301.0))
    shares.append(run.get_values('fine.m')[-1] - run.get_values('fine.m')[-2])
grid = np.linspace(0.3, 0.7, 200)
feed = z // 2
ratio = (1 - grid) / grid
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(grid, (1 - ratio ** (z + 1 - feed)) / (1 - ratio ** (z + 1)), color='black', label='Barsky')
ax.plot(fractions, shares, 'o', label='simulation')
ax.set_xlabel('upward fraction k')
ax.set_ylabel('share of the feed in the fine product')
ax.set_title('Fractional extraction of a ten-stage cascade')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the share of the feed in the fine product matches
# Barsky's fractional extraction.

check_system(CascadeClassifierSystem())

for n_stages, k, feed_stage in [(10, 0.6, None), (10, 0.45, 3)]:
    composite = CascadeClassifierSystem(n_stages=n_stages, k=k, feed_stage=feed_stage).prepare().system_
    fine = composite.simulate(horizon=np.arange(41) * 10.0).get_values('fine.m')
    entry = (n_stages + 1) // 2 if feed_stage is None else feed_stage
    ratio = (1 - k) / k
    expected = (1 - ratio ** (n_stages + 1 - entry)) / (1 - ratio ** (n_stages + 1))
    assert np.isclose((fine[-1] - fine[-11]) / 100, expected, rtol=1e-4)
