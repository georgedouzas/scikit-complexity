"""
# Pólya urn

Each draw adds another ball of the drawn colour, so early luck is reinforced: the share of red balls
in each of six urns wanders at first and then freezes at its own random limit.
"""

# %%
# Six urns start with one red and one blue ball and make 200 draws. The system logs the number of balls of every
# colour, red first. After the run the share of red in every urn is logged as a time series, and the blueprint puts
# it first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, vector
from scipy import stats

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, JumpLaw, UpdateLaw
from skcomplex.components.laws.utils import draw, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

TIMES = ('continuous', 'discrete')


MIN_COLOURS = 2


class PolyaUrnElement(Element):
    """Urns of balls of several colours, counted by colour.

    Args:
        label:
            The label of the urns.

        balls:
            The initial number of balls of every colour, one row per urn for a group of urns.

        n_members:
            The number of urns, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        balls: Annotated[object, NN] = (1.0, 1.0),
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.balls = balls


class PolyaDrawInteraction(Interaction):
    """The draws of Pólya's urn, where a drawn ball returns with `added` extra balls of its colour.

    The draws of every urn happen at the times of a Poisson process of rate 1, so the number of draws by time `t` is a
    Poisson number of mean `t`. A draw picks a colour with probability proportional to its number of balls, so the
    sequence of draws is that of Pólya's urn in discrete time.

    Args:
        label:
            The label of the interaction.

        target:
            The urns whose balls the draws add to.

        added:
            The number of balls of the drawn colour added after every draw.
    """

    _law_classes = (JumpLaw,)

    def __init__(self, label: str, *, target: Role = 'urns', added: int = 1) -> None:
        super().__init__(label)
        self.target = target
        self.added = added

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw of a ball of every colour as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        balls = context.target.balls
        total = sum(balls)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(jumps={'jump': {'frequency': count / total, 'change': {count: self.added}}}) for count in balls
        ]


class PolyaStepInteraction(Interaction):
    """The draws of Pólya's urn in discrete time, one draw in every urn per step.

    A draw picks a colour with probability proportional to its number of balls and adds `added` balls of that colour.

    Args:
        label:
            The label of the interaction.

        target:
            The urns whose balls the draws add to.

        added:
            The number of balls of the drawn colour added after every draw.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'urns', added: int = 1) -> None:
        super().__init__(label)
        self.target = target
        self.added = added

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the draw of one ball in every urn as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        balls = context.target.balls
        drawn = draw('colour', 'categorical', weights=list(balls))
        added = [count + self.added * where(drawn == colour, 1, 0) for colour, count in enumerate(balls)]
        self.laws_: list[BaseTerm] = [DynamicLaw(target=balls, update=vector(added))]


class PolyaUrnSystem(BaseSystem):
    """Independent Pólya urns of balls of two or more colours.

    The shares of the colours converge to a random limit with a Dirichlet law.

    The limit of the shares follows `Dirichlet(balls / added)`, so the share of one colour follows a beta law, uniform
    for one ball of each of two colours and one added ball. In continuous time the draws of every urn happen at the
    times of a Poisson process of rate 1, so a frame is not a draw, and in discrete time every step draws one ball in
    every urn. The system has the state `urns.balls`, the number of balls of every colour, of shape
    `(n_urns, n_colours)`.

    Args:
        n_urns:
            The number of independent urns.

        balls:
            The initial number of balls of every colour, at least two colours.

        added:
            The number of balls of the drawn colour added after every draw.

        time:
            The time of the draws, `'continuous'` for draws at the times of a Poisson process of rate 1 or
            `'discrete'` for one draw per step.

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

    Raises:
        ValidationError:
            The time is unknown, or there are fewer than two colours.

    References:
        - Eggenberger and Pólya 1923
        - Thurner et al. 2018
    """

    _topics = ('urn', 'reinforcement', 'jump process', 'history dependence')

    def __init__(
        self,
        *,
        n_urns: int = 10,
        balls: npt.ArrayLike = (1, 1),
        added: int = 1,
        time: str = 'continuous',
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
        self.n_urns = n_urns
        self.balls = balls
        self.added = added
        self.time = time

    def _build_system(self) -> System:
        """Return the system of the urns and their draws in the chosen time."""
        if self.time not in TIMES:
            error_msg = f'Unknown time {self.time!r}. Use one of {", ".join(TIMES)}.'
            raise ValidationError(error_msg)
        balls = np.asarray(self.balls, dtype=float)
        if balls.ndim != 1 or balls.size < MIN_COLOURS:
            error_msg = f'The urns of {self.label!r} hold balls={self.balls!r}. Give the counts of two or more colours.'
            raise ValidationError(error_msg)
        draws = PolyaDrawInteraction if self.time == 'continuous' else PolyaStepInteraction
        return System(
            self.label,
            elements=[PolyaUrnElement('urns', balls=np.tile(balls, (self.n_urns, 1)), n_members=self.n_urns)],
            interactions=[draws('draws', target='urns', added=self.added)],
        )


SYSTEM = 'polya_urn'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/share', name='share of red balls', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = PolyaUrnSystem(n_urns=6, random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201.0))
balls = trajectory.get_values('urns.balls')
share = balls[..., 0] / balls.sum(axis=-1)
for urn in range(6):
    observer.recording_.send_columns(
        f'share/urn_{urn}',
        indexes=[rr.TimeColumn('sim_time', duration=trajectory.times)],
        columns=rr.Scalars.columns(scalars=share[:, urn]),
    )
observer.recording_.flush()

# %%
# Beta limits
# -----------
# The share of red balls should converge in every urn, and over 2000 urns its limit should follow the beta distribution
# `Beta(red, blue)`: uniform for one ball of each colour, and `Beta(2, 1)`, of density `2x`, when the urn starts with
# two red balls and one blue.

fig, (shares, limits) = plt.subplots(1, 2, figsize=(11, 4))
shares.plot(trajectory.times, share)
shares.set_xlabel('draw')
shares.set_ylabel('share of red balls')
shares.set_title('Each urn freezes at its own share')
grid = np.linspace(0, 1, 100)
for red, color in ((1, 'C0'), (2, 'C1')):
    urns = PolyaUrnSystem(n_urns=2000, balls=(red, 1), random_state=1).prepare().simulate(horizon=np.arange(201.0))
    balls = urns.get_values('urns.balls')[-1]
    share = balls[:, 0] / balls.sum(axis=1)
    limits.hist(share, bins=20, range=(0, 1), density=True, alpha=0.5, color=color, label=f'red = {red}, blue = 1')
    limits.plot(grid, stats.beta.pdf(grid, red, 1), color=color)
limits.set_xlabel('share of red after 200 draws')
limits.set_ylabel('density')
limits.set_title('Limits follow Beta(red, blue)')
limits.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Pólya urns reach their uniform and Dirichlet limits in
# discrete and continuous time.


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


check_system(PolyaUrnSystem(n_urns=6, random_state=0))

# Check that the shares of the first colour of urns started with one ball of each colour are uniform.
balls = _run(PolyaUrnSystem(n_urns=300), 60).get_values('urns.balls')[-1]
assert balls.shape == (300, 2)
np.testing.assert_allclose(balls.sum(axis=1).mean(), 62, rtol=0.05, atol=0.0)
shares = balls[:, 0] / balls.sum(axis=1)
np.testing.assert_allclose(shares.mean(), 0.5, rtol=0.0, atol=0.05)
assert stats.kstest(shares, 'uniform').pvalue > 0.01

# Check that two discrete draws give two balls of the first colour in about a third of the urns.
balls = _run(PolyaUrnSystem(n_urns=3000, time='discrete'), 2).get_values('urns.balls')[-1]
assert set(balls.sum(axis=1).tolist()) == {4.0}
np.testing.assert_allclose((balls[:, 0] == 3).mean(), 1 / 3, rtol=0.0, atol=0.03)

# Check that the share of the third colour of `balls=(1, 1, 2)` has mean 1/2 and variance 1/20.
balls = _run(PolyaUrnSystem(n_urns=3000, balls=(1, 1, 2), time='discrete'), 400).get_values('urns.balls')[-1]
assert balls.shape == (3000, 3)
shares = balls[:, 2] / balls.sum(axis=1)
np.testing.assert_allclose(shares.mean(), 1 / 2, rtol=0.0, atol=0.02)
np.testing.assert_allclose(shares.var(), 1 / 20, rtol=0.1, atol=0.0)

# Check that continuous urns of three colours gain one ball per unit of time on average.
balls = _run(PolyaUrnSystem(n_urns=500, balls=(1, 1, 2)), 30).get_values('urns.balls')[-1]
np.testing.assert_allclose(balls.sum(axis=1).mean(), 34, rtol=0.05, atol=0.0)

# Check that an unknown time raises a validation error naming the times.
with expect_error(ValidationError, 'discrete'):
    PolyaUrnSystem(time='daily').prepare()

# Check that an urn of one colour raises a validation error asking for two or more.
with expect_error(ValidationError, 'two or more colours'):
    PolyaUrnSystem(balls=(3,)).prepare()
