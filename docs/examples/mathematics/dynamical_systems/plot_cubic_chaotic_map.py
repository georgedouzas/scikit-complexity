"""
# Cubic chaotic map

Two hundred chaotic walkers start at 0 and spread out like random walkers. Every step is `2u - 1` for the current value
of the cubic map `u' = 15 u (u - 1/2)(u - 1) + u`, so the walk is deterministic and still fans out diffusively.
"""

# %%
# The walkers start with values of `u` spread regularly over the unit interval, as in Bertin's Figure 7.4, and walk for
# 250 steps. The system logs the positions `x` of all walkers, and the blueprint shows them over the whole run.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from skcomplex.core.analysis import displacement
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class CubicWalkElement(Element):
    """Walkers driven by a chaotic map, each with the value `u` of its map and its position `x`.

    Args:
        label:
            The label of the walkers.

        u:
            The initial value of the map, between 0 and 1, one per walker or shared.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The line the walkers live on, whose axis `x` makes `x` their position, or `None`.
    """

    _visual = ('points', {'position': 'x', 'states': ()})

    def __init__(
        self,
        label: str,
        *,
        u: object = 0.3,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.u = u
        self.x = x


class CubicWalkInteraction(Interaction):
    """Bertin's cubic chaotic map `u' = lam u (u - 1/2)(u - 1) + u` and the step `x' = x + 2 u - 1` it drives.

    Args:
        label:
            The label of the interaction.

        target:
            The walkers whose values `u` and positions `x` the map moves.

        lam:
            The nonlinearity of the map.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'walkers', lam: float = 15.0) -> None:
        super().__init__(label)
        self.target = target
        self.lam = lam

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of the map and the next position as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        u, x = context.target.u, context.target.x
        self.laws_: list[BaseLaw] = [
            UpdateLaw(u, context.lam * u * (u - 1 / 2) * (u - 1) + u),
            UpdateLaw(x, x + 2 * u - 1),
        ]


def _get_square_displacement(member: SimpleNamespace) -> Expression:
    """Return the squared position of a walker."""
    return member.x**2


class CubicChaoticMapSystem(BaseSystem):
    """Bertin's cubic chaotic map and the chaotic walk it drives.

    The walk spreads like a random walk.

    Every walker follows the map `u' = λ u (u - 1/2)(u - 1) + u` on the unit interval and moves by the step `x' = x + 2u
    - 1`. The fixed point `u = 1/2` is stable for `λ < 8`, a period-two cycle follows, and the map is chaotic at `λ =
    15`. The walkers start at `x = 0` with values of `u` spread regularly over the unit interval, so the mean position
    stays near 0 while the mean square position grows linearly in time, and the invariant density of `u` is not uniform.
    The system has the states `walkers.u` and `walkers.x` and the observables `displacement`, the mean position, and
    `square_displacement`, the mean square position.

    Args:
        n_walkers:
            The number of walkers of the ensemble.

        lam:
            The parameter `λ` of the map, between 0 and 16.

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
        - Bertin 2021
    """

    _topics = ('chaos', 'discrete map', 'random walk', 'diffusion')
    _observables = (
        Observable('displacement', group='walkers', variable='x'),
        Observable('square_displacement', _get_square_displacement, group='walkers'),
    )

    def __init__(
        self,
        *,
        n_walkers: int = 100,
        lam: float = 15.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.n_walkers = n_walkers
        self.lam = lam

    def _build_system(self) -> System:
        """Return the system of the walkers on a line and the map that drives them."""
        start = (np.arange(self.n_walkers) + 1 / 4) / self.n_walkers
        walkers = CubicWalkElement('walkers', u=start, n_members=self.n_walkers, space=ContinuousSpace(n_dim=1))
        return System(
            self.label,
            elements=[walkers],
            interactions=[CubicWalkInteraction('walk', target='walkers', lam=self.lam)],
        )


SYSTEM = 'cubic_chaotic_map'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/walkers/x', name='positions x', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CubicChaoticMapSystem(n_walkers=200, lam=15.0).prepare().simulate(observers=[observer], horizon=250)

# %%
# Diffusion of the chaotic walk and the density of the map
# --------------------------------------------------------
# The mean position should stay near 0 and the mean square position should grow linearly in time, as for a random walk.
# The slope is twice the diffusion coefficient, which the Green-Kubo sum `C_0 + 2 sum_k C_k` of the autocovariances
# `C_k` of the steps, measured over the ensemble up to lag 20, predicts. The negative `C_1` of anticorrelated steps
# makes the slope about a third of the step variance `C_0`.
# The histogram of `u` should be far from uniform, with peaks near both ends, as in Bertin's Figure 7.5.

times = np.asarray(trajectory.times)
steps = 2 * trajectory.get_values('walkers.u')[50:] - 1
covariances = [np.mean(steps[: len(steps) - lag] * steps[lag:]) for lag in range(21)]
predicted = covariances[0] + 2 * sum(covariances[1:])
fig, (spread, density) = plt.subplots(1, 2, figsize=(10, 4))
spread.plot(times, trajectory.get_values('square_displacement'), label=r'$\langle x_t^2 \rangle$')
spread.plot(times, trajectory.get_values('displacement'), label=r'$\langle x_t \rangle$')
spread.plot(times, predicted * times, '--', color='black', label='Green-Kubo slope')
spread.set_xlabel('step t')
spread.set_ylabel('moment of the position')
spread.set_title('Linear spreading without drift')
spread.legend()
density.hist(trajectory.get_values('walkers.u')[50:].ravel(), bins=50, range=(0, 1), density=True)
density.set_xlabel('u')
density.set_ylabel('density')
density.set_title('Invariant density of the cubic map, λ = 15')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the chaotic walk diffuses without drift and the map
# settles on its fixed point and its two-cycle at smaller `lam`.

STANDARD_DEVIATIONS = 4


check_system(CubicChaoticMapSystem(n_walkers=200, lam=15.0))

# Check that the chaotic walk has no drift, a linear mean square displacement, and anticorrelated steps.
trajectory = CubicChaoticMapSystem(n_walkers=1000).prepare().simulate(horizon=np.arange(1001.0))
times = np.asarray(trajectory.times)
square = np.asarray(trajectory.get_values('square_displacement'))
slope, _ = np.polyfit(times[100:], square[100:], 1)
assert slope > 0
assert np.corrcoef(times[100:], square[100:])[0, 1] > 0.99
assert np.all(np.abs(trajectory.get_values('displacement')[1:]) < STANDARD_DEVIATIONS * np.sqrt(square[1:] / 1000))
steps = 2 * trajectory.get_values('walkers.u')[100:] - 1
assert np.mean(steps[1:] * steps[:-1]) < -0.3 * np.mean(steps**2)

# Check that the displacement of the system reads the walker `x`, not the map value `u`, and spreads.
trajectory = CubicChaoticMapSystem(random_state=0).prepare().simulate(horizon=500)
analysis = displacement(trajectory)
steps = np.diff(trajectory.get_values('walkers.x'), axis=0)
np.testing.assert_allclose(analysis.msd[0], np.mean(steps**2), rtol=1e-06, atol=1e-12)
assert analysis.exponent > 0.8

# Check that the map settles on the fixed point 1/2 for λ = 5 and on a period-two cycle for λ = 10.
fixed = CubicChaoticMapSystem(n_walkers=3, lam=5.0).prepare().simulate(horizon=np.arange(401.0)).get_values('walkers.u')
cycle = (
    CubicChaoticMapSystem(n_walkers=3, lam=10.0).prepare().simulate(horizon=np.arange(401.0)).get_values('walkers.u')
)
assert np.allclose(fixed[-1], 0.5)
assert np.allclose(cycle[-1], cycle[-3])
assert np.all(np.abs(cycle[-1] - cycle[-2]) > 0.1)
