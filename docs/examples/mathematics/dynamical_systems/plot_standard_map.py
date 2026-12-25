"""
# Standard map

Above the critical kick `K ≈ 0.97` the phase plane of the kicked rotor splits into a chaotic sea, which orbits wander
over and diffuse through in momentum, and regular islands of invariant curves around stable periodic orbits, which
orbits never leave.
"""

# %%
# The system runs from the golden-mean torus at `K = 1.2` and logs the angle and the momentum as time series. Orbits
# from 40 starting points on a line across the plane, iterated for 400 steps each, are logged once as points in the
# plane of the angle and the momentum modulo 2π, and the blueprint puts this phase portrait first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import pi, sin

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import mod
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

GOLDEN_MEAN = (math.sqrt(5) - 1) / 2


class StandardMapInteraction(Interaction):
    """The kick of the Chirikov standard map `p' = p + K sin θ`, `θ' = θ + p'`.

    The angle is taken modulo 2π and the momentum is kept on the real line.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose angle `theta` and momentum `p` the map moves.

        K:
            The kick strength.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'map', K: float = 1.2) -> None:
        super().__init__(label)
        self.target = target
        self.K = K

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the kick of the momentum and the rotation of the angle as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        theta, p = context.target.theta, context.target.p
        kicked = p + context.K * sin(theta)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=p, update=kicked),
            DynamicLaw(target=theta, update=mod(theta + kicked, 2 * pi)),
        ]


class StandardMapSystem(BaseSystem):
    """The Chirikov standard map `p' = p + K sin θ`, `θ' = θ + p'`.

    The map has global chaos above K ≈ 0.9716.

    The last invariant circle that spans the angle, the golden-mean torus, breaks at K ≈ 0.971635. The angle is taken
    modulo 2π and the momentum is kept on the real line, so its spread measures diffusion. The system has the states
    `map.theta` and `map.p`, and the kick strength `kick.K`.

    Args:
        theta:
            The initial angle.

        p:
            The initial momentum, by default on the golden-mean torus of the unkicked rotor.

        K:
            The kick strength.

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
        - Chirikov 1979
        - Datseris and Parlitz 2022
        - Dilão 2023
        - Lindgren 2024
    """

    _topics = ('chaos', 'discrete map', 'hamiltonian', 'kam')

    def __init__(
        self,
        *,
        theta: float = 0.0,
        p: float = 2 * math.pi * GOLDEN_MEAN,
        K: float = 1.2,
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
        self.theta = theta
        self.p = p
        self.K = K

    def _build_system(self) -> System:
        """Return the system of the map and its kick."""
        return System(
            self.label,
            elements=[Element('map', values={'theta': self.theta, 'p': self.p})],
            interactions=[StandardMapInteraction('kick', target='map', K=self.K)],
        )


SYSTEM = 'standard_map'


def orbits(K, starts, until):
    """Return the angle and the unwrapped momentum of the orbits from several starting points."""
    system = StandardMapSystem(K=K).prepare()
    runs = [system.prepare({'map.theta': theta, 'map.p': p}).simulate(horizon=until) for theta, p in starts]
    return np.array([run.get_values('map.theta') for run in runs]), np.array([run.get_values('map.p') for run in runs])


# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/phase_portrait',
            name='phase portrait',
            visual_bounds=rrb.VisualBounds2D(x_range=[-5, 633], y_range=[-633, 5]),
        ),
        rrb.TimeSeriesView(origin='/map', name='angle and momentum', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=4)
trajectory = StandardMapSystem().prepare().simulate(horizon=np.arange(1001), observers=[observer])
rng = np.random.default_rng(0)
starts = np.column_stack([np.linspace(0.1, 2 * np.pi - 0.1, 40), np.linspace(0.05, 2 * np.pi - 0.05, 40)])
theta, p = orbits(1.2, starts, until=400)
colors = np.repeat(rng.integers(60, 256, size=(40, 3)), theta.shape[1], axis=0)
points = np.column_stack([100 * theta.ravel(), -100 * np.mod(p, 2 * np.pi).ravel()])
observer.recording_.log('phase_portrait', rr.Points2D(points, radii=0.8, colors=colors), static=True)
observer.recording_.flush()

# %%
# Diffusion in momentum
# ---------------------
# Below the critical kick the invariant curves that span the angle should block the momentum, so the spread of an
# ensemble should stay bounded. Above it the spread should grow linearly in time, as a random walk, with the diffusion
# coefficient near the random-phase value `K² / 4` for large kicks. Close to the critical kick the walk should be much
# slower, since orbits stick to the remnants of the broken invariant curves: at `K = 1.2` the ensemble started near
# `p = 0` should not yet have spread in 300 steps.

ensemble = np.column_stack([rng.uniform(0, 2 * np.pi, 100), rng.uniform(0, 0.1, 100)])
fig, (portrait, spread) = plt.subplots(1, 2, figsize=(11, 4.5))
portrait.scatter(points[:, 0] / 100, -points[:, 1] / 100, s=0.2, c=colors / 255)
portrait.set_xlabel(r'angle $\theta$')
portrait.set_ylabel('momentum p mod 2π')
portrait.set_title('Chaotic sea and regular islands at K = 1.2')
for K in (0.8, 1.2, 2.5, 5.0):
    _, momenta = orbits(K, ensemble, until=300)
    variance = np.var(momenta - momenta[:, :1], axis=0)
    spread.loglog(np.arange(1, 301), variance[1:] / K**2, label=f"K = {K}")
spread.loglog([1, 300], [0.5, 150], color='black', linestyle='--', label='random phases $2 D t / K^2$')
spread.set_xlabel('step')
spread.set_ylabel(r'variance of $p$ / $K^2$')
spread.set_title('Bounded below the critical kick, diffusive above')
spread.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the standard map diffuses in momentum above the critical
# kick and stays bounded below it.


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


def _momentum_range(K, theta, iterations):
    """Return the spread of the momentum of a standard map orbit started near the golden-mean torus."""
    momentum = _run(StandardMapSystem(theta=theta, p=2 * math.pi * GOLDEN_MEAN, K=K), iterations).get_values('map.p')
    return momentum.max() - momentum.min()


GOLDEN_MEAN = (math.sqrt(5) - 1) / 2


CRITICAL_KICK = 0.971635


check_system(StandardMapSystem())

# Check that a standard map orbit diffuses in momentum above K = 0.971635 and stays bounded below it.
assert _momentum_range(CRITICAL_KICK + 0.23, 0.0, 20000) > 4 * math.pi
assert all(_momentum_range(CRITICAL_KICK - 0.02, theta, 10000) < 2 * math.pi for theta in (0.0, math.pi / 2))
