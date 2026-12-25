"""
# Inverse iteration of Julia sets

The quadratic map `z -> z² + omega` pushes points away from its Julia set, so its two inverse branches `±√(z - omega)`
pull them onto it. Choosing a branch at random at every step, a cloud of points settles on the Julia set within a few
steps: a random function system with a fractal attractor.
"""

# %%
# Five thousand points iterate 30 steps at Douady's rabbit, `omega = -0.123 + 0.745 i`. After the run the points of
# the last step are logged as points of the plane, which the blueprint shows.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import sqrt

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


class InverseJuliaPointElement(Element):
    """Points of the inverse iteration of `z -> z² + omega`, each with its point `z`.

    An `InverseJuliaInteraction` moves every point to a square root of `z - omega` drawn at random.

    Args:
        label:
            The label of the points.

        z:
            The initial point, one per member or shared.

        n_members:
            The number of points, or `None` for one.
    """

    def __init__(self, label: str, *, z: object = 0.5, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.z = z


class InverseJuliaInteraction(Interaction):
    """Move of a point to a random square root of `z - omega`.

    The point moves to `+√(z - omega)` with probability `p` and to `-√(z - omega)` otherwise, with the principal square
    root, drawn anew at every step for every member of a bound group.

    Args:
        label:
            The label of the interaction.

        target:
            The points whose value `z` the interaction moves.

        omega:
            The constant of the quadratic map.

        p:
            The probability of the positive square root.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'points',
        omega: complex = 0.0,
        p: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the move to the square root drawn in the step as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        z = context.target.z
        root = sqrt(z - context.omega)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=z, update=(2 * draw('branch', 'bernoulli', p=context.p) - 1) * root),
        ]


class InverseJuliaSystem(BaseSystem):
    """The random function system `z -> ±√(z - omega)`.

    Its points settle on the Julia set of `z² + omega`.

    At every step each point moves to the positive square root of `z - omega` with probability `p` and to the negative
    one otherwise (Dilão 2023, Exercise 5.8). Both branches invert the quadratic map `z -> z² + omega`, which repels its
    Julia set, so the inverse branches attract the points onto the Julia set, drawn by the chaos game with weights `p`
    and `1 - p`. For `omega = 0` the Julia set is the unit circle, and the default is Douady's rabbit. The system has
    the points `points.z`.

    Args:
        omega:
            The constant of the quadratic map.

        p:
            The probability of the positive square root.

        n_points:
            The number of points, started uniformly in the square of side 2 about the origin.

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
        - Barnsley 1988
        - Dilão 2023
    """

    _topics = ('fractal', 'complex', 'iterated function system', 'random map', 'julia set')

    def __init__(
        self,
        *,
        omega: complex = -0.123 + 0.745j,
        p: float = 0.5,
        n_points: int = 5000,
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
        self.omega = omega
        self.p = p
        self.n_points = n_points

    def _build_system(self) -> System:
        """Return the system of the points and their random inverse map."""
        rng = check_random_state(self.random_state)
        start = rng.uniform(-1.0, 1.0, self.n_points) + 1j * rng.uniform(-1.0, 1.0, self.n_points)
        inverse = InverseJuliaInteraction('inverse', target='points', omega=complex(self.omega), p=self.p)
        return System(
            self.label,
            elements=[InverseJuliaPointElement('points', z=start, n_members=self.n_points)],
            interactions=[inverse],
        )


SYSTEM = 'inverse_julia'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(
        origin='/julia',
        name='Julia set',
        visual_bounds=rrb.VisualBounds2D(x_range=[-150, 150], y_range=[-120, 120]),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=30)
trajectory = InverseJuliaSystem(random_state=0).prepare().simulate(horizon=np.arange(31), observers=[observer])
z = trajectory.get_values('points.z')[-1]
observer.recording_.log(
    'julia',
    rr.Points2D(100 * np.column_stack([z.real, -z.imag]), radii=0.4, colors=[90, 170, 255]),
    static=True,
)
observer.recording_.flush()

# %%
# Julia sets and the weight of the branches
# -----------------------------------------
# The attractor should be the unit circle for `omega = 0`, connected sets such as the basilica and Douady's rabbit for
# constants inside the Mandelbrot set, and dust for a constant outside it, such as `omega = 0.3`. Weighting the
# positive root more, `p = 0.9`, should crowd the points on part of the set without changing the set (Dilão, Exercise
# 5.8).

cases = [(0.0, 0.5), (-1.0, 0.5), (-0.123 + 0.745j, 0.5), (-0.123 + 0.745j, 0.9), (0.3, 0.5), (-0.8 + 0.2j, 0.5)]
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for axis, (omega, p) in zip(axes.ravel(), cases, strict=True):
    run = InverseJuliaSystem(omega=omega, p=p, n_points=8000, random_state=0).prepare().simulate(horizon=40)
    points = run.get_values('points.z')[-1]
    axis.plot(points.real, points.imag, ',', color='C0')
    axis.set_aspect('equal')
    axis.set_title(f'omega = {omega:g}, p = {p}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the inverse iteration carries its points onto the Julia
# set.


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


check_system(InverseJuliaSystem(random_state=0))

# Check that the random square roots of `z` carry every point onto the Julia set `|z| = 1` of `z²`.
z = _run(InverseJuliaSystem(omega=0.0, n_points=200, random_state=0), 30).get_values('points.z')[-1]
np.testing.assert_allclose(np.abs(z), 1.0, atol=1e-6)

# Check that the points of Douady's rabbit stay bounded under the forward map and spread over the whole set.
omega = -0.123 + 0.745j
z = _run(InverseJuliaSystem(omega=omega, n_points=500, random_state=0), 30).get_values('points.z')[-1]
forward = z.copy()
for _ in range(20):
    forward = forward**2 + omega
assert np.abs(forward).max() < 2
assert np.ptp(z.real) > 1.5
