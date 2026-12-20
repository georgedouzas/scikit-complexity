"""
# Julia set

With the constant `c = -0.8 + 0.156i`, every starting point `z` iterates `z -> z^2 + c`. The points of the filled Julia
set stay bounded and the others escape, and the boundary between them is a connected curve with spirals at every
scale, because `c` lies inside the Mandelbrot set.
"""

# %%
# The example builds `JuliaSystem` on a lattice of 240 by 320 starting points. The map runs for 100
# steps, and the observer saves every fifth frame with the default blueprint, whose primary view is the image of the
# escape counts.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.mathematics.quadratic import MandelbrotSystem, Window
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

JULIA_WINDOW: Window = (-1.6, 1.6, -1.2, 1.2)


class JuliaSystem(BaseSystem):
    """The filled Julia set of `z -> z^2 + c` (Dilão 2023 §5.5).

    The set holds the starting points whose orbit stays bounded.

    Every site holds one starting point `z` of the window and iterates the map with the same constant `c`, and `n`
    counts the steps the orbit stays within the escape radius. For `c` in the Mandelbrot set the filled Julia set is
    connected, and outside it the set breaks into dust. The system has the field `plane`, its orbits `plane.z`, and its
    escape times `plane.n`.

    Args:
        c:
            The constant of the map.

        shape:
            The number of sites along the imaginary and the real axis.

        window:
            The smallest and largest real part, then the smallest and largest imaginary part, of the starting points.

        radius:
            The escape radius, at least 2 and at least `|c|`, so escaped orbits never return.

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
        - Dilão 2023
    """

    _topics = ('fractal', 'complex', 'map', 'lattice', 'escape time')

    def __init__(
        self,
        *,
        c: complex = -0.8 + 0.156j,
        shape: Sequence[int] = (240, 320),
        window: Window = JULIA_WINDOW,
        radius: float = 2.0,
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
        self.c = c
        self.shape = shape
        self.window = window
        self.radius = radius

    def _build_system(self) -> System:
        """Return the system of the starting points of the window and their escape."""
        points = MandelbrotSystem._get_plane(self.shape, self.window)
        return MandelbrotSystem._get_escape_system(self.label, self.shape, points, complex(self.c), self.radius)


SYSTEM = 'julia'
WINDOW = (-1.6, 1.6, -1.2, 1.2)

system = JuliaSystem(c=-0.8 + 0.156j, shape=(240, 320), window=WINDOW)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = system.prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Symmetry of the escape times
# ----------------------------
# The map commutes with `z -> -z`, so the escape count of `z` should equal that of `-z`, and the image should equal
# itself turned by half a turn. The histogram shows most points escape within a few steps, and a slowly decaying tail
# of points near the boundary takes many more.

counts = trajectory.get_lattice('plane.n')[-1]
mismatch = np.mean(counts != counts[::-1, ::-1])
fig, (image, histogram) = plt.subplots(1, 2, figsize=(11, 4))
image.imshow(np.log1p(counts), extent=WINDOW, cmap='magma')
image.set_xlabel('real part of z')
image.set_ylabel('imaginary part of z')
image.set_title(f'Escape counts, {mismatch:.1%} differ from the turned image')
histogram.hist(counts[counts < counts.max()].ravel(), bins=np.arange(1, 101), log=True)
histogram.set_xlabel('escape step')
histogram.set_ylabel('points')
histogram.set_title('Most points escape early')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the filled Julia set of `z -> z^2` is the unit disk.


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


check_system(JuliaSystem(c=-0.8 + 0.156j, shape=(240, 320), window=WINDOW))

# Check that the filled Julia set of `z -> z^2` keeps the points inside the unit circle and loses those outside.
trajectory = _run(JuliaSystem(c=0.0, shape=(201, 201), window=(-2, 2, -2, 2)), 100)
modulus, escapes = np.abs(trajectory.get_lattice('plane.z')[0]), trajectory.get_lattice('plane.n')[-1]
assert np.all(escapes[modulus < 0.99] == 100)
assert np.all(escapes[modulus > 1.01] < 100)

# Check that the escape reads its constant per point, and one constant for every point, after `set_params`.
system = MandelbrotSystem(shape=(5, 5), window=(-2, 2, -2, 2)).prepare().system_
assert system.prepare().simulate(horizon=10).get_lattice('plane.n')[-1][2, 3] == 3
escapes = system.set_params(escape__c=np.zeros(25, dtype=complex)).prepare().simulate(horizon=10)
assert np.all(escapes.get_lattice('plane.n')[-1] == 10)
julia = JuliaSystem(c=0.0, shape=(3, 3), window=(-0.5, 0.5, -0.5, 0.5)).prepare().system_
assert np.all(julia.prepare().simulate(horizon=10).get_lattice('plane.n')[-1] == 10)
assert np.all(julia.set_params(escape__c=1.0j * 3).prepare().simulate(horizon=10).get_lattice('plane.n')[-1] < 10)
