"""
# Mandelbrot set

Every point `c` of the plane iterates `z -> z^2 + c` from zero. The points of the Mandelbrot set never leave the disk
of radius 2, so their escape count keeps growing, while every other point escapes after a few steps and its count
stops. The escape times draw bands that wrap ever closer around the set as the run goes on.
"""

# %%
# The example builds `MandelbrotSystem` on a lattice of 240 by 300 points that covers the set. The map runs
# for 100 steps, and the observer saves every fifth frame with the default blueprint, whose primary view is the image
# of the escape counts.

import math

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.mathematics.quadratic import MandelbrotSystem
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'mandelbrot'
WINDOW = (-2.2, 0.8, -1.2, 1.2)

system = MandelbrotSystem(shape=(240, 300), window=WINDOW)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = system.prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Escape times and the area of the set
# ------------------------------------
# The points still bounded after `k` steps cover a region that shrinks towards the set as `k` grows. Its area should
# fall quickly at first and then level off near the area of the Mandelbrot set, about 1.506.

counts = trajectory.get_lattice('plane.n')
cell = (WINDOW[1] - WINDOW[0]) / (counts.shape[2] - 1) * (WINDOW[3] - WINDOW[2]) / (counts.shape[1] - 1)
steps = trajectory.times
bounded = (counts == steps[:, np.newaxis, np.newaxis]).sum(axis=(1, 2)) * cell
fig, (image, area) = plt.subplots(1, 2, figsize=(11, 4))
image.imshow(np.log1p(counts[-1]), extent=WINDOW, cmap='magma')
image.set_xlabel('real part of c')
image.set_ylabel('imaginary part of c')
image.set_title('Escape counts after 100 steps (log scale)')
area.plot(steps[1:], bounded[1:])
area.axhline(1.506, color='black', linestyle='--', label='area of the set')
area.set_xscale('log')
area.set_xlabel('step')
area.set_ylabel('area of the bounded points')
area.set_title('The bounded region shrinks to the set')
area.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the escape times of the Mandelbrot set are right and
# symmetric about the real axis.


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


check_system(MandelbrotSystem(shape=(240, 300), window=WINDOW))

# Check that `c = 1` escapes at step 3 and that `c = -1`, `c = -2`, and `c = i` never escape in 100 steps.
escapes = _run(MandelbrotSystem(shape=(5, 5), window=(-2, 2, -2, 2)), 100).get_lattice('plane.n')[-1]
assert escapes[2, 3] == 3
assert escapes[2, 1] == escapes[2, 0] == escapes[1, 2] == 100

# Check that the escape times on a window symmetric about the real axis equal their mirror image.
escapes = _run(MandelbrotSystem(shape=(61, 80), window=(-2.2, 0.8, -1.2, 1.2)), 60).get_lattice('plane.n')[-1]
assert np.array_equal(escapes, escapes[::-1])
assert escapes.min() < escapes.max()
