"""
# Allen-Cahn

An order parameter that is free to change locally, such as the magnetisation of a quenched magnet, orders into domains
of its two values, and the walls between them move to shorten themselves. Small domains shrink and vanish, so the
pattern coarsens and its domains grow as the square root of time. The image shows the order parameter at the end of the
run: large yellow and purple domains with smooth, gently curved walls.
"""

# %%
# The example builds `AllenCahnSystem` on a periodic square of 128 sites with unit spacing, from noise of
# amplitude 0.05 around 0. The catalog defaults integrate it with exponential time differencing, and the default
# blueprint shows the order parameter as an image, one frame per time unit.

import math

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.ordering import AllenCahnSystem, LandauEnergyInteraction, PhaseFieldElement
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.solvers import SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System

SYSTEM = 'allen_cahn'

system = AllenCahnSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Coarsening by curvature
# -----------------------
# The walls move at a speed set by their curvature, so the length of wall per unit area falls as `t^(-1/2)` (Allen and
# Cahn 1979, Bray 1994). The wall density, the fraction of neighbouring pairs of sites with opposite signs, should
# follow a line of slope -1/2 on log-log axes once the domains have formed. The mean of the order parameter is not
# conserved: it wanders as domains of one sign win over the other.

phi = trajectory.get_lattice('mixture.phi')
times = trajectory.times
signs = np.sign(phi)
walls = 0.5 * (
    (signs != np.roll(signs, 1, axis=1)).mean(axis=(1, 2)) + (signs != np.roll(signs, 1, axis=2)).mean(axis=(1, 2))
)
late = times >= 10
slope = np.polyfit(np.log(times[late]), np.log(walls[late]), 1)[0]

fig, (density, mean) = plt.subplots(1, 2, figsize=(10, 4))
density.loglog(times[1:], walls[1:], 'o', markersize=3, label='wall density')
density.loglog(times[late], walls[late][0] * (times[late] / times[late][0]) ** -0.5, 'k--', label='t^(-1/2)')
density.set_xlabel('time')
density.set_ylabel('fraction of neighbouring pairs across a wall')
density.set_title(f'Walls shorten with slope {slope:.2f}')
density.legend()
mean.plot(times, phi.mean(axis=(1, 2)))
mean.set_xlabel('time')
mean.set_ylabel('mean order parameter')
mean.set_title('The order parameter is not conserved')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a phase field without interactions keeps its order parameter, a
# non-conserved field falls into the nearer well while a conserved one keeps its mean, and System A from an off-critical
# mean relaxes to the uniform phase of its sign.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(AllenCahnSystem(random_state=0))
phi = np.linspace(-1.0, 1.0, 8)
field = PhaseFieldElement('mixture', phi=phi, space=LatticeSpace((8,)))
held = System(elements=[field]).prepare().simulate(horizon=_horizon(1, 0.5))
np.testing.assert_allclose(held.get_values('mixture.phi')[-1], phi)


def _relax(conserved):
    """Return the order parameter of a periodic line relaxing in the Landau free energy."""
    phi = 0.1 * np.sin(2 * np.pi * np.arange(32) / 32) + 0.2
    field = PhaseFieldElement('mixture', phi=phi, space=LatticeSpace((32,), spacing=0.5))
    energy = LandauEnergyInteraction('energy', target='mixture', kappa=0.5, conserved=conserved)
    system = System(elements=[field], interactions=[energy])
    return system.prepare().simulate(horizon=np.arange(41.0)).get_values('mixture.phi')


np.testing.assert_allclose(_relax(conserved=False)[-1], 1.0, atol=1e-3)
conserved = _relax(conserved=True)
assert math.isclose(conserved[-1].mean(), conserved[0].mean(), rel_tol=1e-9)
off_critical = AllenCahnSystem(
    shape=(32, 32),
    length=32.0,
    mean=0.1,
    solver=SplitSolver(method='etdrk4', dt=0.2),
    random_state=0,
)
phi = off_critical.prepare().simulate(horizon=_horizon(100, 20)).get_lattice('mixture.phi')
np.testing.assert_allclose(phi[-1], 1.0, atol=1e-3)
