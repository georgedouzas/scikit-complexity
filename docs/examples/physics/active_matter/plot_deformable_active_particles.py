"""
# Deformable active particles of Ohta and Ohkuma

Self-propelled particles that deform as they move: their motion stretches them, and the stretched shape turns their
velocity. A shape that relaxes fast lets them move straight, while a slowly relaxing shape bends their paths into
circles, a bifurcation of their motion.
"""

# %%
# Twenty particles with the slow shape relaxation `kappa = 0.5` circle at constant speed. The default blueprint shows
# their positions, drawn larger than the system's visual does so they read in the gallery thumbnail, velocities, and
# deformations.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.physics.active_matter import DeformableActiveParticlesSystem

SYSTEM = 'deformable_active_particles'

visuals = {'cells': ('points', {'position': 'x', 'radius': 0.8})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', visuals=visuals, interval=4)
simulation = (
    DeformableActiveParticlesSystem(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(401) * 0.25)
)

# %%
# Straight and circular motion
# ----------------------------
# The circular solution, dashed, exists below `kappa ≈ 0.78` with the angular velocity
# `sqrt(a b (gamma - kappa / 2) - kappa²) / 2`. Particles started slowly should reach it for small `kappa`, while close
# to the threshold straight motion stays stable too and they keep moving straight.

kappas = np.linspace(0.1, 1.5, 15)
turning = []
for kappa in kappas:
    system = DeformableActiveParticlesSystem(n_particles=2, kappa=kappa, random_state=0)
    trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.25)
    velocity = np.asarray(trajectory.get_values('cells.v'))
    angle = np.unwrap(np.arctan2(velocity[..., 1], velocity[..., 0]), axis=0)
    turning.append(np.abs(angle[-1] - angle[-41]).mean() / 10.0)
theory = np.sqrt(np.clip(1.0 - kappas / 2 - kappas**2, 0, None)) / 2
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(kappas, turning, 'o', label='simulation')
ax.plot(kappas, theory, '--', color='black', label='circular solution')
ax.set_xlabel('relaxation rate kappa')
ax.set_ylabel('angular velocity')
ax.legend()
plt.show()
