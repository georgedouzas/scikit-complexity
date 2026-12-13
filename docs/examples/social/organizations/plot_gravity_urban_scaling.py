"""
# Gravity system of urban scaling

If the chance that two residents interact decays as `r^-gamma`, and a city of `N` residents covers the area `N^alpha`,
the total interaction of a city grows as `N^(2 - alpha gamma / 2)`: faster than its population for a small enough decay,
the
increasing returns of urban scaling.
"""

# %%
# The system sums the interaction of each of 400 residents with all the others once, at positions drawn in a disc.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.analysis import scaling
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import sweep
from skcomplex.systems.social.organizations import GravityUrbanScalingSystem

SYSTEM = 'gravity_urban_scaling'

system = GravityUrbanScalingSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Total interaction against the population
# ----------------------------------------
# A `sweep` varies the population, and `scaling(kind='power')` fits the exponent.

populations = [100, 200, 400, 800]
bounds = {'population': populations, 'gamma': [1.0]}
scoring = {'total': lambda trajectory: float(trajectory.get_values('total_contacts')[0])}
result = sweep(GravityUrbanScalingSystem(random_state=0), bounds, scoring=scoring, horizon=1.0)
totals = result['score_total']
fit = scaling(totals, kind='power', kind_params={'control_values': populations, 'critical': 0.0, 'above': True})
exponent = float(np.ravel(fit.exponent)[0])
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(populations, totals, 'o', label=f'fitted exponent {exponent:.2f}')
ax.loglog(populations, totals[0] * (np.array(populations) / populations[0]) ** 1.5, color='black', label='exponent 1.5')
ax.set_xlabel('population N')
ax.set_ylabel('total interaction')
ax.set_title('Interaction grows faster than the population')
ax.legend()
fig.tight_layout()
plt.show()
