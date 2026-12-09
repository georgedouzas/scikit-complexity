"""
# Delayed immune recruitment under chemotherapy

The delay with which resting immune cells become hunting cells makes the tumour rise and collapse in irregular bursts,
and a constant drug infusion ends the bursts by clearing the tumour in one of its troughs.
"""

# %%
# The example builds `DelayedRestingHuntingChemotherapySystem` with a constant infusion of 0.03, the top of the range of
# the book of Padmanabhan, Meskin, and Al Moustafa (2021), and the conversion delay of 45.6. The observer saves every
# frame with the default blueprint, whose primary view is the time series of the cells and the drug.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.oncology import DelayedRestingHuntingChemotherapySystem

SYSTEM = 'delayed_resting_hunting_chemotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    DelayedRestingHuntingChemotherapySystem(u=0.03).prepare().simulate(observers=[observer], horizon=np.arange(201) * 5)
)

# %%
# Oscillations and clearance
# --------------------------
# Untreated, the tumour and the hunting cells should keep oscillating out of phase, with the tumour repeatedly nearly
# cleared and regrowing. With the infusion, the drug should finish the tumour off in its first deep trough.

untreated = DelayedRestingHuntingChemotherapySystem().prepare().simulate(horizon=np.arange(201) * 5)
treated = trajectory
fig, (tumour, phase) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(untreated.times, untreated.get_values('patient.A'), label='untreated')
tumour.plot(treated.times, treated.get_values('patient.A'), label='infusion u = 0.03')
tumour.set_xlabel('time')
tumour.set_ylabel('tumour cells')
tumour.set_title('The infusion ends the bursts')
tumour.legend()
phase.plot(untreated.get_values('patient.A'), untreated.get_values('patient.E'))
phase.set_xlabel('tumour cells')
phase.set_ylabel('hunting cells')
phase.set_title('Untreated, the cells oscillate')
fig.tight_layout()
plt.show()
