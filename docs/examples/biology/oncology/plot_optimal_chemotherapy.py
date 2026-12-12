"""
# Optimal chemotherapy

An oncologist doses a drug that kills tumour, immune, and normal cells, to minimise the tumour burden plus the toxicity
of the drug. The optimal infusion starts at the largest dose, holds it while the tumour is large, and tapers off, and
the tumour shrinks to well below its untreated size.
"""

# %%
# The example builds `OptimalChemotherapySystem` with the de Pillis-Radunskaya cells of the book of Padmanabhan, Meskin,
# and Al Moustafa (2021) and the weight 0.1 of the squared infusion. Its tuned Pontryagin solver solves the problem over
# 30 days. The default blueprint shows the cells, the drug, and the infusion rate in one time series view.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System
from skcomplex.systems.biology.oncology import OptimalChemotherapySystem, TumourImmuneChemotherapyElement

SYSTEM = 'optimal_chemotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = OptimalChemotherapySystem().prepare().simulate(horizon=np.arange(121) * 0.25, observers=[observer])

# %%
# Treated against untreated
# -------------------------
# Without the drug the tumour keeps growing towards its capacity. With the optimal infusion, at its bound of 1 for the
# first days, the tumour should end at less than half its untreated size, while the normal cells recover once the
# infusion tapers off.

untreated = (
    System(elements=[TumourImmuneChemotherapyElement('patient')]).prepare().simulate(horizon=np.arange(121) * 0.25)
)
fig, (tumour, dose) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(untreated.times, untreated.get_values('patient.A'), label='untreated')
tumour.plot(trajectory.times, trajectory.get_values('patient.A'), label='optimal infusion')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour cells A')
tumour.set_title('The tumour shrinks under treatment')
tumour.legend()
dose.plot(trajectory.times, trajectory.get_values('patient.u'), label='infusion u')
dose.plot(trajectory.times, trajectory.get_values('patient.N'), label='normal cells N')
dose.set_xlabel('time (days)')
dose.set_title('Full dose first, then less')
dose.legend()
fig.tight_layout()
plt.show()
