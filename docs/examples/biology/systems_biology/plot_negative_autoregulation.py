"""
# Negative autoregulation

A gene whose mRNA lives briefly makes its protein in bursts of about ten molecules, so the protein count jumps up
and decays in a jagged sawtooth. When the protein also represses its own gene, the count stays lower and fluctuates
less.
"""

# %%
# The system runs as a jump process of single transcriptions, translations, and decays. The observer saves every frame
# with the default blueprint, whose primary view is the time series of the mRNA and protein counts.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.analysis import distribution
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.systems_biology import NegativeAutoregulationSystem

SYSTEM = 'negative_autoregulation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NegativeAutoregulationSystem()
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Feedback reduces the noise
# --------------------------
# Bursty expression makes the Fano factor, the variance over the mean, about `1 + b / delta = 11` without feedback,
# far above the 1 of a Poisson count. With feedback both the mean and the Fano factor of the protein should drop.

fig, ax = plt.subplots(figsize=(8, 4))
for label, K in [('with feedback', 50.0), ('without feedback', 1e9)]:
    trajectory = NegativeAutoregulationSystem(K=K).set_params(random_state=1).prepare().simulate(horizon=1000)
    protein = trajectory.get_values('gene.p')[trajectory.times > 100]
    fano = distribution(protein, kind='dispersion-index').index[0]
    ax.plot(
        trajectory.times,
        trajectory.get_values('gene.p'),
        label=f'{label}: mean {protein.mean():.0f}, Fano {fano:.1f}',
    )
ax.set_xlabel('time')
ax.set_ylabel('protein count')
ax.set_title('Negative autoregulation lowers the mean and the noise')
ax.legend()
plt.show()
