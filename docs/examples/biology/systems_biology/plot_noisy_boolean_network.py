"""
# Noisy Boolean network

Every node of a random network follows the majority of its three inputs, but disobeys with a probability. Below a
critical noise the network orders, most nodes sharing one state, and above it the order melts into fluctuations, a
continuous phase transition that mean-field theory places at 1/6.
"""

# %%
# The example builds `NoisyBooleanNetworkSystem` with two hundred nodes at the noise 0.1, and the observer saves every
# step with the default blueprint, whose primary view is the time series of the states.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.systems_biology import NoisyBooleanNetworkSystem

SYSTEM = 'noisy_boolean_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NoisyBooleanNetworkSystem(n_nodes=200, random_state=0)
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer])
)

# %%
# The phase transition
# --------------------
# The order parameter `Psi`, the time average of `|mean sigma|`, should fall to zero near the mean-field critical
# noise `eta_c = 1/6`.

noises = np.linspace(0.0, 0.3, 13)
order = []
for eta in noises:
    run = NoisyBooleanNetworkSystem(eta=eta, random_state=0).set_params(random_state=0).prepare().simulate(until=150)
    order.append(np.abs(run.get_values('nodes.sigma').mean(axis=1)[50:]).mean())
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(noises, order, 'o-')
ax.axvline(1 / 6, color='black', linestyle='--', label='eta_c = 1/6')
ax.set_xlabel('noise eta')
ax.set_ylabel('order parameter Psi')
ax.set_title('Order melts at the critical noise')
ax.legend()
plt.show()
