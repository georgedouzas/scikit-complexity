"""
# Cascades in interdependent networks

Two networks share their nodes, each node of one depending on its partner in the other. A node cut off from the giant
component of one network fails, and takes its partner down with it, which cuts off more nodes of the other network.
The cascade either stops at a large mutual giant component or wipes both networks out, an abrupt collapse.
"""

# %%
# Two Erdős-Rényi networks of 2000 nodes and mean degree 4 lose a random fifth of their nodes, and the observable
# `functional` logs the share of functional nodes as the cascade alternates between the networks. The view shows it.

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable
from skcomplex.systems.mathematics.networks import InterdependentNetworkCascadeSystem

SYSTEM = 'interdependent_network_cascade'

blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/functional', name='functional nodes'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
functional = Observable('functional', group='nodes', variable='active')
system = InterdependentNetworkCascadeSystem(random_state=0, observables=[functional])
trajectory = system.prepare().simulate(horizon=40, observers=[observer])

# %%
# A discontinuous transition
# --------------------------
# The share of nodes left in the mutual giant component should follow `S = p (1 - exp(-k S))²` while it has a nonzero
# solution, and drop to 0 at once below `p_c = 2.4554 / k`, unlike the continuous percolation of a single network.
# Networks of 1000 nodes cascade for 30 steps at every share.

shares = np.linspace(0.45, 0.95, 11)
survivors = [
    InterdependentNetworkCascadeSystem(n_nodes=1000, p=p, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(2) * 30.0)
    .get_values('nodes.active')[-1]
    .mean()
    for p in shares
]
fine = np.linspace(0.4, 1.0, 400)
theory = []
for p in fine:
    share = p
    for _ in range(2000):
        share = p * (1 - np.exp(-4 * share)) ** 2
    theory.append(share)
fig, (cascade, transition) = plt.subplots(1, 2, figsize=(10, 4))
cascade.plot(trajectory.times, trajectory.get_values('nodes.active').mean(axis=1), 'o-')
cascade.set_xlabel('step')
cascade.set_ylabel('share of functional nodes')
cascade.set_title('Failures alternate between the networks, p = 0.8')
transition.plot(shares, survivors, 'o', label='simulation')
transition.plot(fine, theory, color='black', label='S = p (1 - exp(-k S))²')
transition.axvline(2.4554 / 4, color='C3', linestyle=':', label='p_c')
transition.set_xlabel('share p left by the attack')
transition.set_ylabel('mutual giant component')
transition.legend()
fig.tight_layout()
plt.show()
