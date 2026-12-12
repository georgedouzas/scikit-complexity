"""
# SIR and SIS on a contact network

One host sits on every node of a given network. A susceptible host is infected at the rate `beta` per infected
neighbour and an infected host recovers at the rate `gamma`, removed for good under SIR and susceptible again under SIS.
"""

# %%
# The example runs `ContactNetworkEpidemicSystem` on Zachary's karate club, started from one infected member chosen
# through `initial_state`. The observer saves every frame with the default blueprint, whose primary view is the network
# drawn by its force layout and colored by the compartment of every host.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import brentq

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.epidemiology import ContactNetworkEpidemicSystem

SYSTEM = 'contact_network_epidemic'

club = nx.karate_club_graph()
start = np.zeros(club.number_of_nodes())
start[0] = 1.0
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = ContactNetworkEpidemicSystem(graph=club, beta=0.5, gamma=0.5, random_state=0).prepare()
trajectory = system.prepare({'hosts.state': start}).simulate(horizon=np.arange(121) * 0.25, observers=[observer])

# %%
# Final size of SIR outbreaks
# ---------------------------
# On a large Erdős-Rényi graph of mean degree 5, an outbreak that grows past its first hosts should remove the share
# `S` that solves `S = 1 - exp(-5 T S)`, with the transmissibility `T = beta / (beta + gamma)` of bond percolation. The
# small outbreaks die out near the first host.

graph = nx.gnp_random_graph(1000, 5 / 999, seed=0)
outbreaks = ContactNetworkEpidemicSystem(graph=graph, beta=0.5, gamma=1.0, random_state=0).prepare()
seed = np.zeros(1000)
seed[0] = 1.0
shares = []
for run in range(60):
    outbreak = (
        outbreaks.set_params(random_state=run).prepare({'hosts.state': seed}).simulate(horizon=np.arange(241) * 0.25)
    )
    shares.append(float((outbreak.get_values('hosts.state')[-1] == 2).mean()))
transmissibility = 0.5 / 1.5
expected = brentq(lambda share: share - 1 + np.exp(-5 * transmissibility * share), 1e-6, 1.0)

# %%
# Endemic SIS
# -----------
# Under SIS on a random regular graph of degree 6, the share of infected hosts should settle above zero when the
# infection outpaces the recovery, and the epidemic should die out below the threshold.

regular = nx.random_regular_graph(6, 500, seed=0)
fig, (sizes, prevalence) = plt.subplots(1, 2, figsize=(11, 4))
sizes.hist(shares, bins=30, color='tab:blue')
sizes.axvline(expected, color='k', linestyle='--', label=f'S = {expected:.2f}')
sizes.set_xlabel('final share of removed hosts')
sizes.set_ylabel('runs')
sizes.set_title('SIR outbreaks on an Erdős-Rényi graph')
sizes.legend()
for beta in (0.1, 0.5):
    endemic = ContactNetworkEpidemicSystem(
        graph=regular,
        compartments='sis',
        beta=beta,
        infected=0.1,
        random_state=0,
    ).prepare()
    run = endemic.simulate(horizon=np.arange(121) * 0.25)
    prevalence.plot(run.times, (run.get_values('hosts.state') == 1).mean(axis=1), label=f'beta = {beta}')
prevalence.set_xlabel('time')
prevalence.set_ylabel('share of infected hosts')
prevalence.set_title('SIS on a random regular graph')
prevalence.legend()
fig.tight_layout()
plt.show()
