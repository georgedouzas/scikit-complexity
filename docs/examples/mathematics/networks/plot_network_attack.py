"""
# Random failures and targeted attacks

A scale-free network loses its nodes of the largest degree, one degree class per step. The hubs hold the network
together, so once a sixth of the nodes are gone it falls apart into small pieces, while random failures of as
many nodes leave its giant component almost whole. Removed once, at random, the nodes of any network are a site
percolation, whose giant component vanishes below a threshold of the share of the nodes kept.
"""

# %%
# The targeted attack runs on a Barabási-Albert graph of 300 nodes with two edges per node. The graph view places the
# nodes present with its force layout and colors them by degree.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.networks import NetworkAttackSystem

SYSTEM = 'network_attack'

# The graph view lays out the nodes of a changing network by forces, which these settings keep compact and centred.
blueprint = rrb.Blueprint(
    rrb.GraphView(
        origin='/nodes/degree',
        name='degree',
        background=rrb.archetypes.GraphBackground(color=[40, 40, 40]),
        visual_bounds=rrb.VisualBounds2D(x_range=(-330, 330), y_range=(-330, 330)),
        force_link=rrb.archetypes.ForceLink(distance=40.0),
        force_many_body=rrb.archetypes.ForceManyBody(strength=-60.0),
        force_position=rrb.archetypes.ForcePosition(strength=0.05),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = NetworkAttackSystem(random_state=0).prepare().simulate(observers=[observer], horizon=17)


def giant_share(trajectory, frame, size):
    """Return the share of the original nodes in the largest component at a frame."""
    graph = trajectory.get_network(frame).get_graph()
    return max((len(component) for component in nx.connected_components(graph)), default=0) / size


# %%
# Giant component against removed nodes
# -------------------------------------
# Under a targeted attack the giant component should collapse once the hubs are gone, near a removed share of 0.1,
# while random failures should shrink it only by the nodes they remove, as for a network with no percolation threshold.

size = 1000
fig, axis = plt.subplots(figsize=(6, 4))
for strategy, params in (('targeted', None), ('random', {'rate': 0.01})):
    system = NetworkAttackSystem(n_nodes=size, strategy=strategy, removal_params=params, random_state=0)
    run = system.prepare().simulate(horizon=60)
    removed = [1 - len(run.get_network(frame).nodes) / size for frame in range(len(run.times))]
    giants = [giant_share(run, frame, size) for frame in range(len(run.times))]
    axis.plot(removed, giants, 'o-', markersize=3, label=strategy)
axis.plot([0, 1], [1, 0], 'k:', label='removed nodes only')
axis.set_xlim(0, 0.5)
axis.set_xlabel('share of nodes removed')
axis.set_ylabel('share of nodes in the giant component')
axis.set_title('Scale-free networks are robust to failures and fragile to attacks')
axis.legend()
fig.tight_layout()
plt.show()

# %%
# Site percolation on a given graph
# ---------------------------------
# The removal once keeps every node of an Erdős-Rényi graph of 2000 nodes and mean degree 4 with the probability `b`
# and removes the others in the first step. The giant component of the kept graph should vanish below the threshold
# `b_c = <k> / <k(k - 1)>` of the degrees `k` of the graph, near 0.25, and grow past it.

graph = nx.gnp_random_graph(2000, 0.002, seed=1)
degrees = np.array([degree for _, degree in graph.degree()], dtype=float)
threshold = degrees.mean() / (degrees * (degrees - 1)).mean()
kept = np.linspace(0.05, 1.0, 12)
shares = []
for share in kept:
    params = {'keep': share}
    system = NetworkAttackSystem(graph=graph, strategy='random', removal='once', removal_params=params, random_state=0)
    shares.append(giant_share(system.prepare().simulate(horizon=1), 1, graph.number_of_nodes()))
fig, axis = plt.subplots(figsize=(6, 4))
axis.plot(kept, shares, 'o-', markersize=3, label='largest component')
axis.axvline(threshold, color='k', linestyle=':', label='threshold <k>/<k(k-1)>')
axis.set_xlabel('probability b that a node is kept')
axis.set_ylabel('share of all nodes in the largest component')
axis.set_title('A giant component appears past the site percolation threshold')
axis.legend()
fig.tight_layout()
plt.show()
