"""
# Erdős-Rényi, Watts-Strogatz, and Newman-Watts graphs

An Erdős-Rényi graph is built one step of random edges at a time on 200 nodes. Isolated nodes and small trees merge
into one giant component, colored by degree, once the mean degree passes 1.
"""

# %%
# The graph starts empty and reaches mean degree 4 after 100 steps. The graph view places the nodes with its force
# layout and colors them by degree.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb
from scipy.stats import poisson

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.mathematics.networks import RandomGraphEnsemblesSystem

SYSTEM = 'random_graph_ensembles'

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
trajectory = RandomGraphEnsemblesSystem(random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# Giant component and small worlds
# --------------------------------
# The giant component of the Erdős-Rényi graph should follow `S = 1 - exp(-c S)` in the mean degree `c`, zero below 1.
# For the Watts-Strogatz construction, the mean path length should drop with the rewired share long before the
# clustering does, the small-world regime.

degrees, giants = [], []
for frame in range(len(trajectory.times)):
    graph = trajectory.get_network(frame).get_graph()
    degrees.append(2 * graph.number_of_edges() / 200)
    giants.append(max(len(component) for component in nx.connected_components(graph)) / 200)
mean = np.linspace(0.01, 4, 200)
theory = np.zeros_like(mean)
for _ in range(200):
    theory = 1 - np.exp(-mean * np.maximum(theory, 1e-3))
theory[mean < 1] = 0
shares = np.logspace(-3, 0, 8)
ring = nx.watts_strogatz_graph(300, 6, 0.0)
paths, clustering = [], []
for share in shares:
    system = RandomGraphEnsemblesSystem(n_nodes=300, ensemble='watts_strogatz', mean_degree=6, rewiring=share, steps=20)
    graph = system.prepare().simulate(horizon=20).get_network(-1).get_graph()
    graph = graph.subgraph(max(nx.connected_components(graph), key=len))
    paths.append(nx.average_shortest_path_length(graph) / nx.average_shortest_path_length(ring))
    clustering.append(nx.average_clustering(graph) / nx.average_clustering(ring))
fig, (giant, small) = plt.subplots(1, 2, figsize=(11, 4))
giant.plot(degrees, giants, 'o', markersize=3, label='construction')
giant.plot(mean, theory, 'k--', label=r'$S = 1 - e^{-cS}$')
giant.set_xlabel('mean degree c')
giant.set_ylabel('giant component share S')
giant.set_title('Erdős-Rényi giant component')
giant.legend()
small.semilogx(shares, paths, 'o-', label='L(p) / L(0)')
small.semilogx(shares, clustering, 's-', label='C(p) / C(0)')
small.set_xlabel('rewired share p')
small.set_title('Watts-Strogatz small world')
small.legend()
fig.tight_layout()
plt.show()

# %%
# Newman-Watts shortcuts
# ----------------------
# The Newman-Watts graph keeps the ring and lets every ring edge add at most one shortcut from its lattice end, with
# probability `rewiring` after `steps` steps. No edge is removed, so the graph stays connected, and the number of
# shortcuts should match `nx.newman_watts_strogatz_graph`, about `rewiring` times the number of ring edges.

probabilities = np.logspace(-2, 0, 6)
shortcuts, references = [], []
for probability in probabilities:
    system = RandomGraphEnsemblesSystem(
        n_nodes=300,
        ensemble='newman_watts',
        mean_degree=6,
        rewiring=probability,
        steps=20,
        random_state=0,
    )
    graph = system.prepare().simulate(horizon=20).get_network(-1).get_graph()
    shortcuts.append(graph.number_of_edges() - ring.number_of_edges())
    references.append(
        nx.newman_watts_strogatz_graph(300, 6, probability, seed=0).number_of_edges() - ring.number_of_edges(),
    )
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(probabilities, shortcuts, 'o', label='construction')
ax.loglog(probabilities, references, 's', label='NetworkX')
ax.loglog(probabilities, probabilities * ring.number_of_edges(), 'k--', label='p times ring edges')
ax.set_xlabel('shortcut probability p')
ax.set_ylabel('shortcuts')
ax.set_title('Newman-Watts shortcuts')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Directed graphs
# ---------------
# With `directed=True` every node adds out-edges to random nodes, so the mean out-degree and the mean in-degree both
# reach `mean_degree`. Both degrees of a node should follow the Poisson law of mean 4 in a large sparse graph.

directed = RandomGraphEnsemblesSystem(n_nodes=1000, directed=True, mean_degree=4.0, steps=20, random_state=0).prepare()
network = directed.simulate(horizon=20).get_network(-1)
out_degrees = np.bincount(network.sources, minlength=1000)
in_degrees = np.bincount(network.targets, minlength=1000)
k = np.arange(13)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(k, np.bincount(out_degrees, minlength=13)[:13] / 1000, 'o', label='out-degree')
ax.plot(k, np.bincount(in_degrees, minlength=13)[:13] / 1000, 's', label='in-degree')
ax.plot(k, poisson.pmf(k, 4.0), 'k--', label='Poisson, mean 4')
ax.set_xlabel('degree k')
ax.set_ylabel('share of nodes')
ax.set_title('Directed Erdős-Rényi degrees')
ax.legend()
fig.tight_layout()
plt.show()
