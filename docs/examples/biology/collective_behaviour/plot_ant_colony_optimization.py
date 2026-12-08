"""
# Ant colony optimization

Ants walk a road network between their nest and a food source, choosing roads by their pheromone and length, and mark
the paths they find. Pheromone gathers fastest on short paths and fades elsewhere, so the colony settles on a short
route, and after two roads of it are cut, explores again and finds a new one.
"""

# %%
# The example builds `AntColonyOptimizationSystem` on a Delaunay network of 40 points, with the best path cut at round
# 50. The observer saves every round with the default blueprint, whose primary view is the time series of the shortest
# path of every round.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.collective_behaviour import AntColonyOptimizationSystem

SYSTEM = 'ant_colony_optimization'

system = AntColonyOptimizationSystem(cut=50, random_state=0).prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer], until=100)

# %%
# Convergence and healing
# -----------------------
# The shortest path of a round should fall close to the shortest path of the network, computed by Dijkstra's algorithm,
# jump up when the best route is cut, and settle again near the new shortest path.

search = system.interactions[0]
is_open = trajectory.get_agents('roads', 100).values['passable']
tau = trajectory.get_agents('roads', 100).values['tau']
graph = nx.Graph()
for (first, second), length, kept in zip(search.edges, search.lengths, is_open, strict=True):
    graph.add_edge(first, second, weight=length if kept else np.inf)
before = nx.Graph([(a, b, {'weight': length}) for (a, b), length in zip(search.edges, search.lengths, strict=True)])
fig, (series, roads) = plt.subplots(1, 2, figsize=(11, 4.5))
series.plot(trajectory.times, trajectory.get_values('search.shortest'), label='shortest path of a round')
series.axhline(nx.shortest_path_length(before, search.start, search.target, weight='weight'), color='black', ls='--')
series.axhline(nx.shortest_path_length(graph, search.start, search.target, weight='weight'), color='gray', ls=':')
series.axvline(50, color='tab:red', alpha=0.5, label='cut')
series.set_xlabel('round')
series.set_ylabel('path length')
series.set_title('Colony converges, then heals the cut')
series.legend()
points = np.random.default_rng(0).random((40, 2))
for (first, second), level, kept in zip(search.edges, tau, is_open, strict=True):
    style = '-' if kept else ':'
    roads.plot(*points[[first, second]].T, style, color='tab:orange', lw=0.5 + 4 * level / max(tau.max(), 1e-9))
roads.plot(*points[search.start], 's', color='black')
roads.plot(*points[search.target], 'o', color='black')
roads.set_title('Pheromone at the end, cut roads dotted')
roads.set_aspect('equal')
fig.tight_layout()
plt.show()

# %%
# The two-bridge experiment
# -------------------------
# A given graph replaces the Delaunay network. Two bridges of lengths 13.09 and 10.91 join the nest `'A'` and the food
# `'B'`, as parallel edges of a multigraph, the experiment of Goss et al. (1989) and Deneubourg et al. (1990). Member
# `e` of `roads` is edge `e` of the multigraph, so `roads.tau` holds the pheromone of each bridge. A large colony should
# move its pheromone to the short bridge within a few rounds. A small colony follows the first chance trails, so it can
# lock in on the long bridge, and the share of seeds that end there should fall as the colony grows.

bridges = nx.MultiGraph([('A', 'B', {'weight': 13.09}), ('A', 'B', {'weight': 10.91})])


def run_bridges(ants: int, seed: int, until: int = 30):
    """Return the trajectory of the two-bridge experiment for a colony and a seed."""
    system = AntColonyOptimizationSystem(
        graph=bridges,
        source='A',
        target='B',
        ants=ants,
        rho=0.1,
        random_state=seed,
        until=until,
    )
    return system.prepare().simulate()


fig, (shares, locked) = plt.subplots(1, 2, figsize=(11, 4.5))
for ants in (2, 20, 200):
    tau = run_bridges(ants, 0).get_values('roads.tau')
    shares.plot(tau[:, 1] / tau.sum(axis=1), label=f'{ants} ants')
shares.set_xlabel('round')
shares.set_ylabel('share of pheromone on the short bridge')
shares.set_title('Large colonies choose the short bridge')
shares.legend()
colonies = [1, 2, 5, 20, 200]
lock_in = []
for ants in colonies:
    finals = [run_bridges(ants, seed).get_values('roads.tau')[-1] for seed in range(20)]
    lock_in.append(np.mean([tau[0] > tau[1] for tau in finals]))
locked.semilogx(colonies, lock_in, 'o-')
locked.set_xlabel('ants')
locked.set_ylabel('share of 20 seeds locked on the long bridge')
locked.set_title('Small colonies lock in')
fig.tight_layout()
plt.show()
