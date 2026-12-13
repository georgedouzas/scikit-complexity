"""
# Voter

Starting from random opinions on a square lattice, each voter copies the opinion of a random neighbour. Agreement
spreads locally, so the opinions coarsen into growing domains of purple and yellow voters. Contrarians keep the vote
contested, and a network whose disagreeing edges rewire splits into groups of one opinion.
"""

# %%
# The voters sit on the nodes of a 20 by 20 lattice. The nodes keep their lattice coordinates as their `pos`
# attribute, so the graph view draws them on the lattice. The blueprint gives the graph view a grey background, on
# which both opinions show.

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.social.opinion_dynamics import VoterSystem

SYSTEM = 'voter'
STEPS = 100

lattice = nx.convert_node_labels_to_integers(nx.grid_2d_graph(20, 20), label_attribute='pos')
system = VoterSystem(graph=lattice, random_state=0)
blueprint = rrb.Blueprint(
    rrb.GraphView(origin='/voters', name='voters', background=rrb.archetypes.GraphBackground(color=[110, 110, 110])),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(observers=[observer], horizon=60)

# %%
# Magnetization and interface density
# -----------------------------------
# The voter system conserves the mean opinion on average, so the fraction of voters with opinion 1 should wander
# around its initial value. On a square lattice the share of edges joining voters who disagree, the interface
# density, should decay slowly as the domains coarsen.

edges = np.array(lattice.edges)
fractions, interfaces = [], []
for frame in range(len(trajectory.times)):
    voters = trajectory.get_agents('voters', frame)
    opinion = np.empty(len(voters.ids))
    opinion[np.ravel(voters.locations).astype(int)] = voters.values['opinion']
    fractions.append(opinion.mean())
    interfaces.append(np.mean(opinion[edges[:, 0]] != opinion[edges[:, 1]]))
fig, (share, interface) = plt.subplots(1, 2, figsize=(10, 4))
share.plot(trajectory.times, fractions)
share.set_ylim(0, 1)
share.set_xlabel('step')
share.set_ylabel('fraction with opinion 1')
share.set_title('The mean opinion is conserved on average')
interface.loglog(trajectory.times[1:], interfaces[1:])
interface.set_xlabel('step')
interface.set_ylabel('interface density')
interface.set_title('Domains coarsen')
fig.tight_layout()
plt.show()

# %%
# Threshold voters and contrarians
# --------------------------------
# Threshold voters follow a large enough opposing share of their neighbours, and contrarians do the opposite of what
# the others would do. Two hundred voters sit on a random network with eight neighbours on average, 60 percent of
# them start with opinion 1, and they follow the majority rule, `threshold = 0.5`. The magnetization `m = 2 x - 1`,
# with `x` the share of opinion 1, measures the majority. Without contrarians the majority rule should drive `|m|` to 1
# within a few steps. Contrarians should keep it below 1, and as their share grows the stationary `|m|` should fall
# towards the small value of a disordered vote, so that the vote ends contested whatever the initial majority.

graph = nx.gnp_random_graph(200, 8 / 199, seed=0)


def magnetization(contrarians, seed, steps=STEPS):
    """Return the magnetization after every step of a run."""
    system = VoterSystem(graph=graph, threshold=0.5, contrarians=contrarians, share=0.6, random_state=seed)
    trajectory = system.prepare().simulate(horizon=steps)
    return np.array(
        [2 * trajectory.get_agents('voters', frame).values['opinion'].mean() - 1 for frame in range(steps + 1)],
    )


shares = np.linspace(0.0, 0.5, 11)
fig, (series, sweep) = plt.subplots(1, 2, figsize=(10, 4))
for index, contrarians in enumerate((0.0, 0.1, 0.3)):
    series.plot(magnetization(contrarians, 0), color=f'C{index}', label=f'{contrarians:.0%} contrarians')
series.set_xlabel('step')
series.set_ylabel('magnetization m')
series.set_title('Consensus or a contested vote')
series.legend()
stationary = [np.mean([np.abs(magnetization(share, seed)[50:]).mean() for seed in range(3)]) for share in shares]
sweep.plot(shares, stationary, 'o-')
sweep.axhline(1 / np.sqrt(200), color='grey', linestyle=':', label='random opinions')
sweep.set_xlabel('share of contrarians')
sweep.set_ylabel('stationary |m|')
sweep.set_title('Contrarians destroy the majority')
sweep.legend()
fig.tight_layout()
plt.show()

# %%
# Coevolving networks
# -------------------
# On a coevolving network a voter either copies a disagreeing neighbour or moves the edge to a voter who agrees. The
# voters start on an Erdős-Rényi graph of mean degree 4. Below a rewiring probability near 0.38 the density of
# disagreeing edges should stay on a plateau for a long time before a finite network reaches consensus, and above it
# the density should fall to zero within a few steps, as the network splits into groups of one opinion.


def discordant(trajectory, frame):
    """Return the share of the edges of a frame whose ends disagree."""
    snapshot = trajectory.get_network(frame)
    opinions = trajectory.get_values('voters.opinion')[frame]
    return float(np.mean(opinions[snapshot.sources] != opinions[snapshot.targets]))


fig, axis = plt.subplots(figsize=(6, 4))
for rewiring in (0.1, 0.3, 0.6, 0.9):
    system = VoterSystem(n_voters=400, network='coevolving', rewiring=rewiring, random_state=1)
    trajectory = system.prepare().simulate(horizon=np.arange(61) * 5.0)
    axis.plot(
        trajectory.times,
        [discordant(trajectory, frame) for frame in range(len(trajectory.times))],
        label=f'{rewiring}',
    )
axis.set_xlabel('step')
axis.set_ylabel('share of disagreeing edges')
axis.set_title('Fast rewiring fragments the network')
axis.legend(title='rewiring')
fig.tight_layout()
plt.show()
