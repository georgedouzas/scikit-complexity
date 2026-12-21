"""
# Barabási-Albert growth

Every step a node joins with two edges to nodes drawn with probability proportional to their degree. The rich get
richer: early nodes grow into hubs, colored bright by their degree, while most nodes keep two or three edges, so the
degrees follow the power law `P(k) ~ k^-3`.
"""

# %%
# The network starts complete on three nodes and grows to 303 nodes, logged every second step. The graph view places
# the nodes with its force layout, and the colors run from the lowest degree (dark) to the highest (yellow).

import math

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from shared.mathematics.growth import BarabasiAlbertSystem
from skcomplex.core.analysis import distribution, fit_law
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError

SYSTEM = 'barabasi_albert'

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
trajectory = BarabasiAlbertSystem(random_state=0).prepare().simulate(horizon=np.arange(151) * 2.0, observers=[observer])

# %%
# Degree distribution
# -------------------
# The complementary cumulative distribution of the degrees should fall as `k^-2`, the integral of `P(k) ~ k^-3`, in a
# larger network grown with the same law, with the mean-field prediction `P(K >= k) = m^2 / k^2` for `m = 2` edges.

grown = BarabasiAlbertSystem(random_state=0).prepare().simulate(horizon=np.arange(6) * 1000.0)
snapshot = grown.get_network(-1)
degrees = np.bincount(np.concatenate([snapshot.sources, snapshot.targets]))
ccdf = distribution(degrees, kind='ccdf')
values, shares = ccdf.support, ccdf.survival
fig, axis = plt.subplots(figsize=(6, 4))
axis.loglog(values, shares, 'o', markersize=3, label='grown network')
axis.loglog(values, np.minimum(1.0, 4.0 / values**2), 'k--', label=r'$m^2 / k^2$')
axis.set_xlabel('degree k')
axis.set_ylabel('P(K >= k)')
axis.set_title(f'Degrees of {snapshot.nodes.size} nodes follow a power law')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and preferential attachment grows a scale-free network whose
# tail follows the attachment rule, with or without fitness and offset.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


def _final_graph(system, until, seed=0):
    """Return the graph of the last frame of a run of a network whose topology changes."""
    trajectory = _run(system, until, dt=max(1, until // 10), random_state=seed)
    return trajectory.get_network(-1).get_graph(), trajectory


check_system(BarabasiAlbertSystem(random_state=0))

# Check that Barabási-Albert growth adds one node with two edges per step and a degree tail exponent near 3.
graph, trajectory = _final_graph(BarabasiAlbertSystem(random_state=0), 3000)
assert graph.number_of_nodes() == 3003
assert graph.number_of_edges() == 3 + 2 * 3000
degrees = np.array([degree for _, degree in graph.degree])
fit = fit_law(degrees, kind_params={'minimum': 8, 'discrete': True, 'n_resamples': 0})
assert abs(fit.exponent - 3) < 0.4
np.testing.assert_allclose(np.nanmax(trajectory.get_values('nodes.degree')[-1]), degrees.max(), rtol=0.0, atol=2)

# Check that the growth system starts with its seed network.
system = BarabasiAlbertSystem().prepare().system_
assert system.elements[0].space is system.space
assert system.elements[1].on == 'edges'

# Check that with fitness the degree of the older nodes rises with their fitness, and every step adds two edges.
graph, trajectory = _final_graph(BarabasiAlbertSystem(fitness=True, random_state=0), 1000)
assert graph.number_of_edges() == 3 + 2 * 1000
fitness, age, degree = (trajectory.get_values(f'nodes.{state}')[-1] for state in ('fitness', 'age', 'degree'))
old = age > 500
assert np.corrcoef(np.argsort(np.argsort(fitness[old])), np.argsort(np.argsort(degree[old])))[0, 1] > 0.4
assert np.nanmin(fitness) >= 0
assert np.nanmax(fitness) <= 1

# Check that attachment by `k + C` gives the exponent `3 + C / m = 4` of the law of `k + C` within 0.3. The network
# grows 6000 nodes rather than the 20000 of the former test, which took minutes, and the tail still holds 125 nodes.
graph, _ = _final_graph(BarabasiAlbertSystem(edges=2, offset=2.0, random_state=0), 6000)
shifted = np.array([degree for _, degree in graph.degree], dtype=float) + 2.0
tail = shifted[shifted >= 17]
exponent = 1 + tail.size / np.log(tail / 16.5).sum()
assert graph.number_of_edges() == 3 + 2 * 6000
np.testing.assert_allclose(exponent, 4, rtol=0.0, atol=0.3)

# Check that an offset with fitness keeps the growth of one node with two edges per step.
graph, _ = _final_graph(BarabasiAlbertSystem(fitness=True, offset=1.0, random_state=0), 200)
assert graph.number_of_edges() == 3 + 2 * 200

# Check that an offset that leaves `k + C` not positive for the smallest degree names the offset and the degree.
with expect_error(ValidationError, r'offset -2\.0.*smallest degree 2'):
    BarabasiAlbertSystem(edges=2, offset=-2.0, random_state=0).prepare()

# Check that uniform attachment gives the geometric law `(m / (m + 1))^(k - m) / (m + 1)` of Model A, on 5000 nodes
# rather than the 10000 of the former test.
graph, _ = _final_graph(BarabasiAlbertSystem(edges=2, attachment='uniform', random_state=0), 5000)
degrees = np.array([degree for _, degree in graph.degree])
k = np.arange(3, 11)
shares = np.bincount(degrees, minlength=11)[3:11] / degrees.size
assert degrees.max() < 40
np.testing.assert_allclose(shares, (2 / 3) ** (k - 2) / 3, rtol=0.2)

# Check that an unknown attachment raises an error that lists the attachments.
with expect_error(ValidationError, 'preferential, uniform'):
    BarabasiAlbertSystem(attachment='random', random_state=0).prepare()
