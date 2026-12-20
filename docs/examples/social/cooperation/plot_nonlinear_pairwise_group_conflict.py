"""
# Pairwise group conflict

Groups of defectors and altruistic punishers compete at two levels. Within a group, defectors earn more and spread,
while between groups, a group with more punishers earns more and tends to win pairwise conflicts, copying itself over
the loser. The density of groups over their fraction of punishers is advected by the first process and reshaped by the
second, an integral against the probability that one group defeats another, which is no function of the difference of
their compositions. The image shows the density as one row of cells, from groups of defectors on the left to groups
of punishers on the right.
"""

# %%
# The example builds `NonlinearPairwiseGroupConflictSystem` with the group Fermi rule of sensitivity 2, a punishment of
# 0.5, and a per-interaction cost of 0.1, on 100 cells of the fraction of punishers. Between-group conflict is strong,
# with `lambda = 2`. The observer saves every frame of 0.5 up to `t = 15`.

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system, expect_error
from shared.social.cooperation import NonlinearPairwiseGroupConflictSystem
from skcomplex.core.engine.solvers import RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError

SYSTEM = 'nonlinear_pairwise_group_conflict'
CELLS = 100

system = NonlinearPairwiseGroupConflictSystem(n_cells=CELLS, group_strength=2.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='groups/x', interval=1)
trajectory = (
    system.set_params(solver=RungeKuttaSolver(dt=0.01))
    .prepare()
    .simulate(horizon=np.arange(31) * 0.5, observers=[observer])
)

# %%
# Strength of between-group conflict
# ----------------------------------
# Weak conflict, `lambda = 0.1`, cannot hold the advantage of defectors within groups, and the density collapses onto
# the groups of defectors. Strong conflict, `lambda = 2`, settles on a density that holds many groups of mostly
# punishers. The three victory rules differ in how a payoff difference becomes a chance to win, and the mean fraction
# of punishers they reach rises with the strength of conflict.

centres = (np.arange(CELLS) + 0.5) / CELLS
density = trajectory.get_values('groups.x').reshape(-1, CELLS)
times = trajectory.times
strengths = np.linspace(0.1, 3.0, 8)
fig, (profiles, means) = plt.subplots(1, 2, figsize=(11, 4))
for frame in range(0, len(times), 3):
    profiles.plot(centres, density[frame], color=plt.cm.viridis(frame / len(times)))
profiles.set_xlabel('fraction of punishers z')
profiles.set_ylabel('density of groups f(z)')
profiles.set_title('Strong conflict sustains punishers')
for victory in ('fermi', 'local', 'tullock'):
    finals = []
    for strength in strengths:
        model = NonlinearPairwiseGroupConflictSystem(n_cells=50, victory=victory, group_strength=strength, exponent=2.0)
        run = model.set_params(solver=RungeKuttaSolver(dt=0.02)).prepare().simulate(horizon=np.arange(2) * 15.0)
        finals.append(run.get_values('groups.x')[-1].reshape(50) @ ((np.arange(50) + 0.5) / 50) / 50)
    means.plot(strengths, finals, 'o-', label=victory)
means.set_xlabel('strength of between-group conflict lambda')
means.set_ylabel('mean fraction of punishers at t = 15')
means.set_title('Victory rules')
means.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, every victory probability keeps the integral of the density
# at one, strong conflict sustains the punishers while weak conflict loses them, and an unknown victory probability is
# rejected.


def _final_density(system, until, dt=0.02):
    """Return the initial and final density of a system of group compositions."""
    trajectory = (
        system.set_params(solver=RungeKuttaSolver(dt=dt))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + until / 2, until))
    )
    values = trajectory.get_values('groups.x')
    return values[0], values[-1]


check_system(NonlinearPairwiseGroupConflictSystem(n_cells=CELLS, group_strength=2.0))
for victory in ('fermi', 'local', 'tullock'):
    start, final = _final_density(
        NonlinearPairwiseGroupConflictSystem(n_cells=40, victory=victory, exponent=2.0).prepare().system_,
        3.0,
    )
    assert abs(final.sum() / 40 - 1.0) < 1e-10
    assert not np.allclose(final, start)
cell_centres = (np.arange(50) + 0.5) / 50
means = {}
for strength in (0.1, 2.0):
    _, final = _final_density(
        NonlinearPairwiseGroupConflictSystem(n_cells=50, group_strength=strength).prepare().system_,
        10.0,
    )
    means[strength] = float((final * cell_centres).sum() / 50)
assert means[2.0] > 0.8
assert means[0.1] < 0.1
with expect_error(ValidationError, 'fermi'):
    NonlinearPairwiseGroupConflictSystem(victory='majority').prepare()
