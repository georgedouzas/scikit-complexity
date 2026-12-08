"""
# Schelling segregation

Schelling's system of residential segregation: residents of two kinds live on a grid, and a resident moves to a
random empty cell whenever fewer than a threshold share of its neighbours are of its own kind. Even residents who
are content to be in a minority sort themselves into large homogeneous neighbourhoods, a macro pattern far more
segregated than anyone's preference.
"""

# %%
# On a 50 by 50 grid, 80 percent of the cells hold residents, half of each kind, who want at least 40 percent of their
# neighbours to be like them. The relocation holds the kind of every resident, and the drawing colours the residents by
# it, so the blueprint shows the residents after 50 steps, sorted into large patches.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.analysis import neighbors
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.social.segregation import SchellingSystem

SYSTEM = 'schelling'
SIDE, STEPS = 50, 50
BLOCKS, CELLS, BLOCK_STEPS = 16, 25, 150

observer = RerunObserver(
    SYSTEM,
    save_path=f'{SYSTEM}.rrd',
    blueprint='default',
    interval=1,
    visuals={'residents': ('agents', {'color_by': 'relocation.kind', 'color_range': (0.0, 1.0)})},
)
system = SchellingSystem(shape=(SIDE, SIDE), minority=0.5, threshold=0.4, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Mild preferences, strong segregation
# ------------------------------------
# The like-neighbour share, the average share of a resident's neighbours that are of its kind, starts near one half
# for random placement. It should climb within a few dozen steps far above the threshold that residents ask for, and
# across thresholds the final share should exceed the threshold for every mild preference, Schelling's tipping. Very
# demanding residents never settle, and their segregation falls back as they keep moving.


def like_share(system, trajectory, frame):
    """Return the like-neighbour share of the residents at a frame, with the kinds the relocation holds."""
    residents = trajectory.get_agents('residents', frame)
    kinds = np.asarray(system.system_.get_params()['relocation__kind'])
    grid = np.full((SIDE, SIDE), -1.0)
    columns, rows = np.asarray(residents.locations, dtype=int).T
    grid[rows, columns] = kinds[residents.members]
    return neighbors(grid, kind='like-share', kind_params={'empty': -1.0}).share[0]


thresholds = np.linspace(0.1, 0.8, 8)
finals = []
for threshold in thresholds:
    system = SchellingSystem(shape=(SIDE, SIDE), minority=0.5, threshold=threshold, random_state=0).prepare()
    trajectory = system.simulate(horizon=STEPS)
    finals.append(like_share(system, trajectory, STEPS))
fig, (series, sweep) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, [like_share(system, trajectory, frame) for frame in range(STEPS + 1)])
series.axhline(0.4, color='grey', linestyle=':', label='threshold 0.4')
series.set_xlabel('step')
series.set_ylabel('like-neighbour share')
series.set_title('Segregation emerges')
series.legend()
sweep.plot(thresholds, finals, 'o-', label='after 50 steps')
sweep.plot([0.1, 0.8], [0.1, 0.8], 'k:', label='threshold')
sweep.set_xlabel('threshold of similar neighbours')
sweep.set_ylabel('like-neighbour share')
sweep.set_title('Segregation exceeds the preference')
sweep.legend()
fig.tight_layout()
plt.show()

# %%
# The Big Sort
# ------------
# Bishop's hypothesis, Downey's Exercise 9-1: residents move for any reason, a tenth of them every step, and choose
# among `k` random empty cells the one with the most neighbours of their own kind. With one choice the moves are
# random and the like-neighbour share should stay at its initial value, and it should grow with the number of choices.

choices = [1, 2, 4, 8, 16]
sorted_shares = []
for count in choices:
    system = SchellingSystem(
        shape=(SIDE, SIDE),
        minority=0.5,
        rule='big-sort',
        rule_params={'choices': count},
        random_state=0,
    ).prepare()
    trajectory = system.simulate(horizon=STEPS)
    sorted_shares.append(like_share(system, trajectory, STEPS))
fig, axis = plt.subplots(figsize=(5, 4))
axis.plot(choices, sorted_shares, 'o-')
axis.set_xscale('log', base=2)
axis.set_xlabel('empty cells compared, k')
axis.set_ylabel('like-neighbour share')
axis.set_title('The Big Sort')
fig.tight_layout()
plt.show()

# %%
# Moves between blocks
# --------------------
# Under the rule `'blocks'` of Grauwin, Bertin, Lemoy, and Jensen, agents move between the blocks of a city, and a move
# is accepted with a logit probability of the change of utility, which mixes the mover's own utility of the density of
# its block with the change of the collective utility. Two hundred agents live on a 20 by 20 grid of sixteen 5 by 5
# blocks, half of the cells occupied, with the decreasing utility `u(rho) = 1 - 4 rho / 3` and the altruism 0.5. The
# spread of the block densities measures segregation: random placement gives the binomial standard deviation
# `sqrt(rho (1 - rho) / 25) = 0.1`, and full and empty blocks give 0.5. The spread should stay near the random value for
# small `beta`, rise steeply around `beta = 2`, and saturate near 0.5, and the histogram of block densities should turn
# from one bump around 0.5 into two peaks at 0 and 1.


def densities(trajectory, frame):
    """Return the density of every block at a frame."""
    blocks = trajectory.get_agents('dwellers', frame).values['block'].astype(int)
    return np.bincount(blocks, minlength=BLOCKS) / CELLS


def final_densities(beta, seed):
    """Return the block densities after a run."""
    trajectory = (
        SchellingSystem(density=0.5, rule='blocks', rule_params={'beta': beta}, random_state=seed)
        .prepare()
        .simulate(horizon=BLOCK_STEPS)
    )
    return densities(trajectory, BLOCK_STEPS)


betas = np.linspace(0.5, 6.0, 12)
spreads = [np.mean([final_densities(beta, seed).std() for seed in range(2)]) for beta in betas]
fig, (sweep, histogram) = plt.subplots(1, 2, figsize=(10, 4))
sweep.plot(betas, spreads, 'o-')
sweep.axhline(0.1, color='grey', linestyle=':', label='random placement')
sweep.axhline(0.5, color='grey', linestyle='--', label='full and empty blocks')
sweep.axvline(2.0, color='C3', linestyle='--', label='beta = 2')
sweep.set_xlabel('inverse temperature beta')
sweep.set_ylabel('spread of block densities')
sweep.set_title('Segregation sets in above beta = 2')
sweep.legend()
bins = np.linspace(0, 1, 11)
for beta, color in ((1.0, 'C0'), (4.0, 'C1')):
    pooled = np.concatenate([final_densities(beta, seed) for seed in range(4)])
    histogram.hist(pooled, bins=bins, alpha=0.5, color=color, label=f'beta = {beta}')
histogram.set_xlabel('block density')
histogram.set_ylabel('blocks in four runs')
histogram.set_title('Even spread or full and empty blocks')
histogram.legend()
fig.tight_layout()
plt.show()
