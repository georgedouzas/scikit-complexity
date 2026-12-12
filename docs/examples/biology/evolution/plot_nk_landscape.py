"""
# NK landscape

Fifty climbers start from random genomes on Kauffman's NK landscape and accept every single mutation that raises their
fitness. They climb quickly and stop on local peaks. The more the genes interact, the more rugged the landscape, and
the more different peaks trap the climbers.
"""

# %%
# Fifty climbers have genomes of ten genes, each interacting with two others. The default blueprint shows their
# mean fitness rising quickly and levelling off as they stop on local peaks.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.evolution import NKLandscapeSystem

SYSTEM = 'nk_landscape'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NKLandscapeSystem(climbers=50, n_bits=10, k=2, landscape_seed=0, random_state=0)
    .prepare()
    .simulate(horizon=50, observers=[observer])
)

# %%
# Ruggedness
# ----------
# With `k = 0` the landscape has a single peak and every climber should reach it, while with larger `k` the climbers
# should end on ever more distinct peaks, nearly one per climber on the random landscape `k = n - 1`.


def final_climbers(k):
    """Return the final genomes and fitnesses of a run with `k` interactions."""
    trajectory = (
        NKLandscapeSystem(climbers=50, n_bits=10, k=k, landscape_seed=0, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(151.0))
    )
    climbers = trajectory.get_agents('climbers', len(trajectory.times) - 1)
    return climbers.values['genome'], climbers.values['fitness']


ks = [0, 2, 4, 6, 9]
peaks = [len({str(genome) for genome in final_climbers(k)[0]}) for k in ks]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, peaks, 'o-')
ax.set_xlabel('interactions k')
ax.set_ylabel('distinct final genomes of 50 climbers')
ax.set_title(f'One peak at k = 0, {peaks[-1]} peaks at k = 9')
plt.show()

# %%
# Local maxima of the landscape
# -----------------------------
# The landscape the climbers walk is public: `get_local_maxima` returns the genomes that beat every one-bit mutant.
# Their number should grow with `k`, from the single peak at `k = 0` to about `2^n / (n + 1) ≈ 93` on the random
# landscape `k = n - 1`, dashed. Each count is the mean over ten landscapes.

counts = [
    np.mean([len(NKLandscapeSystem(n_bits=10, k=k, landscape_seed=seed).get_local_maxima()) for seed in range(10)])
    for k in range(10)
]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(10), counts, 'o-', label='mean over ten landscapes')
ax.axhline(2**10 / 11, color='grey', linestyle='--', label='2^n / (n + 1)')
ax.set_xlabel('interactions k')
ax.set_ylabel('local maxima of 1024 genomes')
ax.set_title(f'{counts[-1]:.1f} local maxima at k = 9')
ax.legend()
plt.show()
