"""
# Moran process

In a population of constant size, one individual reproduces and one dies at every step. A single mutant with a
selective advantage usually disappears by drift, but when it survives the first steps it sweeps through the
population and fixes, with the probability Moran computed.
"""

# %%
# Fifty individuals start with ten mutants that have a 20% advantage. The default blueprint shows the share of
# mutants, the mean of the trait, rising to fixation, with the spread of the trait peaking halfway.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.biology.evolution import MoranProcessSystem

SYSTEM = 'moran_process'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    MoranProcessSystem(n_individuals=50, mutants=10, selection=0.2, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(41.0))
)

# %%
# Fixation probability
# --------------------
# A single mutant of relative fitness `r` fixes with probability `(1 - 1 / r) / (1 - 1 / r^N)`. Repeating the
# process from one mutant many times, the share of runs where it fixes should match that formula, well above the
# neutral `1 / N`.


def mutants_of(trajectory):
    """Return the number of mutants at every frame."""
    frames = range(len(trajectory.times))
    return np.array([np.sum(trajectory.get_agents('population', frame).values['trait'] > 0) for frame in frames])


rng = np.random.default_rng(1)
size, selection, runs = 20, 0.5, 60
fixed = 0
for _ in range(runs):
    trajectory = (
        MoranProcessSystem(n_individuals=size, selection=selection, random_state=rng)
        .prepare()
        .simulate(horizon=np.arange(151.0))
    )
    fixed += mutants_of(trajectory)[-1] == size
r = 1 + selection
fig, (sweep, probability) = plt.subplots(1, 2, figsize=(11, 4))
sweep.plot(trajectory.times, mutants_of(trajectory))
sweep.set_xlabel('step')
sweep.set_ylabel('mutants')
sweep.set_title('Ten mutants with a 20% advantage sweep')
probability.bar(['simulated', 'Moran', 'neutral 1/N'], [fixed / runs, (1 - 1 / r) / (1 - r**-size), 1 / size])
probability.set_ylabel('fixation probability of one mutant')
probability.set_title(f'{runs} runs, N = {size}, r = {r}')
fig.tight_layout()
plt.show()

# %%
# Frequency-dependent fixation
# ----------------------------
# With a payoff matrix the fitness of an individual depends on the composition of the population. The first row and
# column of the matrix belong to the mutants, here cooperators, and the second to the residents, here defectors. The
# fitness is `1 - w + w pi` for the payoff `pi` against the others and the intensity of selection `w`. In the
# prisoner's dilemma a cooperator fixes less often than a neutral mutant, and more rarely the stronger the selection.
# In the snowdrift game a cooperator does well among defectors, so it fixes more often than a neutral mutant. The lines
# give the exact fixation probability, and the points the share of fixed runs with three standard errors.

games = {"prisoner's dilemma": ((3, 0), (5, 1)), 'snowdrift': ((3, 2), (4, 0))}
size, runs, simulated = 10, 30, (0.3, 0.6, 1.0)
frames = np.arange(101.0)
intensities = np.linspace(0, 1, 21)
fig, ax = plt.subplots(figsize=(6, 4))
for name, payoff in games.items():
    system = MoranProcessSystem(n_individuals=size, payoff=payoff)
    exact = [system.set_params(w=w).get_fixation_probability() for w in intensities]
    color = ax.plot(intensities, exact, label=f'{name}, exact')[0].get_color()
    shares = []
    for w in simulated:
        ends = [
            system.set_params(w=w, random_state=seed).prepare().simulate(horizon=frames).get_values('mutants')[-1]
            for seed in range(runs)
        ]
        shares.append(np.mean(np.asarray(ends) == size))
    errors = [3 * np.sqrt(max(share * (1 - share), 1 / runs) / runs) for share in shares]
    ax.errorbar(simulated, shares, yerr=errors, fmt='o', color=color, label=f'{name}, simulated')
ax.axhline(1 / size, color='gray', linestyle='--', label='neutral 1/N')
ax.set_xlabel('intensity of selection w')
ax.set_ylabel('fixation probability of one cooperator')
ax.set_title(f'N = {size}, {runs} runs per point')
ax.legend()
fig.tight_layout()
plt.show()
