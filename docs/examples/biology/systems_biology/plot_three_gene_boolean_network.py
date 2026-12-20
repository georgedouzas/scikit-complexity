"""
# Three-gene Boolean network

Three genes updated synchronously by AND, OR, and NOT run from the state 100 into a cycle of period three, while the
state 011 is a point attractor.
"""

# %%
# The example builds `ThreeGeneBooleanNetworkSystem` and starts it from the state `100`, `g1` on. The observer saves
# every step with the default blueprint, whose primary view is the time series of the three genes.

import math

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.systems_biology_boolean import ThreeGeneBooleanNetworkSystem
from shared.checks import check_system
from skcomplex.core.engine.viz import RerunObserver

SYSTEM = 'three_gene_boolean_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ThreeGeneBooleanNetworkSystem(x=(1, 0, 0)).prepare().simulate(horizon=np.arange(11), observers=[observer])

# %%
# Attractors from every state
# ---------------------------
# Running the network from each of its eight states should reproduce the state transition map of Raman (2021): the
# states `000`, `011`, `101` reach the point attractor `011`, and all the others fall on the cycle `001 -> 010 -> 111`.

fig, ax = plt.subplots(figsize=(7, 4))
for start in range(8):
    bits = tuple(int(bit) for bit in format(start, '03b'))
    run = ThreeGeneBooleanNetworkSystem(x=bits).prepare().simulate(horizon=8)
    code = 4 * run.get_values('g1.x') + 2 * run.get_values('g2.x') + run.get_values('g3.x')
    ax.plot(run.times, code + 0.06 * (start - 3.5), 'o-', label=format(start, '03b'))
ax.set_yticks(np.arange(8), [format(code, '03b') for code in range(8)])
ax.set_xlabel('step')
ax.set_ylabel('state g1 g2 g3')
ax.set_title('Every state ends on 011 or on the cycle 001, 010, 111')
ax.legend(title='start', ncol=2, fontsize='small')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and it follows its transition table.


def _states(trajectory, names):
    """Return the Boolean states of a network as strings of bits, one per step."""
    values = np.array([trajectory.get_values(f'{name}.x') for name in names]).T.astype(int)
    return [''.join(str(bit) for bit in row) for row in values]


def _period(states):
    """Return the period of the cycle that a sequence of states ends on."""
    last = states[-1]
    return next(lag for lag in range(1, len(states)) if states[-1 - lag] == last)


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(ThreeGeneBooleanNetworkSystem(x=(1, 0, 0)))

# Every state goes to the successor the book lists, so `011` is fixed and `001` starts a 3-cycle.
successors = {
    '000': '011',
    '001': '010',
    '010': '111',
    '011': '011',
    '100': '001',
    '101': '000',
    '110': '101',
    '111': '001',
}
for state, successor in successors.items():
    trajectory = _run_with_solver(
        ThreeGeneBooleanNetworkSystem(x=tuple(int(bit) for bit in state)),
        until=1,
        dt=1,
    )
    assert _states(trajectory, ('g1', 'g2', 'g3')) == [state, successor]
trajectory = _run_with_solver(ThreeGeneBooleanNetworkSystem(x=(1, 0, 0)), until=10, dt=1)
assert _period(_states(trajectory, ('g1', 'g2', 'g3'))) == 3
