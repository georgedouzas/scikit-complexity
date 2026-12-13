"""
# Discrete Laplacian as a linear automaton

The cells sit on a ring, the cyclic group of order 101, and each becomes `x(g - 1) + x(g + 1) - 2 x(g)` modulo 3, the
element `a^-1 + a - 2` of the group ring over the field of three elements. From a single 1 the values spread at one
cell per step on each side, as the coefficients of `(x + 1/x - 2)^t` reduced modulo 3, a self-similar triangle.
"""

# %%
# The space-time image shows the ring at every step, the oldest at the top, colored by value.

import matplotlib.pyplot as plt
import numpy as np

from skcomplex.core.analysis import automaton
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import LatticeSpace, Neighborhood
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System
from skcomplex.systems.computer_science.automata import LinearRingAutomatonSystem

SYSTEM = 'linear_ring_automaton'

system = LinearRingAutomatonSystem(n_cells=101, modulus=3)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=np.arange(41), observers=[observer])

# %%
# Nonzero cells and invertibility
# -------------------------------
# The values are the coefficients of `(x + 1/x - 2)^t` modulo 3, so the number of nonzero cells jumps up and down
# as Lucas' theorem predicts, and it stays below the width `2 t + 1` of the light cone. The automaton is the circulant
# matrix of `a^-1 + a - 2`, whose rank over GF(3) decides whether a configuration can be recovered from its image, and
# on the integers its Laurent polynomial is surjective, not being zero, but not invertible, not being a monomial.


values = trajectory.get_values('cells.value')
steps = np.arange(values.shape[0])
ring = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
laplacian = System(
    elements=[Element('cells', values={'value': 0}, space=LatticeSpace(101))],
    interactions=[
        Interaction(
            'laplacian',
            roles={'target': 'cells'},
            laws=lambda s: [
                UpdateLaw(s.target.value, (1, -2, 1), neighborhood=ring, rule='linear', rule_params={'field': 'GF(3)'}),
            ],
        ),
    ],
)
invertible = automaton(laplacian, kind='injective').injective
surjective = automaton(laplacian, kind='surjective', kind_params={'infinite': True}).surjective
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(steps, (values != 0).sum(axis=1), 'o-', label='nonzero cells')
ax.plot(steps, 2 * steps + 1, '--', label='light cone $2t + 1$')
ax.set_xlabel('step $t$')
ax.set_ylabel('cells')
ax.set_title(
    f'Invertible on the ring: {invertible}, surjective on Z: {surjective}',
)
ax.legend()
plt.show()
