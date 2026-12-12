"""
# Self-indexed shift over a group alphabet

Every cell holds an element of the group and takes the value of the cell at the product of its site and that value,
`τ(x)(g) = x(g · x(g))`. The cell it reads moves with the configuration, so on an infinite group no finite memory set
describes the map, which is continuous and equivariant but no cellular automaton. The run truncates the free group of
rank 2 to a ball of radius 4, where a product outside the ball reads `-1`, an element that is no element.
"""

# %%
# The ball holds 161 elements on rings by word length, colored by the number of the element each cell holds.

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_gap import SymmetricGroup

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.computer_science.automata import SelfIndexedShiftSystem

SYSTEM = 'self_indexed_shift'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    SelfIndexedShiftSystem(radius=4, random_state=0).prepare().simulate(horizon=np.arange(7), observers=[observer])
)

# %%
# Truncation and equivariance
# ---------------------------
# On the ball, a cell whose product leaves the ball loses its element and keeps losing it, so the fraction of cells
# without an element should only grow, the price of the truncation. On a finite group, the symmetric group of degree
# 4 with every product a site, translating a configuration by an element `h` should translate its image by `h`, the
# equivariance `τ(h x) = h τ(x)` that holds on every group. The table of products `g h` is filled site by site, since
# every site `h` is an earlier site times one generator or its inverse.

values = trajectory.get_values('cells.value')
lost = (values == -1).mean(axis=1)
finite = SelfIndexedShiftSystem(group=SymmetricGroup(4), radius=None, random_state=1)
space = finite.prepare().system_.elements[0].space.prepare()
products = np.zeros((space.size_, space.size_), dtype=int)
products[:, 0] = np.arange(space.size_)
for site in range(1, space.size_):
    parent, letter = np.argwhere(space.generator_table_[:site] == site)[0]
    products[:, site] = space.generator_table_[products[:, parent], letter]
start = finite.prepare().system_.elements[0].value
image = finite.prepare().simulate(horizon=1).get_values('cells.value')[-1]
gaps = []
for element in range(space.size_):
    inverse = int(np.flatnonzero(products[element] == 0)[0])
    moved = SelfIndexedShiftSystem(
        group=SymmetricGroup(4),
        radius=None,
        initial=start[products[inverse]],
        random_state=0,
    )
    moved_image = moved.prepare().simulate(horizon=1).get_values('cells.value')[-1]
    gaps.append(int((moved_image != image[products[inverse]]).sum()))
fig, (truncation, equivariance) = plt.subplots(1, 2, figsize=(10, 4))
truncation.plot(trajectory.times, lost, 'o-')
truncation.set_xlabel('step')
truncation.set_ylabel('fraction of cells without an element')
truncation.set_title('Products leave the ball of F2')
equivariance.plot(np.arange(space.size_), gaps, 'o')
equivariance.set_xlabel('translating element h of S4')
equivariance.set_ylabel(r'cells where $\tau(hx) \neq h\tau(x)$')
equivariance.set_ylim(-0.5, 1)
equivariance.set_title('Equivariant on a finite group')
fig.tight_layout()
plt.show()
