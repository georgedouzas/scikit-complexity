"""
# Dissipative zero-range process

Energy quanta enter the root of a binary tree from a hot reservoir and cascade down to the leaves, where they are
dissipated. The image shows the five levels of the tree on rings around the root, with the leaves on the outer ring
and every node colored by its number of quanta: the root holds the most quanta, and the outer rings are mostly empty.
"""

# %%
# The example builds `DissipativeZeroRangeSystem` with five levels of two branches, transfer rates `nu_j = k_j^0.5`,
# a hot reservoir at `beta_ext = 0.2` that makes the cascade visible, and a dissipation rate 1 at the leaves. The
# observer saves every frame with the default blueprint, whose primary view is the drawing of the tree. The Numba
# backend runs the transfers in a compiled loop.

import itertools
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.driven_particles import ReservoirInteraction, ZeroRangeHopInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import BaseInteraction
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend, NumbaBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable

TREE_ASPECT = 0.7


class TreeNodeElement(Element):
    """Nodes of a tree that hold a number `n` of energy quanta each.

    Every node is drawn at a fixed position.

    Args:
        label:
            The label of the node or the group.

        n:
            The initial number of quanta, or one number per node.

        x:
            The position of the node in the drawing of the tree, or one position per node.

        n_members:
            The number of nodes, or `None` for one.
    """

    _visual = (
        'points',
        {'position': 'x', 'radius': 0.04, 'color_by': 'n', 'color_range': (0.0, 2.0), 'states': (), 'trail': 0},
    )

    def __init__(self, label: str, *, n: object = 0.0, x: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.n = n
        self.x = x


class DissipativeZeroRangeSystem(BaseSystem):
    """The dissipative zero-range process on a tree.

    Energy is injected at the root and lost at the leaves.

    Level `j` of the tree has `m^(j - 1)` nodes, each with `m` branches to the next level. A quantum `epsilon0` of
    energy crosses a branch between levels `j` and `j + 1` at rate `nu_j = nu k_j^alpha`, `k_j = m^(j - 1)`, in either
    direction from an occupied node. A reservoir at the inverse temperature `beta_ext` exchanges quanta with the root,
    adding one at rate `nu exp(-beta_ext epsilon0)` and removing one at rate `nu`, and every leaf loses a quantum at the
    rate `dissipation`. The stationary distribution is a product of geometric laws `z_j^n`, with `z_j` the solution of
    the linear balance of the currents `nu_j (z_j - z_(j + 1))` at every level, and the injected flux is `nu
    (exp(-beta_ext epsilon0) - z_1)`. The system has the quanta `nodes.n` of the nodes in breadth-first order, from the
    root to the leaves.

    Args:
        n_levels:
            The number of levels `M`.

        branches:
            The number `m` of branches of every node above the leaves.

        nu:
            The rate scale of transfers and of the exchange with the reservoir.

        alpha:
            The exponent of the growth of the transfer rate with the pseudo wave number `k_j`.

        beta_ext:
            The inverse temperature of the reservoir.

        epsilon0:
            The quantum of energy.

        dissipation:
            The rate at which every leaf loses a quantum.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin 2021
        - Bertin 2005
    """

    _topics = ('zero-range process', 'energy cascade', 'nonequilibrium', 'tree', 'jump process')

    def __init__(
        self,
        *,
        n_levels: int = 5,
        branches: int = 2,
        nu: float = 1.0,
        alpha: float = 0.5,
        beta_ext: float = 1.0,
        epsilon0: float = 1.0,
        dissipation: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.n_levels = n_levels
        self.branches = branches
        self.nu = nu
        self.alpha = alpha
        self.beta_ext = beta_ext
        self.epsilon0 = epsilon0
        self.dissipation = dissipation

    @staticmethod
    def _get_level_start(level: int, branches: int) -> int:
        """Return the index of the first node of a level of a tree.

        The levels are counted from level 1, in breadth-first order.
        """
        return (branches ** (level - 1) - 1) // (branches - 1)

    @staticmethod
    def _get_tree_layout(n_levels: int, branches: int) -> Array:
        """Return the drawing positions of the nodes of a tree in breadth-first order.

        The positions lie on ellipses around the root.
        """
        rings = []
        for level in range(1, n_levels + 1):
            width = branches ** (level - 1)
            radius = (level - 1) / max(n_levels - 1, 1)
            angles = 2 * np.pi * (np.arange(width) + 0.5) / width
            rings.append(radius * np.column_stack([np.cos(angles), TREE_ASPECT * np.sin(angles)]))
        return np.concatenate(rings)

    def _build_system(self) -> System:
        """Return the nodes of the tree, the transfers between levels, the injection, and the dissipation."""
        n_nodes = self._get_level_start(self.n_levels + 1, self.branches)
        nodes = TreeNodeElement('nodes', x=self._get_tree_layout(self.n_levels, self.branches), n_members=n_nodes)
        interactions: list[BaseInteraction] = []
        for level in range(1, self.n_levels):
            rate = self.nu * float(self.branches ** (level - 1)) ** self.alpha
            start, below = self._get_level_start(level, self.branches), self._get_level_start(level + 1, self.branches)
            for index in range(self.branches ** (level - 1)):
                for branch in range(self.branches):
                    child = below + self.branches * index + branch
                    link = (f'nodes[{start + index}]', f'nodes[{child}]')
                    interactions.append(
                        ZeroRangeHopInteraction(f'transfer_{start + index}_{child}', link=link, p=rate, q=rate, b=0.0),
                    )
        leaves = tuple(
            f'nodes[{index}]' for index in range(self._get_level_start(self.n_levels, self.branches), n_nodes)
        )
        interactions += [
            ReservoirInteraction(
                'injection',
                sites=('nodes[0]',),
                inflow=self.nu * np.exp(-self.beta_ext * self.epsilon0),
                outflow=self.nu,
            ),
            ReservoirInteraction('dissipation', sites=leaves, outflow=self.dissipation),
        ]
        return System(
            self.label,
            elements=[nodes],
            interactions=interactions,
            space=ContinuousSpace(n_dim=2),
            backend=NumbaBackend(),
        )


SYSTEM = 'dissipative_zero_range'

system = DissipativeZeroRangeSystem(
    n_levels=5,
    branches=2,
    alpha=0.5,
    beta_ext=0.2,
    backend=NumbaBackend(),
    random_state=0,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Temperature profile across scales
# ---------------------------------
# The stationary state is a product of geometric laws `exp(-beta_j n epsilon0)` per level, with
# `z_j = exp(-beta_j epsilon0)` solving the balance of the currents `nu_j (z_j - z_(j + 1))` of Bertin's equations
# (3.56) to (3.58). The
# probability that a node of level `j` holds a quantum is `z_j`, so `beta_j = -ln P(n > 0)`. For `alpha > -1` the
# inverse temperature should grow across the levels, with a finite energy flux, and for `alpha < -1` it should stay
# close to `beta_ext` down to the last levels, where the dissipation of the finite tree sets in. These runs use the
# reservoir at `beta_ext = 1` of Bertin's figure 3.4.


def balance_profile(n_levels, branches, alpha, *, nu=1.0, beta_ext=1.0, dissipation=1.0):
    """Return the inverse temperatures `beta_j` that solve the balance of currents of every level."""
    rates = nu * (branches ** np.arange(n_levels - 1)) ** alpha
    matrix, source = np.zeros((n_levels, n_levels)), np.zeros(n_levels)
    source[0], matrix[0, 0] = nu * np.exp(-beta_ext), nu
    for level in range(n_levels - 1):
        matrix[level, level] += branches * rates[level]
        matrix[level, level + 1] -= branches * rates[level]
        matrix[level + 1, level + 1] += rates[level]
        matrix[level + 1, level] -= rates[level]
    matrix[-1, -1] += dissipation
    return -np.log(np.linalg.solve(matrix, source))


levels = np.arange(1, 6)
starts = 2 ** np.arange(6) - 1
fig, profile = plt.subplots(figsize=(6, 4))
for alpha in (0.5, -2.0):
    run = (
        DissipativeZeroRangeSystem(alpha=alpha, backend=NumbaBackend(), random_state=0)
        .prepare()
        .simulate(horizon=np.arange(4001.0))
    )
    quanta = run.get_values('nodes.n')[100:] > 0
    measured = [-np.log(quanta[:, start:stop].mean()) for start, stop in itertools.pairwise(starts)]
    profile.plot(levels, measured, 'o', label=f'simulation, alpha = {alpha}')
    profile.plot(levels, balance_profile(5, 2, alpha), color='black')
profile.axhline(1.0, color='gray', linestyle='--', label='beta_ext')
profile.set_xlabel('level j')
profile.set_ylabel('inverse temperature beta_j')
profile.set_title('Energy cascade: beta_j against the balance of currents (lines)')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the occupation of every level matches the balance of
# currents of the product stationary state, decreasing down the tree.


def _tree_occupation_probabilities(*, n_levels, branches, nu, alpha, beta_ext, dissipation):
    """Return the probabilities `z_j` that a node of level `j` is occupied, from the balance of currents of Bertin."""
    rates = nu * (branches ** np.arange(n_levels - 1)) ** alpha
    matrix, source = np.zeros((n_levels, n_levels)), np.zeros(n_levels)
    source[0] = nu * np.exp(-beta_ext)
    matrix[0, 0] = nu
    for level in range(n_levels - 1):
        down = branches * rates[level]
        matrix[level, level] += down
        matrix[level, level + 1] -= down
        matrix[level + 1, level + 1] += rates[level]
        matrix[level + 1, level] -= rates[level]
    matrix[-1, -1] += dissipation
    return np.linalg.solve(matrix, source)


check_system(
    DissipativeZeroRangeSystem(n_levels=5, branches=2, alpha=0.5, beta_ext=0.2, backend=NumbaBackend(), random_state=0),
)
settings = {'n_levels': 4, 'branches': 2, 'nu': 1.0, 'alpha': 0.5, 'beta_ext': 1.0, 'dissipation': 0.5}
tree = DissipativeZeroRangeSystem(**settings, backend=NumbaBackend(), random_state=0).prepare()
quanta = tree.simulate(horizon=np.arange(6001.0)).get_values('nodes.n')[100:]
starts = [0, 1, 3, 7, 15]
occupied = [(quanta[:, start:stop] > 0).mean() for start, stop in itertools.pairwise(starts)]
expected = _tree_occupation_probabilities(**settings)
np.testing.assert_allclose(occupied, expected, atol=0.02)
assert np.all(np.diff(expected) < 0)
