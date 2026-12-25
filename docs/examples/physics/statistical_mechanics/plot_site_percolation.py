"""
# Site percolation

Each site of a square lattice is occupied with probability `p`, and a fire lit along the top row burns, one layer per
step, every cluster of occupied sites connected to it. Above the threshold `p_c = 0.5927` a cluster spans the lattice
and the fire reaches the bottom row. Slightly above it, as here, the burnt cluster is a sparse fractal full of holes and
dead ends. The view shows a 128 x 128 lattice at `p = 0.6` once the fire has gone out, with burnt sites the brightest.
"""

# %%
# The example builds `SitePercolationSystem`. One step moves the fire front by one site. The observer saves every
# step with the default blueprint, whose primary view is the image of the covers: empty, occupied, burning, and burnt.
# A second observer, defined below, records the size of the largest burnt cluster at every step.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from shared.checks import check_system, expect_error
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import BaseObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

BURNING = 2


BURNT = 3


NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class PercolationSiteElement(Element):
    """Sites of a percolation lattice.

    Every site is empty at 0, occupied at 1, burning at 2, or burnt at 3.

    Args:
        label:
            The label of the site or the lattice of sites.

        cover:
            The initial cover, 0, 1, 2, or 3, or one cover per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, cover: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.cover = cover


class FireSpreadInteraction(Interaction):
    """Fire on a percolation lattice.

    Fire spreads from burning sites to their occupied neighbours and burns out in one step, so a fire lit along one
    edge burns exactly the clusters that touch that edge.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose value `cover` is 0, 1, 2, or 3.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _burn(cover: Array, *around: Array, **kwargs: object) -> Array:
        """Return the next cover of a site.

        The site burns out, catches fire from a burning neighbour, or stays.
        """
        catches = (cover == 1) & np.any(np.stack(around) == BURNING, axis=0)
        return np.where(cover == BURNING, BURNT, np.where(catches, BURNING, cover))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the spread and the burning out of the fire.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.target.cover,
                update=self._burn,
                update_params={'neighborhood': NEAREST},
                label=self.label,
            ),
        ]


class SitePercolationSystem(BaseSystem):
    """Site percolation probed by a fire lit along the top row.

    The fire spans the lattice above `p_c = 0.5927`.

    Sites are occupied with probability `p`, and the fire burns the clusters connected to the top row, one layer of
    sites per step. The system has the covers `lattice.cover`.

    Args:
        shape:
            The number of rows and columns.

        p:
            The occupation probability.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the occupations.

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
        - Broadbent and Hammersley 1957
        - Stauffer and Aharony 1994
        - Charbonneau 2017
    """

    _topics = ('lattice', 'percolation', 'phase transition', 'fire')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        p: float = 0.6,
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
        self.shape = shape
        self.p = p

    def _build_system(self) -> System:
        """Return the occupied sites with the fire lit along the top row."""
        shape = tuple(self.shape)
        cover = (check_random_state(self.random_state).random(shape) < self.p).astype(float)
        cover[0] *= BURNING
        sites = PercolationSiteElement('lattice', cover=cover.ravel(), space=LatticeSpace(shape, boundary='fixed'))
        fire = FireSpreadInteraction('fire', target='lattice')
        return System(self.label, elements=[sites], interactions=[fire])


class LargestClusterObserver(BaseObserver):
    """Observer that records the size of the largest burnt cluster at every frame.

    Attributes:
        times_:
            The time of every frame.

        sizes_:
            The number of sites of the largest connected cluster of burnt sites at every frame.
    """

    def _prepare(self, problem):
        """Start with no frames."""
        self.times_ = []
        self.sizes_ = []

    def _apply(self, frame=None):
        """Record the size of the largest burnt cluster of the frame."""
        if frame is None:
            return
        labels, count = ndimage.label(frame.get_lattice('lattice.cover') == BURNT)
        self.times_.append(frame.time)
        self.sizes_.append(int(np.bincount(labels.ravel())[1:].max()) if count else 0)


SYSTEM = 'site_percolation'

system = SitePercolationSystem(shape=(128, 128), p=0.6, random_state=2)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
clusters = LargestClusterObserver()
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer, clusters], horizon=299)

# %%
# The largest burnt cluster
# -------------------------
# The custom observer saw every step of the same run. The largest burnt cluster grows while the front advances through
# the sparse fractal and stops growing once the fire goes out.

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(clusters.times_, clusters.sizes_)
ax.set_xlabel('step')
ax.set_ylabel('sites of the largest burnt cluster')
ax.set_title('The largest burnt cluster grows until the fire goes out')
fig.tight_layout()
plt.show()

# %%
# Spanning probability and finite-size scaling
# --------------------------------------------
# The fire spans the lattice when it reaches the bottom row. On an infinite lattice the spanning probability jumps
# from zero to one at `p_c`. On finite lattices it rises over a window that shrinks as `L^(-1 / nu)` with
# `nu = 4 / 3`. Over 30 lattices per point, the curves of larger lattices should be steeper and all of them should
# cross near `p_c`.


def spans(side, p, seed):
    """Return whether the fire lit along the top row of a lattice reaches its bottom row."""
    run = SitePercolationSystem(shape=(side, side), p=p, random_state=seed).prepare().simulate(horizon=4 * side)
    return bool((run.get_values('lattice.cover')[-1].reshape(side, side)[-1] >= 2).any())


probabilities = np.linspace(0.5, 0.7, 17)
fig, ax = plt.subplots(figsize=(7, 4))
for side in (16, 32, 64):
    spanning = [np.mean([spans(side, p, seed) for seed in range(30)]) for p in probabilities]
    ax.plot(probabilities, spanning, 'o-', label=f'L = {side}')
ax.axvline(0.5927, color='gray', linestyle='--', label='p_c = 0.5927')
ax.set_xlabel('occupation probability p')
ax.set_ylabel('spanning probability')
ax.set_title('The spanning transition sharpens with the lattice size')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the fire burns the clusters that touch the top row, which
# span the lattice only above the threshold.

check_system(SitePercolationSystem(shape=(128, 128), p=0.6, random_state=2), observers=[clusters])
assert len(clusters.sizes_) == len(trajectory.times)
assert np.all(np.diff(clusters.sizes_) >= 0)
assert 0 < clusters.sizes_[-1] <= np.count_nonzero(trajectory.get_lattice('lattice.cover')[-1] == BURNT)


class _FailingObserver(BaseObserver):
    """Observer that fails at the first frame."""

    def _apply(self, frame=None):
        """Fail."""
        error_msg = '_FailingObserver failed'
        raise RuntimeError(error_msg)


with expect_error(RuntimeError, '_FailingObserver'):
    check_system(SitePercolationSystem(shape=(16, 16), random_state=0), observers=[_FailingObserver()])
for p, spans in [(0.45, False), (0.75, True)]:
    sample = SitePercolationSystem(shape=(40, 40), p=p, random_state=1).prepare()
    occupied = np.reshape(sample.system_.elements[0].cover, (40, 40)) > 0
    burnt = sample.simulate(horizon=200).get_lattice('lattice.cover')[-1] == 3
    labels, _ = ndimage.label(occupied)
    lit = np.isin(labels, np.setdiff1d(labels[0], [0]))
    assert np.array_equal(burnt, lit)
    assert burnt[-1].any() == spans
