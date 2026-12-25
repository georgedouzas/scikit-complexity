"""
# Fixed-energy sandpile

A sandpile without drive and without loss: grains topple on a periodic lattice, so their number never changes. Below a
critical density the topplings stop in an absorbing configuration, and above it the pile stays active forever, an
absorbing phase transition whose order parameter is the density of active sites.
"""

# %%
# The pile of 32 x 32 sites starts with 2.3 grains per site scattered at random, above the critical density. The
# default blueprint shows the heights, which keep toppling.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import where
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

THRESHOLD = 4


class GrainSiteElement(Element):
    """Sites of a sandpile.

    Every site holds a number of grains.

    Args:
        label:
            The label of the site or the lattice of sites.

        height:
            The initial number of grains, or one number per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, height: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.height = height


class ToppleInteraction(Interaction):
    """Parallel toppling of a sandpile without drive.

    Every site at or above the threshold topples once a step.

    Every step, every site that holds at least `threshold` grains loses `threshold` grains, and every site gains one
    grain from each toppling neighbour, all at once. On a periodic lattice no grain is lost, so the number of grains is
    conserved, and the activity either dies out in an absorbing configuration or lasts forever.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the lattice group of sites.

        threshold:
            The number of grains at which a site topples, the number of its neighbours.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, threshold: int = 4) -> None:
        super().__init__(label)
        self.target = target
        self.threshold = threshold

    def _get_topple(self, height: Array, *around: Array, **kwargs: object) -> Array:
        """Return the heights after every site at or above the threshold topples once."""
        gained = np.sum([neighbor >= self.threshold for neighbor in around], axis=0)
        return height - self.threshold * (height >= self.threshold) + gained

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the toppling of the heights of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        neighborhood = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
        self.laws_ = [
            DynamicLaw(
                target=context.target.height,
                update=self._get_topple,
                update_params={'neighborhood': neighborhood},
                label=self.label,
            ),
        ]


def _get_active(site: SimpleNamespace) -> Expression:
    """Return 1 for an active site and 0 otherwise.

    An active site holds at least the threshold.
    """
    return where(site.height >= THRESHOLD, 1, 0)


class FixedEnergySandpileSystem(BaseSystem):
    """The fixed-energy sandpile.

    It is a Bak-Tang-Wiesenfeld pile with no drive and no loss on a periodic lattice.

    Every step, every site with at least four grains gives one grain to each of its four neighbours, all at once. The
    lattice is periodic, so the density of grains `density` is conserved, and it controls an absorbing phase transition.
    Below the critical density, about 2.125 on the square lattice, the topplings stop in an absorbing configuration, and
    above it the pile stays active forever. The density of active sites, the observable `activity`, is the order
    parameter. The grains start scattered uniformly at random over the sites. The system has the heights `pile.height`
    and the observable `activity`, the density of active sites.

    Args:
        shape:
            The number of rows and columns.

        density:
            The mean number of grains per site.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial grains.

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
        - Dickman, Vespignani, and Zapperi 1998
        - Vespignani et al. 2000
        - Gros 2015
    """

    _topics = ('lattice', 'absorbing states', 'phase transition', 'conservation', 'sandpile')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
        density: float = 2.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('activity', _get_active, group='pile'),),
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
        self.density = density

    def _build_system(self) -> System:
        """Return the system of the pile, built from its model parameters."""
        size = int(np.prod(self.shape))
        rng = check_random_state(self.random_state)
        grains = rng.integers(size, size=round(self.density * size))
        heights = np.bincount(grains, minlength=size).astype(float)
        space = LatticeSpace(tuple(self.shape), boundary='periodic')
        return System(
            self.label,
            elements=[GrainSiteElement('pile', height=heights, space=space)],
            interactions=[ToppleInteraction('topple', target='pile', threshold=THRESHOLD)],
        )


SYSTEM = 'fixed_energy_sandpile'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = FixedEnergySandpileSystem(random_state=0).prepare().simulate(observers=[observer], horizon=500)

# %%
# Absorbing phase transition
# --------------------------
# The density of active sites after 500 steps should be zero below a critical density near 2.125, dashed, and grow
# continuously above it.

densities = np.linspace(1.9, 2.6, 15)
activities = []
for density in densities:
    run = FixedEnergySandpileSystem(density=density, random_state=0).prepare().simulate(horizon=500)
    activities.append(np.mean(run.get_values('activity')[-100:]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(densities, activities, 'o-')
ax.axvline(2.125, linestyle='--', color='black')
ax.set_xlabel('density of grains')
ax.set_ylabel('density of active sites')
ax.set_title('Absorbing phase transition of the fixed-energy sandpile')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the grains are conserved, and the activity dies below
# the critical density and lasts above it.

check_system(FixedEnergySandpileSystem(random_state=0))
for density, active in ((1.9, False), (2.5, True)):
    run = FixedEnergySandpileSystem(density=density, random_state=0).prepare().simulate(horizon=np.arange(501))
    heights = np.asarray(run.get_values('pile.height'))
    assert np.all(heights.reshape(len(heights), -1).sum(axis=1) == round(density * 32 * 32))
    activity = np.asarray(run.get_values('activity'))[-50:]
    assert (activity.min() > 0.05) if active else (activity.max() == 0)
