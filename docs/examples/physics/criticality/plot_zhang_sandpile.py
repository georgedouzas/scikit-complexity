"""
# Zhang sandpile

Random packets of energy load the sites of a lattice, and a site whose energy passes the threshold gives all of it to
its four neighbours, which may pass it on in turn. Energy lost at the open edges balances the loading, and the pile
organizes itself into a critical state with avalanches of all sizes.
"""

# %%
# The pile of 32 x 32 sites starts from random energies. The default blueprint shows the energies between avalanches.

from collections.abc import Mapping, Sequence
from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.avalanches import TopplingInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state


class EnergySiteElement(Element):
    """Sites of the Zhang sandpile.

    Every site stores a continuous energy.

    A cascade loads the energy in random packets and resets the sites above the threshold.

    Args:
        label:
            The label of the site or the lattice of sites.

        energy:
            The initial energy, or one value per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, energy: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.energy = energy


class ZhangSandpileSystem(BaseSystem):
    """The Zhang sandpile.

    It is a continuous sandpile whose unstable sites give away all their energy.

    Every step loads a site chosen at random with a packet of energy of uniform size in `[0, threshold]`. A site whose
    energy reaches the threshold relaxes: its energy falls to 0 and each of its four neighbours gains a quarter of it,
    all at once, until no site is unstable. Energy that would go beyond the open edges is lost. The pile organizes
    itself into a critical state with avalanches of every size, recorded as `avalanche` events with their sizes,
    durations, and areas, and the energies of the sites cluster near a few values. The energies start uniformly at
    random below the threshold. The system has the energies `pile.energy`.

    Args:
        shape:
            The number of rows and columns.

        threshold:
            The energy at which a site relaxes, which is also the largest packet.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial energies.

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
        - Zhang 1989
        - Jensen 2023
    """

    _topics = ('lattice', 'avalanches', 'power law', 'continuous energy', 'sandpile')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
        threshold: float = 1.0,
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
        self.threshold = threshold

    @staticmethod
    def _load(packet: float, energies: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
        """Return the energies with a packet added on a random site.

        The packet has a uniform size in `[0, packet]`.
        """
        rng = random
        following = energies.copy()
        following[tuple(rng.integers(size) for size in energies.shape)] += rng.uniform(0.0, packet)
        return following

    def _build_system(self) -> System:
        """Return the Zhang sandpile, a continuous sandpile whose unstable sites give away all their energy."""
        energies = check_random_state(self.random_state).uniform(0.0, self.threshold, size=tuple(self.shape))
        space = LatticeSpace(tuple(self.shape), boundary='fixed')
        avalanche = TopplingInteraction(
            'avalanche',
            target='pile',
            state='energy',
            threshold=self.threshold,
            share=1 / 4,
            relaxation='reset',
            drive=partial(self._load, self.threshold),
        )
        return System(
            self.label,
            elements=[EnergySiteElement('pile', energy=energies.ravel(), space=space)],
            interactions=[avalanche],
        )


SYSTEM = 'zhang_sandpile'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ZhangSandpileSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(101) * 100)

# %%
# Avalanches and energies
# -----------------------
# In the critical state the sizes of the avalanches should spread over two decades with a heavy tail, and the energies
# of the sites, unlike their uniform start, should pile up near a few values, the quasi-units of the Zhang pile.

sizes = np.array([event.size for event in trajectory.events if event.time > 3000])
energies = np.ravel(np.asarray(trajectory.get_values('pile.energy'))[-1])
bins = np.logspace(0, np.log10(sizes.max()), 20)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.hist(sizes, bins=bins, density=True, log=True)
left.set_xscale('log')
left.set_xlabel('avalanche size')
left.set_ylabel('probability density')
right.hist(energies, bins=40)
right.set_xlabel('energy of a site')
right.set_ylabel('sites')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and in the run above every site ends below the threshold
# and the avalanches range from single sites to large ones.

check_system(ZhangSandpileSystem(random_state=0))
energies = np.asarray(trajectory.get_values('pile.energy'))
sizes = np.array([event.size for event in trajectory.events])
assert energies.max() < 1.0
assert energies.min() >= 0.0
assert sizes.min() == 1
assert sizes.max() > 100
