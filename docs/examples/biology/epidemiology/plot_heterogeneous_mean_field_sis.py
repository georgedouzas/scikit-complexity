"""
# Heterogeneous mean-field SIS

On a network with a broad degree distribution the hubs catch the infection first and keep it alive: the infected
density of every degree class settles at an endemic level that rises with the degree.
"""

# %%
# The example builds `HeterogeneousMeanFieldSISSystem` with degrees from 3 to 30 distributed as `k^-2.5` and a spreading
# rate above the threshold. The observer saves every frame with the default blueprint, whose primary view is the time
# series of the densities of the degree classes.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.networks import DegreeClassInfectionInteraction
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable


class DegreeClassElement(Element):
    """Infected density of the nodes of one degree, in heterogeneous mean field.

    A node of degree `k` recovers at rate 1 and is infected at rate `lam k Theta`, where
    `Theta = sum_k k P(k) rho_k / <k>` is the probability that an edge points to an infected node, a total over the
    degree classes, so `d rho_k / dt = -rho_k + lam k (1 - rho_k) Theta`. The classes are the members of a group, and
    the recovery and the infection are interactions of the group, which `HeterogeneousMeanFieldSISSystem` adds.
    `DegreeClassInfectionInteraction` holds the degree and its probability of every class.

    Args:
        label:
            The label of the class or the group of classes.

        rho:
            The initial infected density.

        n_members:
            The number of degree classes, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.01,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.rho = rho


class HeterogeneousMeanFieldSISSystem(BaseSystem):
    """The SIS epidemic on a power-law network, in heterogeneous mean field.

    The degrees run from `k_min` to `k_max` with `P(k) ~ k^-exponent`. The infection persists above the epidemic
    threshold `lam_c = <k> / <k^2>`, which vanishes on scale-free networks as `k_max` grows, and dies out below it. The
    system has the densities `network.rho` of the degree classes from `k_min` to `k_max`, members of the group
    `network`.

    Args:
        exponent:
            The exponent of the degree distribution.

        k_min:
            The smallest degree.

        k_max:
            The largest degree.

        lam:
            The spreading rate, the ratio of the infection and recovery rates.

        rho:
            The initial infected density of every class.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Pastor-Satorras and Vespignani 2001
        - Pastor-Satorras et al. 2015
    """

    _topics = ('network', 'mean field', 'ode', 'epidemic threshold', 'scale-free')

    def __init__(
        self,
        *,
        exponent: float = 2.5,
        k_min: int = 3,
        k_max: int = 30,
        lam: float = 0.2,
        rho: float = 0.01,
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
        self.exponent = exponent
        self.k_min = k_min
        self.k_max = k_max
        self.lam = lam
        self.rho = rho

    @staticmethod
    def _get_recovery(namespace: SimpleNamespace) -> Expression:
        """Return the recovery `-rho_k` of a degree class at rate 1."""
        return -namespace.target.rho

    def _build_system(self) -> System:
        """Return the system of the SIS epidemic on a network with power-law degrees."""
        degrees = np.arange(self.k_min, self.k_max + 1, dtype=float)
        weights = degrees**-self.exponent / np.sum(degrees**-self.exponent)
        classes = DegreeClassElement('network', rho=self.rho, n_members=len(degrees))
        interactions = [
            Interaction(
                'recovery',
                roles={'target': 'network'},
                laws=lambda s: [RateLaw(s.target.rho, -s.target.rho)],
            ),
            DegreeClassInfectionInteraction('infection', target='network', beta=self.lam, k=degrees, P=weights),
        ]
        return System(self.label, elements=[classes], interactions=interactions)


SYSTEM = 'heterogeneous_mean_field_sis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    HeterogeneousMeanFieldSISSystem(lam=0.2).prepare().simulate(horizon=np.arange(101) * 0.5, observers=[observer])
)

# %%
# Endemic density by degree
# -------------------------
# At the endemic state `rho_k = lam k Theta / (1 + lam k Theta)`, with `Theta` the probability that a link points to
# an infected node. Fitting the one number `Theta` to the final densities, the simulated densities should fall on that
# curve, and the threshold `<k> / <k^2>` should lie below `lam`.

degrees = np.arange(3, 31)
weights = degrees**-2.5 / np.sum(degrees**-2.5)
threshold = np.sum(weights * degrees) / np.sum(weights * degrees**2)
final = trajectory.get_values('network.rho')[-1]
theta = np.sum(weights * degrees * final) / np.sum(weights * degrees)
lam = 0.2
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(degrees, final, 'o', label='simulated')
ax.plot(degrees, lam * degrees * theta / (1 + lam * degrees * theta), '--', color='black', label='mean-field law')
ax.set_xlabel('degree k')
ax.set_ylabel('infected density rho_k')
ax.set_title(f'Hubs are infected most; threshold {threshold:.3f} < lam = {lam}')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, its degree classes are group members, and SIS dies out below
# `<k> / <k^2>` and persists above.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, random_state=None):
    """Return the trajectory of a system run until a time, seeded when it holds no seed of its own."""
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


check_system(HeterogeneousMeanFieldSISSystem(lam=0.2))
degrees = np.arange(3, 31, dtype=float)
weights = degrees**-2.5 / np.sum(degrees**-2.5)
threshold = (degrees @ weights) / (degrees**2 @ weights)
built = HeterogeneousMeanFieldSISSystem(lam=0.5 * threshold).prepare().system_
assert built.elements[0].n_members == degrees.size
np.testing.assert_allclose(built.get_params()['infection__k'], degrees)
np.testing.assert_allclose(built.get_params()['infection__P'], weights)
below = _run_until(HeterogeneousMeanFieldSISSystem(lam=0.5 * threshold), 100, dt=1.0)
above = _run_until(HeterogeneousMeanFieldSISSystem(lam=2 * threshold), 100, dt=1.0)
assert below.get_values('network.rho')[-1].max() < 1e-6
assert above.get_values('network.rho')[-1].min() > 1e-3
assert np.all(np.diff(above.get_values('network.rho')[-1]) > 0)
assert '\nReferences:\n' in str(HeterogeneousMeanFieldSISSystem.__doc__)
