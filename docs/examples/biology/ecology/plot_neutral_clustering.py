"""
# Neutral clustering

Organisms that divide, die, and hop on a ring of 128 patches gather in clusters, one column per patch and one row per
frame: from a uniform start, dense patches grow next to empty stretches, although births balance deaths everywhere.
"""

# %%
# The example builds `NeutralClusteringSystem` with 10 organisms per patch, division and death at the rate 1, and hops
# to each neighbour at the rate 0.5. The observer saves every second frame with the default blueprint, whose primary
# view is the space-time image of the numbers of organisms, the oldest frame at the top.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from scipy.integrate import solve_ivp

from shared.biology.populations import NeutralBirthInteraction, NeutralDeathInteraction
from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import BaseInteraction, Interaction
from skcomplex.components.laws import DynamicLaw, JumpLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class HabitatPatchElement(Element):
    """Patch of space, a compartment of `x` organisms that divide and die.

    The divisions and deaths of `NeutralClusteringSystem` happen at the same rate, so the number of organisms is a
    symmetric random walk, and an empty patch stays empty without arrivals from its neighbours.

    Args:
        label:
            The label of the patch or of the lattice of patches.

        x:
            The initial number of organisms.

        n_members:
            The number of patches, or `None` for one.

        space:
            The lattice with one patch per site, or `None` for none.
    """

    _visual = ('image', {'low': 0.0})

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | npt.ArrayLike, NN] = 10.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class HoppingInteraction(Interaction):
    """Hops of single organisms between neighbouring patches.

    Each organism moves to each neighbour at the rate `beta`.

    The patches are the entries of a variadic role, and every pair `(i, j)` of `links` gives a jump that moves one
    organism from the patch of entry `i` to the patch of entry `j` at the rate `beta n_i`.

    Args:
        label:
            The label of the interaction.

        patches:
            The paths of the patches, such as the members `patches[i]` of a lattice.

        beta:
            The rate at which an organism hops to one neighbouring patch.

        links:
            The ordered pairs of entries of `patches` between which organisms hop.
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        patches: tuple[Role, ...],
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        links: Sequence[tuple[int, int]] = (),
    ) -> None:
        super().__init__(label)
        self.patches = patches
        self.beta = beta
        self.links = links

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set one hop per ordered pair of neighbouring patches.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        patches = s.patches
        self.laws_ = [
            DynamicLaw(
                jumps={'jump': {'frequency': s.beta * patches[i].x, 'change': {patches[i].x: -1, patches[j].x: 1}}},
            )
            for i, j in self.links
        ]


class NeutralClusteringSystem(BaseSystem):
    """Organisms that divide, die, and hop between patches on a periodic lattice.

    They gather in clusters.

    Births balance deaths, so the mean number of organisms per patch stays `n` while its variance grows. Without hops it
    grows as `2 alpha n t`, so most patches empty while a few fill. Hops at the rate `beta` slow the growth to `t^(1/2)`
    in one dimension and `ln t` in two, so the clusters persist in low dimension although the mean density obeys a
    diffusion equation. The system has the numbers `patches.x` of organisms on the lattice `patches`, and their mean
    `mean` and variance `variance` over the patches.

    Args:
        shape:
            The number of patches of a ring, or the shape of a periodic lattice of patches.

        n:
            The initial number of organisms in every patch.

        alpha:
            The rate at which an organism divides, equal to the rate at which it dies.

        beta:
            The rate at which an organism hops to one neighbouring patch.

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
        - Bertin 2021
        - Houchmandzadeh 2002
        - Houchmandzadeh 2009
    """

    _topics = ('neutral theory', 'clustering', 'jump process', 'lattice', 'birth-death', 'diffusion')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 64,
        n: float = 10.0,
        alpha: float = 1.0,
        beta: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mean', group='patches', variable='x', kind='mean'),
            Observable('variance', group='patches', variable='x', kind='var'),
        ),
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
        self.n = n
        self.alpha = alpha
        self.beta = beta

    @staticmethod
    def _get_neighbor_pairs(shape: tuple[int, ...]) -> list[tuple[int, int]]:
        """Return the pairs of flat indices of every patch and its nearest neighbours.

        The lattice is periodic.
        """
        indices = np.arange(int(np.prod(shape))).reshape(shape)
        pairs: list[tuple[int, int]] = []
        for axis in range(len(shape)):
            for step in (1, -1):
                neighbours = np.roll(indices, -step, axis=axis)
                pairs.extend(zip(indices.ravel().tolist(), neighbours.ravel().tolist(), strict=True))
        return pairs

    def _build_system(self) -> System:
        """Return the system of organisms that divide."""
        lattice = (self.shape,) if isinstance(self.shape, int) else tuple(self.shape)
        patches = HabitatPatchElement('patches', x=np.full(lattice, float(self.n)), space=LatticeSpace(lattice))
        members = [f'patches[{index}]' for index in range(int(np.prod(lattice)))]
        interactions: list[BaseInteraction] = [
            NeutralBirthInteraction('division', target='patches', b0=0.0, b1=self.alpha),
            NeutralDeathInteraction('death', target='patches', d0=0.0, d1=self.alpha),
        ]
        if self.beta:
            interactions.append(
                HoppingInteraction(
                    'hopping',
                    patches=tuple(members),
                    links=self._get_neighbor_pairs(lattice),
                    beta=self.beta,
                ),
            )
        return System(
            self.label,
            elements=[patches],
            interactions=interactions,
            backend=NumbaBackend(),
        )


SYSTEM = 'neutral_clustering'
SITES, N, ALPHA, BETA = 128, 10.0, 1.0, 0.5

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    NeutralClusteringSystem(shape=SITES, n=N, alpha=ALPHA, beta=BETA)
    .set_params(backend=NumbaBackend())
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(241) * 0.25)
)

# %%
# Growth of the fluctuations
# --------------------------
# The covariances `G_k` of the numbers of patches `k` apart, less their Poisson part, obey the exact equations
# `dG_k/dt = 2 beta (G_(k-1) + G_(k+1) - 2 G_k) + 2 alpha n delta_k0`. Their solution gives the expected variance over
# the patches, which grows like `t^(1/2)` on the ring. The variance of the run should follow it, far below the growth
# `2 alpha n t` of patches without hops, which a run with `beta = 0` should follow.


def expected_variance(times):
    """Return the expected variance over the patches of the ring from the moment equations."""

    def derivative(t, covariance):
        rates = 2 * BETA * (np.roll(covariance, 1) + np.roll(covariance, -1) - 2 * covariance)
        rates[0] += 2 * ALPHA * N
        return rates

    initial = -N * (np.arange(SITES) == 0)
    covariance = solve_ivp(derivative, (0, times[-1]), initial, t_eval=times, rtol=1e-8).y
    covariance += N * (np.arange(SITES) == 0)[:, None]
    return covariance[0] - covariance.mean(axis=0)


times = trajectory.times
isolated = (
    NeutralClusteringSystem(shape=SITES, n=N, alpha=ALPHA, beta=0.0)
    .set_params(backend=NumbaBackend())
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(241) * 0.25)
    .get_values('variance')
)

fig, (growth, profile) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(times, trajectory.get_values('variance'), label='simulated, beta = 0.5')
growth.plot(times, expected_variance(times), color='black', label='moment equations, beta = 0.5')
growth.plot(times, isolated, label='simulated, beta = 0')
growth.plot(times, 2 * ALPHA * N * times, color='black', linestyle='--', label='2 alpha n t')
growth.set_xlabel('time')
growth.set_ylabel('variance over the patches')
growth.set_title('Hops slow the growth of the fluctuations')
growth.legend()
profile.bar(np.arange(SITES), trajectory.get_values('patches.x')[-1], width=1.0)
profile.axhline(N, color='black', linestyle='--', label='mean')
profile.set_xlabel('patch')
profile.set_ylabel('organisms')
profile.set_title(f'Clusters at t = {times[-1]:g}')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the variance over the patches grows as the exact moment
# equations say.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _expected_sample_variance(sites, alpha, beta, n, times):
    """Return the expected variance over the sites of a ring, from the exact moment equations of neutral clustering."""

    def derivative(t, covariance):
        rates = 2 * beta * (np.roll(covariance, 1) + np.roll(covariance, -1) - 2 * covariance)
        rates[0] += 2 * alpha * n
        return rates

    initial = np.zeros(sites)
    initial[0] = -n
    solution = solve_ivp(derivative, (0, times[-1]), initial, t_eval=times, rtol=1e-8).y
    covariance = solution + n * (np.arange(sites) == 0)[:, None]
    return covariance[0] - covariance.mean(axis=0)


check_system(NeutralClusteringSystem(shape=SITES, n=N, alpha=ALPHA, beta=BETA))

# Check that without hops the variance over 400 patches, averaged over six runs, grows as 2 alpha n t.
system = NeutralClusteringSystem(shape=400, n=10.0, alpha=1.0, beta=0.0)
runs = [
    system.set_params(backend=NumbaBackend()).set_params(random_state=seed).prepare().simulate(horizon=_horizon(10, 2))
    for seed in range(6)
]
times = runs[0].times
np.testing.assert_allclose(np.mean([run.get_values('mean')[-1] for run in runs]), 10.0, rtol=0.1, atol=0.0)
np.testing.assert_allclose(
    np.mean([run.get_values('variance') for run in runs], axis=0)[1:],
    2 * 10.0 * times[1:],
    rtol=0.2,
    atol=0.0,
)

# Check that hops on a ring give the variance of the exact moment equations, which grows below 2 alpha n t.
sites, until = 64, 20.0
system = NeutralClusteringSystem(shape=sites, n=10.0, alpha=1.0, beta=1.0)
variances = [
    system.set_params(backend=NumbaBackend())
    .set_params(random_state=seed)
    .prepare()
    .simulate(horizon=np.arange(0.0, until + 5.0 / 2, 5.0))
    .get_values('variance')
    for seed in range(32)
]
times = np.arange(0.0, until + 1, 5.0)
expected = _expected_sample_variance(sites, 1.0, 1.0, 10.0, times)
np.testing.assert_allclose(np.mean(variances, axis=0)[1:], expected[1:], rtol=0.25, atol=0.0)
assert expected[-1] < 0.5 * 2 * 10.0 * until
assert expected[-1] > 1.5 * expected[1]
