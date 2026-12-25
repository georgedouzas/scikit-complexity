"""
# Lévy flight

The walkers jump at every step in a random direction by lengths with no variance. Most jumps are short, but rare jumps
are huge, so the cloud has a dense core and walkers scattered far away by single long jumps.
"""

# %%
# The example builds `LevyFlightSystem` with 500 walkers in the plane, whose jump lengths have the tail
# `l^(-2.2)`, and iterates it for 200 steps. Every step draws the jump lengths from SciPy's Pareto distribution and the
# directions from normal draws. The observer saves every frame with the default blueprint, whose primary view shows
# the walkers.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, oo, sqrt, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import draw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class LevyFlierElement(Element):
    """Walkers at the positions `x` that jump at every step.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one row per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    def __init__(self, label: str, *, x: object = (0.0, 0.0), n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class LevyJumpInteraction(Interaction):
    """Jumps at every step in a random direction, with lengths of the power-law tail `l^(-1 - mu)`.

    The length of a jump is `l0 r^(-1 / mu)` for `r` uniform, and its direction is uniform. It is an albatross that
    forages, a photon in a hot gas, or a bank note passed between towns.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        mu:
            The tail exponent of the jump lengths, below 2 for jumps of infinite variance.

        l0:
            The shortest jump length.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: Annotated[float, RealSet.open(0, oo)] = 1.2,
        l0: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.l0 = l0

    def _get_direction(self, size: int) -> list[Expression]:
        """Return a unit vector of uniformly random direction, drawn from standard normal components."""
        components = [draw(f'direction{index}', 'norm') for index in range(size)]
        length = sqrt(sum(component**2 for component in components))
        return [component / length for component in components]

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the position after a jump in a random direction.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        length = draw('length', 'pareto', b=context.mu, scale=context.l0)
        steps = self._get_direction(len(list(x)))
        self.laws_ = [
            DynamicLaw(
                target=x,
                update=vector(SR, [item + length * step for item, step in zip(x, steps, strict=True)]),
            ),
        ]


class LevyFlightSystem(BaseSystem):
    """The Lévy flight.

    The walk jumps in random directions by lengths with the tail `l^(-1 - mu)`.

    For `mu < 2` the jump lengths have no variance, so the walk is dominated by its longest jumps and the typical
    distance travelled after `n` steps grows as `n^(1 / mu)`, faster than the `n^(1/2)` of a random walk. The system has
    the positions `walkers.x`.

    Args:
        n_walkers:
            The number of independent walkers.

        mu:
            The tail exponent of the jump lengths.

        l0:
            The shortest jump length.

        n_dim:
            The number of dimensions.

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
        - Shlesinger, Zaslavsky, and Frisch 1995
    """

    _draws = True

    _topics = ('anomalous diffusion', 'superdiffusion', 'random walk', 'stochastic map')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        mu: float = 1.2,
        l0: float = 1.0,
        n_dim: int = 2,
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
        self.n_walkers = n_walkers
        self.mu = mu
        self.l0 = l0
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return the system of walkers that jump with power-law lengths in random directions."""
        walkers = LevyFlierElement('walkers', x=np.zeros((self.n_walkers, self.n_dim)), n_members=self.n_walkers)
        return System(
            self.label,
            elements=[walkers],
            interactions=[LevyJumpInteraction('flights', target='walkers', mu=self.mu, l0=self.l0)],
            space=ContinuousSpace(n_dim=self.n_dim),
        )


SYSTEM = 'levy_flight'

system = LevyFlightSystem(n_walkers=500, mu=1.2, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Superdiffusive spreading
# ------------------------
# A sum of `n` jumps with the tail `l^(-1 - mu)` and `mu < 2` grows as `n^(1 / mu)`, by the generalized central limit
# theorem. The median distance from the origin should follow the dashed line of slope `1 / mu = 0.83`, above the slope
# 1/2 of a random walk. The distribution of the jump lengths should follow the power law `l^(-1 - mu)`.

steps = trajectory.times[1:]
positions = trajectory.get_values('walkers.x')
distance = np.median(np.linalg.norm(positions[1:], axis=-1), axis=1)
slope = np.polyfit(np.log(steps), np.log(distance), 1)[0]
lengths = np.linalg.norm(np.diff(positions, axis=0), axis=-1).ravel()
edges = np.logspace(0, np.log10(lengths.max()), 30)
density, _ = np.histogram(lengths, bins=edges, density=True)
centers = np.sqrt(edges[1:] * edges[:-1])
fig, (spreading, tail) = plt.subplots(1, 2, figsize=(10, 4))
spreading.loglog(steps, distance, label=f'trajectory, slope {slope:.2f}')
spreading.loglog(steps, distance[-1] * (steps / steps[-1]) ** (1 / 1.2), '--', color='black', label='slope 1 / mu')
spreading.loglog(steps, distance[-1] * (steps / steps[-1]) ** 0.5, ':', color='gray', label='random walk, slope 1/2')
spreading.set_xlabel('step n')
spreading.set_ylabel('median distance from the origin')
spreading.set_title('Superdiffusion, |x| ~ n^(1 / mu)')
spreading.legend()
tail.loglog(centers[density > 0], density[density > 0], 'o', label='jump lengths')
tail.loglog(centers, 1.2 * centers ** (-2.2), '--', color='black', label='mu l^(-1 - mu)')
tail.set_xlabel('jump length l')
tail.set_ylabel('probability density')
tail.set_title('Power-law jump lengths')
tail.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the median distance grows as `n^(1 / mu)`.

check_system(LevyFlightSystem(n_walkers=500, mu=1.2, random_state=0))

# Check that the median distance of 2000 walkers with mu = 1.2 grows as n^(1 / mu).
trajectory = LevyFlightSystem(n_walkers=2000, mu=1.2, random_state=0).prepare().simulate(horizon=np.arange(201))
distance = np.median(np.linalg.norm(trajectory.get_values('walkers.x')[10:], axis=-1), axis=1)
slope = np.polyfit(np.log(trajectory.times[10:]), np.log(distance), 1)[0]
np.testing.assert_allclose(slope, 1 / 1.2, rtol=0, atol=0.05)
