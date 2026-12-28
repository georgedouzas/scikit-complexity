"""
# Active polymers

A chain of beads is bonded by springs, and every bead swims along its own orientation. The chain wriggles, swells
beyond the size of a passive chain, and its centre of mass wanders like a slow active particle.
"""

# %%
# A chain of twenty beads swims at `v0 = 1` with the bond stiffness `k = 10`. The default blueprint shows the bead
# coordinates.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, oo, sin, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period, Role, check_random_state

ACTIVE_POLYMER_SOLVER = SDESolver(dt=0.005)


class ActiveBeadElement(Element):
    """Beads of a chain with the coordinates `x` and `y` and the orientations `theta`.

    Args:
        label:
            The label of the chain.

        x:
            The initial first coordinates, one per bead or shared.

        y:
            The initial second coordinates, one per bead or shared.

        theta:
            The initial orientations, one per bead or shared.

        space:
            The lattice of the beads along the chain, or `None` for one bead.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        y: object = 0.0,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.y = y
        self.theta = theta


class ActiveRouseInteraction(Interaction):
    """Rouse chain of active Brownian beads.

    The bead at `(x, y)` swims at the speed `v0` along its orientation `theta`, which diffuses with `D_r`, its position
    diffuses with `D_t`, and harmonic springs of stiffness `k` and zero rest length pull it towards its neighbours
    along the chain, `k (r_{i+1} + r_{i-1} - 2 r_i)`. The beads at the ends have one neighbour. It is a chain of
    self-propelled colloids, a filament driven by molecular motors, or a worm.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the chain, with the coordinates `x` and `y` and the orientations `theta`.

        v0:
            The self-propulsion speed.

        k:
            The stiffness of the bonds.

        D_t:
            The translational diffusion coefficient.

        D_r:
            The rotational diffusion coefficient.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        v0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        D_t: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        D_r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.v0 = v0
        self.k = k
        self.D_t = D_t
        self.D_r = D_r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propulsion, the bonds, and the noises of the beads of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, y, theta = (
            s.get_value(f'{self.target}.x'),
            s.get_value(f'{self.target}.y'),
            s.get_value(f'{self.target}.theta'),
        )
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=s.get_value('v0') * cos(theta) + s.get_value('k') * laplacian(x)),
            DynamicLaw(target=y.diff(t), rate=s.get_value('v0') * sin(theta) + s.get_value('k') * laplacian(y)),
            DynamicLaw(target=x, noise=sqrt(2 * s.get_value('D_t'))),
            DynamicLaw(target=y, noise=sqrt(2 * s.get_value('D_t'))),
            DynamicLaw(target=theta, noise=sqrt(2 * s.get_value('D_r'))),
        ]


class ActivePolymerSystem(BaseSystem):
    """An active polymer, a Rouse chain of active Brownian beads.

    Each bead swims along its own orientation.

    Bead `i` follows `r_i' = v0 n_i + k (r_{i+1} + r_{i-1} - 2 r_i) + sqrt(2 D_t) xi_i`, with its orientation `n_i =
    (cos theta_i, sin theta_i)` diffusing with `D_r`, and the end beads bonded to one neighbour. The bonds cancel in the
    motion of the centre of mass, whose mean squared displacement is `(4 D_t t + 2 v0² (D_r t - 1 + exp(-D_r t)) / D_r²)
    / N`, that of an active Brownian particle divided by `N`. The activity swells the chain: a passive chain has the
    mean squared end-to-end distance `2 D_t (N - 1) / k` in the plane, and self-propulsion of persistence time `1 / D_r`
    adds to the bond fluctuations and stretches it further. The beads start on a straight line with unit spacing and
    random orientations. The system has the coordinates `chain.x` and `chain.y` and the orientations `chain.theta` of
    the beads.

    Args:
        n_beads:
            The number of beads.

        v0:
            The self-propulsion speed of every bead.

        k:
            The stiffness of the bonds.

        D_t:
            The translational diffusion coefficient.

        D_r:
            The rotational diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial orientations.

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
        - Winkler and Gompper 2020
        - Osmanović and Rabin 2017
        - Eisenstecken et al. 2016
    """

    _topics = ('active matter', 'sde', 'polymer', 'self-propulsion', 'rouse chain')

    def __init__(
        self,
        *,
        n_beads: int = 20,
        v0: float = 1.0,
        k: float = 10.0,
        D_t: float = 0.1,
        D_r: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ACTIVE_POLYMER_SOLVER,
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
        self.n_beads = n_beads
        self.v0 = v0
        self.k = k
        self.D_t = D_t
        self.D_r = D_r

    def _build_system(self) -> System:
        """Return the system of an active polymer, a Rouse chain of active Brownian beads."""
        angles = check_random_state(self.random_state).uniform(0.0, 2 * np.pi, self.n_beads)
        chain = ActiveBeadElement(
            'chain',
            x=np.arange(self.n_beads, dtype=float),
            y=np.zeros(self.n_beads),
            theta=angles,
            space=LatticeSpace(self.n_beads, boundary='reflecting'),
        )
        rouse = ActiveRouseInteraction('rouse', target='chain', v0=self.v0, k=self.k, D_t=self.D_t, D_r=self.D_r)
        return System(
            self.label,
            components=[chain, rouse],
        )


SYSTEM = 'active_polymer'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = ActivePolymerSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(101) * 0.5)

# %%
# Swelling with activity
# ----------------------
# Snapshots of a passive and an active chain after 50 time units, and the mean squared end-to-end distance against
# the swimming speed, which should start at the Rouse value `2 D_t (N - 1) / k`, dashed, and grow with the speed.

speeds = [0.0, 0.5, 1.0, 1.5, 2.0]
sizes = []
fig, (shapes, swelling) = plt.subplots(1, 2, figsize=(10, 4))
for v0 in speeds:
    trajectory = ActivePolymerSystem(v0=v0, random_state=1).prepare().simulate(horizon=np.arange(401) * 0.5)
    x, y = np.asarray(trajectory.get_values('chain.x')), np.asarray(trajectory.get_values('chain.y'))
    sizes.append(np.mean(((x[:, -1] - x[:, 0]) ** 2 + (y[:, -1] - y[:, 0]) ** 2)[40:]))
    if v0 in (0.0, 2.0):
        shapes.plot(x[-1] - x[-1].mean(), y[-1] - y[-1].mean(), 'o-', markersize=3, label=f'v0 = {v0}')
shapes.set_aspect('equal')
shapes.legend()
shapes.set_title('Chains after 200 time units')
swelling.plot(speeds, sizes, 'o-')
swelling.axhline(2 * 0.1 * 19 / 10, color='black', linestyle='--')
swelling.set_xlabel('swimming speed v0')
swelling.set_ylabel('mean squared end-to-end distance')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The centre of mass moves as an active particle of 20 times
# less noise, passive or active, within 30 percent. A passive chain has the Rouse size `2 D_t (N - 1) / k`, and
# self-propulsion swells it more than twice.


def _chain(v0):
    """Return the coordinates of the beads of a run of an active polymer, with frames every half time unit."""
    run = ActivePolymerSystem(v0=v0, random_state=0).prepare().simulate(horizon=np.arange(1201) * 0.5)
    return np.asarray(run.get_values('chain.x')), np.asarray(run.get_values('chain.y'))


check_system(ActivePolymerSystem(random_state=0))
sizes = []
for v0 in (0.0, 1.0):
    x, y = _chain(v0)
    centre_x, centre_y = x.mean(axis=1), y.mean(axis=1)
    lag, interval = 10, 5.0
    measured = np.mean((centre_x[lag:] - centre_x[:-lag]) ** 2 + (centre_y[lag:] - centre_y[:-lag]) ** 2)
    expected = (4 * 0.1 * interval + 2 * v0**2 * (interval - 1 + math.exp(-interval))) / 20
    assert math.isclose(measured, expected, rel_tol=0.3), v0
    sizes.append(np.mean(((x[:, -1] - x[:, 0]) ** 2 + (y[:, -1] - y[:, 0]) ** 2)[40:]))
assert math.isclose(sizes[0], 2 * 0.1 * 19 / 10, rel_tol=0.3)
assert sizes[1] > 2 * sizes[0]
