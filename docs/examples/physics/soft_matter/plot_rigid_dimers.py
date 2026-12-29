"""
# Rigid Brownian and active dimers

Two spheres joined by a rigid rod form a colloidal molecule. Its centre diffuses and its rod turns randomly, and when
the spheres swim, the molecule dances: it drifts along the mean of their directions and turns with their difference.
"""

# %%
# A hundred passive dimers with rods of unit length start at the origin. The default blueprint shows the centres and
# the rod angles.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, cos, oo, sin, sqrt, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period, Role, check_random_state

RIGID_DIMERS_SOLVER = SDESolver(dt=0.005)


class DimerElement(Element):
    """Dimers of two spheres joined by a rigid rod, described by the centre `c` and the angle `phi` of the rod.

    The spheres have the orientations `theta1` and `theta2`, along which active spheres swim, and which wrap around the
    circle.

    Args:
        label:
            The label of the dimers.

        c:
            The initial centre, one row per dimer or shared.

        phi:
            The initial angle of the rod, one per dimer or shared.

        theta1:
            The initial orientation of the first sphere, one per dimer or shared.

        theta2:
            The initial orientation of the second sphere, one per dimer or shared.

        n_members:
            The number of dimers, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        c: object = (0.0, 0.0),
        phi: object = 0.0,
        theta1: Annotated[object, Period(2 * math.pi)] = 0.0,
        theta2: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.c = c
        self.phi = phi
        self.theta1 = theta1
        self.theta2 = theta2


class RigidRodInteraction(Interaction):
    """Motion of two Brownian or active spheres joined by a rigid rod of length `L`.

    Each sphere diffuses with `D_t` and swims at the speed `v0` along its own orientation, `theta1` or `theta2`, which
    diffuse with `D_r`, and the rod keeps them at the distance `L`. Moving both spheres freely and then restoring
    their distance moves the centre `c` by the mean of their displacements and turns the rod by the part of their
    relative displacement across it, so in the limit of small steps `dc = v0 (n1 + n2) / 2 dt + sqrt(D_t) dW` and
    `dphi = v0 (n1 - n2) . e / L dt + 2 sqrt(D_t) / L dW`, with `e = (-sin phi, cos phi)` across the rod. It is a
    colloidal molecule, or a pair of swimming bacteria stuck together.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the dimers.

        L:
            The length of the rod.

        v0:
            The swimming speed of each sphere, 0 for Brownian spheres.

        D_t:
            The translational diffusion coefficient of each sphere.

        D_r:
            The rotational diffusion coefficient of the orientation of each sphere.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        L: Annotated[float, RealSet.open(0, oo)] = 1.0,
        v0: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        D_t: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        D_r: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.L = L
        self.v0 = v0
        self.D_t = D_t
        self.D_r = D_r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the motion of the centre, the turning of the rod, and the diffusion of the orientations.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        c, phi, theta1, theta2 = (
            s.get_value(f'{self.target}.c'),
            s.get_value(f'{self.target}.phi'),
            s.get_value(f'{self.target}.theta1'),
            s.get_value(f'{self.target}.theta2'),
        )
        first = vector(SR, [cos(theta1), sin(theta1)])
        second = vector(SR, [cos(theta2), sin(theta2)])
        across = vector(SR, [-sin(phi), cos(phi)])
        self.laws_ = [
            DynamicLaw(target=c, rate=s.get_value('v0') * (first + second) / 2),
            DynamicLaw(target=c, noise=sqrt(s.get_value('D_t'))),
            DynamicLaw(
                target=phi.diff(t),
                rate=s.get_value('v0') * (first - second).dot_product(across) / s.get_value('L'),
            ),
            DynamicLaw(target=phi, noise=2 * sqrt(s.get_value('D_t')) / s.get_value('L')),
            DynamicLaw(target=theta1, noise=sqrt(2 * s.get_value('D_r'))),
            DynamicLaw(target=theta2, noise=sqrt(2 * s.get_value('D_r'))),
        ]


class RigidDimersSystem(BaseSystem):
    """Colloidal molecules.

    Pairs of Brownian or active spheres are joined by rigid rods, free in the plane.

    Each sphere diffuses with `D_t`, and an active sphere also swims at the speed `v0` along its own orientation, which
    diffuses with `D_r`. The rod keeps the spheres at the distance `L`. Diffusing both spheres freely and then restoring
    their distance, the scheme of Problem 5.1 of Argun et al., gives in the limit of small steps a centre that diffuses
    with `D_t / 2` and a rod angle that diffuses with `2 D_t / L²`, so the rotational diffusion of the molecule falls as
    `L^-2` in this free-draining model. Active spheres, Problem 9.3, swim together along the mean of their orientations
    and turn the rod with the part of their difference across it, which raises the long-time diffusion of the centre to
    `D_t / 2 + v0² / (4 D_r)`. The dimers start at the origin with random rod angles and orientations. The system has
    the centres `dimers.c`, the rod angles `dimers.phi`, and the orientations `dimers.theta1` and `dimers.theta2`. The
    spheres sit at `c ± (L / 2) (cos phi, sin phi)`.

    Args:
        n_dimers:
            The number of dimers.

        L:
            The length of the rod.

        v0:
            The swimming speed of each sphere, 0 for Brownian spheres.

        D_t:
            The translational diffusion coefficient of each sphere.

        D_r:
            The rotational diffusion coefficient of the orientation of each sphere.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial angles and orientations.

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
        - Argun et al. 2021
    """

    _topics = ('brownian motion', 'sde', 'colloidal molecule', 'rotational diffusion', 'active matter')

    def __init__(
        self,
        *,
        n_dimers: int = 100,
        L: float = 1.0,
        v0: float = 0.0,
        D_t: float = 0.1,
        D_r: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = RIGID_DIMERS_SOLVER,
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
        self.n_dimers = n_dimers
        self.L = L
        self.v0 = v0
        self.D_t = D_t
        self.D_r = D_r

    def _build_system(self) -> System:
        """Return the system of pairs of Brownian or active spheres joined by rigid rods."""
        rng = check_random_state(self.random_state)
        angles = rng.uniform(0.0, 2 * np.pi, (3, self.n_dimers))
        dimers = DimerElement(
            'dimers',
            c=np.zeros((self.n_dimers, 2)),
            phi=angles[0],
            theta1=angles[1],
            theta2=angles[2],
            n_members=self.n_dimers,
        )
        rod = RigidRodInteraction('rod', target='dimers', L=self.L, v0=self.v0, D_t=self.D_t, D_r=self.D_r)
        return System(
            self.label,
            components=[dimers, rod],
            space=ContinuousSpace(n_dim=2),
        )


SYSTEM = 'rigid_dimers'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
simulation = RigidDimersSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# Rotational diffusion and active swimming
# ----------------------------------------
# The angular mean squared displacement of the rod should grow as `4 D_t t / L²`, so the rotational diffusion falls as
# `L^-2`, and active spheres should spread the centres much further than passive ones.

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
for length in (0.5, 1.0, 2.0):
    trajectory = RigidDimersSystem(L=length, random_state=0).prepare().simulate(horizon=np.arange(21) * 0.1)
    times = np.asarray(trajectory.times)
    angles = np.asarray(trajectory.get_values('dimers.phi'))
    left.plot(times, ((angles - angles[0]) ** 2).mean(axis=1), label=f'L = {length}')
    left.plot(times, 4 * 0.1 * times / length**2, '--', color='grey')
left.set_xlabel('time')
left.set_ylabel('angular mean squared displacement')
left.legend()
for v0 in (0.0, 1.0):
    run = RigidDimersSystem(v0=v0, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.1)
    centres = np.asarray(run.get_values('dimers.c'))
    right.plot(centres[-1, :, 0], centres[-1, :, 1], '.', label=f'v0 = {v0}')
right.set_aspect('equal')
right.set_title('Centres after 20 time units')
right.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the dimers diffuse as their free-draining limit.

check_system(RigidDimersSystem(random_state=0))

# Test the rod's rotational diffusion `2 D_t / L²` and the long-time diffusion `D_t / 2 + v0² / (4 D_r)`.
for v0, expected in [(0.0, 0.05), (2.0, 0.05 + 4.0 / 4)]:
    trajectory = RigidDimersSystem(n_dimers=400, v0=v0, random_state=0).prepare().simulate(horizon=20.0)
    times = np.asarray(trajectory.times)
    centres, angles = np.asarray(trajectory.get_values('dimers.c')), np.asarray(trajectory.get_values('dimers.phi'))
    diffusion = ((centres[-1] - centres[100]) ** 2).sum(axis=-1).mean() / (4 * (times[-1] - times[100]))
    np.testing.assert_allclose(diffusion, expected, rtol=0.2)
    if v0 == 0:
        np.testing.assert_allclose(((angles[10] - angles[0]) ** 2).mean() / (2 * times[10]), 2 * 0.1 / 1.0, rtol=0.15)
    assert math.isfinite(diffusion)
