"""
# Toner-Tu flock

The Toner-Tu equations describe a polar flock as a fluid: a density field carried by a velocity field that grows
spontaneously where the density exceeds a critical value, saturates at a fixed speed, and aligns with its
neighbours by viscosity and self-advection. Started from a disordered velocity field, patches of aligned motion grow
and merge until the whole fluid moves in one direction, while the density gathers into large, smooth patches. The view
shows the density of a 64 x 64 periodic lattice.
"""

# %%
# The example builds `TonerTuSystem` with mean density `rho0 = 1` above the critical density
# `rho_c = 0.5`. The Euler-Maruyama stepper takes steps of 0.02 and the observer saves every frame of 0.25 with the
# default blueprint, whose primary view is the image of the density.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import advection, divergence, gradient, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

TONER_TU_SOLVER = SDESolver(dt=0.02)


class PolarFluidElement(Element):
    """Sites of a polar active fluid with the density `rho` and the velocity `(vx, vy)`.

    Args:
        label:
            The label of the fluid.

        rho:
            The initial density, one per site or shared.

        vx:
            The initial velocity along the first axis, one per site or shared.

        vy:
            The initial velocity along the second axis, one per site or shared.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: object = 1.0,
        vx: object = 0.0,
        vy: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.vx = vx
        self.vy = vy


class TonerTuInteraction(Interaction):
    """Toner-Tu hydrodynamics of a polar active fluid.

    The density is conserved, `drho/dt + div(rho v) = 0`, and the velocity follows
    `dv/dt + lam (v . grad) v = a (rho - rho_c) v - beta |v|^2 v - sigma grad(rho) + D laplacian(v)` with additive
    noise of intensity `noise`. Above the critical density the fluid moves with the speed
    `sqrt(a (rho - rho_c) / beta)`. It is a flock of birds, a school of fish, or a swarm of bacteria seen from afar.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the fluid, with the density `rho` and the velocity `(vx, vy)`.

        a:
            The rate of the ordering instability per unit density.

        rho_c:
            The critical density of the ordering transition.

        beta:
            The saturation of the speed.

        lam:
            The strength of the self-advection.

        sigma:
            The pressure per unit density.

        D:
            The viscosity of the velocity.

        noise:
            The intensity of the velocity noise.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        rho_c: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        beta: Annotated[float, RealSet.open(0, oo)] = 1.0,
        lam: float = 1.0,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.rho_c = rho_c
        self.beta = beta
        self.lam = lam
        self.sigma = sigma
        self.D = D
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the continuity equation and a Toner-Tu equation per velocity component of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        rho, vx, vy = (
            s.get_value(f'{self.target}.rho'),
            s.get_value(f'{self.target}.vx'),
            s.get_value(f'{self.target}.vy'),
        )
        velocity = [vx, vy]
        pressure = gradient(s.get_value('sigma') * rho, 2)
        speed_squared = vx**2 + vy**2
        laws: list[DynamicLaw] = [
            DynamicLaw(target=rho.diff(s.get_value('time')), rate=-divergence([rho * vx, rho * vy])),
        ]
        for axis, component in enumerate(velocity):
            transport = advection(component, [s.get_value('lam') * item for item in velocity])
            growth = (s.get_value('a') * (rho - s.get_value('rho_c')) - s.get_value('beta') * speed_squared) * component
            laws += [
                DynamicLaw(
                    target=component.diff(s.get_value('time')),
                    rate=-transport + growth - pressure[axis] + s.get_value('D') * laplacian(component),
                ),
                DynamicLaw(target=component, noise=sqrt(2 * s.get_value('noise'))),
            ]
        self.laws_ = laws


class TonerTuSystem(BaseSystem):
    """The Toner-Tu hydrodynamics of a polar flock on a periodic lattice.

    The flock starts from a disordered velocity field.

    Above the critical density the velocity grows and aligns until the whole fluid moves together with the speed `sqrt(a
    (rho0 - rho_c) / beta)`. The system has the fields `flock.rho`, `flock.vx`, and `flock.vy`.

    Args:
        shape:
            The number of sites along each axis.

        rho0:
            The mean density.

        rho_c:
            The critical density of the ordering transition.

        a:
            The rate of the ordering instability per unit density.

        beta:
            The saturation of the speed.

        lam:
            The strength of the self-advection.

        sigma:
            The pressure per unit density.

        D:
            The viscosity of the velocity.

        spacing:
            The distance between sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial velocities.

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
        - Toner and Tu 1995
        - Marchetti et al. 2013
    """

    _topics = ('field', 'flocking', 'hydrodynamics', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
        rho0: float = 1.0,
        rho_c: float = 0.5,
        a: float = 1.0,
        beta: float = 1.0,
        lam: float = 1.0,
        sigma: float = 0.5,
        D: float = 0.5,
        spacing: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TONER_TU_SOLVER,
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
        self.rho0 = rho0
        self.rho_c = rho_c
        self.a = a
        self.beta = beta
        self.lam = lam
        self.sigma = sigma
        self.D = D
        self.spacing = spacing

    def _build_system(self) -> System:
        """Return the system of the Toner-Tu hydrodynamics of a polar flock on a periodic lattice."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        flock = PolarFluidElement(
            'flock',
            rho=np.full(shape, self.rho0).ravel(),
            vx=rng.normal(0.0, 0.1, shape).ravel(),
            vy=(rng.normal(0.0, 0.1, shape) + 0.05).ravel(),
            space=LatticeSpace(shape, spacing=self.spacing),
        )
        flow = TonerTuInteraction(
            'flow',
            target='flock',
            a=self.a,
            rho_c=self.rho_c,
            beta=self.beta,
            lam=self.lam,
            sigma=self.sigma,
            D=self.D,
        )
        return System(self.label, components=[flock, flow])


SYSTEM = 'toner_tu'

system = TonerTuSystem(shape=(64, 64), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.02)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(121) * 0.25)

# %%
# The flocking transition
# -----------------------
# A uniform flock moves with the speed `sqrt(a (rho0 - rho_c) / beta)` above the critical density and is at rest
# below it. The mean velocity of the whole lattice, which is zero in a disordered field, should after a long run
# follow this curve against the mean density on a 16 x 16 lattice, with a polar order close to one above `rho_c`.

densities = np.linspace(0.2, 2.0, 10)
speeds = []
for density in densities:
    system_d = TonerTuSystem(shape=(16, 16), rho0=density, random_state=1)
    run = system_d.set_params(solver=solver).prepare().simulate(horizon=np.arange(61.0))
    velocity = np.stack([run.get_values('flock.vx')[-10:], run.get_values('flock.vy')[-10:]], axis=-1)
    speeds.append(np.linalg.norm(velocity.mean(axis=1), axis=-1).mean())
grid = np.linspace(0.2, 2.0, 300)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(densities, speeds, 'o', label='speed of the mean velocity, simulation')
ax.plot(grid, np.sqrt(np.clip(grid - 0.5, 0, None)), color='black', label='sqrt(a (rho0 - rho_c) / beta)')
ax.axvline(0.5, color='gray', linestyle='--', label='rho_c')
ax.set_xlabel('mean density rho0')
ax.set_ylabel('flock speed')
ax.set_title('The fluid flocks above the critical density')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the polar fluid conserves its mass and moves together at
# the mean-field speed `sqrt(a (rho0 - rho_c) / beta)` within 2 percent.

check_system(TonerTuSystem(shape=(64, 64), random_state=0).set_params(solver=solver))
run = TonerTuSystem(shape=(16, 16), solver=SDESolver(dt=0.02), random_state=0).prepare().simulate(np.arange(31.0))
vx, vy, rho = run.get_values('flock.vx')[-1], run.get_values('flock.vy')[-1], run.get_values('flock.rho')
assert math.isclose(rho[-1].sum(), rho[0].sum(), rel_tol=1e-6)
assert math.isclose(np.hypot(vx.mean(), vy.mean()), np.sqrt(0.5), rel_tol=0.02)
