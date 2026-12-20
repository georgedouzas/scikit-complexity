"""
# Dry active nematics

A dense layer of elongated, self-driven objects on a substrate aligns its axes without any fluid. An active current
along the divergence of the alignment tensor moves the density where the axes bend, which no free energy gives. The
image shows the density at the end of the run.
"""

# %%
# The example builds `DryActiveNematicsSystem` on a periodic square of 64 sites, above the critical density, where the
# isotropic state loses stability. The catalog defaults integrate it with RK4 on the Numba backend.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, identity_matrix, matrix, oo, var
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.nematics import LandauDeGennesEnergyInteraction
from skcomplex.core.analysis import alignment
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import (
    divergence,
    gradient,
    laplacian,
    symmetric_part,
    tensor_divergence,
    vector_gradient,
)
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend, NumbaBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, Tensor, check_random_state

DRY_ACTIVE_NEMATICS_SOLVER = RungeKuttaSolver(dt=0.02)


class NematicDensitySiteElement(Element):
    """Sites of a dry active nematic, with a density and a symmetric traceless alignment tensor.

    Args:
        label:
            The label of the site or the field.

        rho:
            The initial density, or one density per site.

        Q:
            The initial alignment tensor, its independent components `Q_xx` and `Q_xy`, or one tensor per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: object = 1.0,
        Q: Annotated[object, Tensor('traceless')] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.Q = Q


class CurvatureAlignmentInteraction(Interaction):
    """Growth of an alignment tensor with the traceless curvature of a density.

    The rate of the tensor is `beta (partial_i partial_j rho - delta_ij laplacian(rho) / 2)`, so rods align along the
    ridges of the density. It is the coupling of the order of a dry active nematic, of a bacterial colony, or of a
    layer of cells to the variations of their density.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the field, whose values are the density `rho` and the tensor `Q`.

        beta:
            The coupling of the tensor to the curvature of the density.
    """

    def __init__(self, label: str, *, target: Role, beta: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the tensor from the curvature of the density.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        field = context.target
        curvature = symmetric_part(vector_gradient(gradient(field.rho)))
        traceless = curvature - curvature.trace() / 2 * identity_matrix(SR, 2)
        self.laws_ = [RateLaw(field.Q, context.beta * traceless)]


class ActiveCurrentInteraction(Interaction):
    """Conserved current of a density, by diffusion and along the divergence of an alignment tensor.

    The density follows `rho_t = -div(J)` with `J = -D grad(rho) - current div(Q)`. The current along `div(Q)` is the
    active current of a nematic, which no free energy gives, as bacteria or cells move along the bend of their order.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the field, whose values are the density `rho` and the tensor `Q`.

        D:
            The diffusion coefficient of the density.

        current:
            The coefficient of the active current along `div(Q)`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        current: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D
        self.current = current

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the density, the divergence of its current.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        field = context.target
        active = tensor_divergence(field.Q)
        flux = [-self.D * item - self.current * other for item, other in zip(gradient(field.rho), active, strict=True)]
        self.laws_ = [RateLaw(field.rho, -divergence(flux))]


class DryActiveNematicsSystem(BaseSystem):
    """A dry active nematic.

    A conserved density is coupled to a symmetric traceless alignment tensor.

    On a periodic lattice the density and the tensor follow Section II.2 of Marchetti et al.,

        rho_t = -div(J),    J = -D grad(rho) - current div(Q),
        Q_t = H / gamma + beta (partial_i partial_j rho - delta_ij laplacian(rho) / 2),

    with the molecular field `H` of the Landau-de Gennes energy, whose coefficient `a (1 - rho / rho_c)` turns negative
    above the critical density `rho_c`. The current along `div(Q)` is the active current, which no free energy gives.
    The system has the fields `nematic.rho` and `nematic.Q`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        density:
            The mean density, which the dynamics conserve.

        critical_density:
            The density at which the isotropic state loses stability.

        a:
            The scale of the coefficient of `tr(Q^2) / 2` of the energy.

        c:
            The coefficient of `tr(Q^2)^2 / 4` of the energy.

        K:
            The elastic constant.

        gamma:
            The rotational viscosity.

        D:
            The diffusion coefficient of the density.

        current:
            The coefficient of the active current along `div(Q)`.

        beta:
            The coupling of the tensor to the curvature of the density.

        perturbation:
            The standard deviation of the initial noise of the density and the tensor.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial noise.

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
            The solver of the problem: `'auto'` for RK4 with the step 0.02, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for Numba, the name of a backend, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Marchetti et al. 2013
        - arXiv:1207.2929
    """

    _topics = ('field', 'active matter', 'nematic', 'tensor', 'liquid crystal', 'giant number fluctuations', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        density: float = 1.5,
        critical_density: float = 1.0,
        a: float = 1.0,
        c: float = 2.0,
        K: float = 1.0,
        gamma: float = 1.0,
        D: float = 0.5,
        current: float = 0.5,
        beta: float = 0.5,
        perturbation: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DRY_ACTIVE_NEMATICS_SOLVER,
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
        self.critical_density = critical_density
        self.a = a
        self.c = c
        self.K = K
        self.gamma = gamma
        self.D = D
        self.current = current
        self.beta = beta
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the noisy density and tensor with their alignment, energy, and current."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        sites = int(np.prod(shape))
        rho = self.density + self.perturbation * rng.standard_normal(sites)
        Q = self.perturbation * rng.standard_normal((sites, 2))
        nematic = NematicDensitySiteElement('nematic', rho=rho, Q=Q, space=LatticeSpace(shape))
        critical = self.critical_density
        interactions = [
            CurvatureAlignmentInteraction('alignment', target='nematic', beta=self.beta),
            LandauDeGennesEnergyInteraction(
                'energy',
                target='nematic',
                a=self.a,
                c=self.c,
                K=self.K,
                gamma=self.gamma,
                quadratic=lambda s: s.a * (1 - s.target.rho / critical),
            ),
            ActiveCurrentInteraction('transport', target='nematic', D=self.D, current=self.current),
        ]
        return System(
            self.label,
            elements=[nematic],
            interactions=interactions,
            backend=NumbaBackend(),
        )


SYSTEM = 'dry_active_nematics'

system = DryActiveNematicsSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(21) * 5, observers=[observer])

# %%
# Order and conservation
# ----------------------
# The scalar order should rise from the small initial noise to a nonzero value, and the total density should stay at its
# initial value to rounding, since the current is a divergence.

tensors = alignment(trajectory.get_lattice('nematic.Q'), kind='principal-axis')
density = trajectory.get_lattice('nematic.rho')

fig, (order, total) = plt.subplots(1, 2, figsize=(10, 4))
order.plot(trajectory.times, tensors.order.mean(axis=(1, 2)))
order.set_xlabel('time')
order.set_ylabel('mean scalar order')
total.plot(trajectory.times, density.sum(axis=(1, 2)) - density[0].sum())
total.set_xlabel('time')
total.set_ylabel('change of the total density')
fig.tight_layout()
assert np.abs(density.sum(axis=(1, 2)) - density[0].sum()).max() < 1e-9 * density[0].sum()


# %%
# Checks
# ------
# The system works as every system of the library must. The molecular field is the negative derivative of the
# Landau-de Gennes energy, `-a Q - c tr(Q^2) Q + K laplacian(Q)`, which on a uniaxial tensor is `-(2 c q^2 + a) q`, and
# the total density of the nematic stays constant within 1e-10 over 100 time units while it orders.

check_system(DryActiveNematicsSystem(random_state=0))
q, r, a, c, k = var('q, r, a, c, k')
tensor = matrix(SR, [[q, r], [r, -q]])
field = LandauDeGennesEnergyInteraction._get_molecular_field(tensor, a, c, k)
expected = -a * q - c * (tensor * tensor).trace() * q + k * laplacian(q)
assert bool((field[0, 0] - expected).expand() == 0)
assert bool(field[1, 0] == field[0, 1])
assert bool((field[0, 0] + field[1, 1]).expand() == 0)
uniaxial = LandauDeGennesEnergyInteraction._get_molecular_field(matrix(SR, [[q, 0], [0, -q]]), a, c, 0)[0, 0]
assert bool(uniaxial == -(2 * c * q**2 + a) * q)
run = DryActiveNematicsSystem(shape=(32, 32), random_state=0).prepare().simulate(horizon=np.arange(0.0, 101.0, 20.0))
totals = np.asarray(run.get_values('nematic.rho')).sum(axis=1)
assert np.max(np.abs(totals - totals[0])) < 1e-10 * totals[0]
assert np.abs(np.asarray(run.get_values('nematic.Q'))).max() > 0.1
