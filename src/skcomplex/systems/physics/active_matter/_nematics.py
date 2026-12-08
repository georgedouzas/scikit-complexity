"""Active liquid crystals.

The module covers a dry active nematic and active nematic and polar gels.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, identity_matrix, oo, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet
from sage.structure.element import Matrix

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import (
    advection,
    antisymmetric_part,
    divergence,
    gradient,
    inverse_helmholtz,
    laplacian,
    leray_projection,
    symmetric_part,
    tensor_divergence,
    vector_gradient,
)
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend, NumbaBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.errors import TensorShapeError, ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, Tensor, check_random_state
from ...general.gradients import GradientInteraction

GEL_ORDERS = ('nematic', 'polar')
NEMATIC_BOX = 10.0
NEMATIC_CRITICAL_DENSITY = 3 * np.pi / 2
NEMATIC_DENSITY = 2 * NEMATIC_CRITICAL_DENSITY
NEMATIC_ACTIVITY = 3.0
NEMATIC_XI = 0.1
NEMATIC_STEP = 5e-4
POLAR_STEP = 0.05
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

    Examples:
        >>> from skcomplex.systems.physics.active_matter import NematicDensitySiteElement
        >>> NematicDensitySiteElement('site', rho=2.0).rho
        2.0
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

    Examples:
        >>> from skcomplex.systems.physics.active_matter import CurvatureAlignmentInteraction
        >>> CurvatureAlignmentInteraction('alignment', target='nematic', beta=0.25).beta
        0.25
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

    Examples:
        >>> from skcomplex.systems.physics.active_matter import ActiveCurrentInteraction
        >>> ActiveCurrentInteraction('transport', target='nematic', D=0.1).D
        0.1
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


class PolarGelSiteElement(Element):
    """Sites of an active polar gel, with a polarisation.

    The constants of the gel are parameters of `PolarGelFlowInteraction`.

    Args:
        label:
            The label of the site or the field.

        p:
            The initial polarisation, or one polarisation per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import PolarGelSiteElement
        >>> PolarGelSiteElement('site', p=(1.0, 0.0)).p
        (1.0, 0.0)
    """

    def __init__(self, label: str, *, p: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.p = p


class PolarGelFlowInteraction(Interaction):
    """Transport and relaxation of the polarisation of an active polar gel in the Stokes flow of its stresses.

    The polarisation follows `p_t = -C(p, u, xi) + h / gamma`, with the corotational transport `C` of Beris and
    Edwards and the molecular field `h = -a p - c |p|^2 p + K laplacian(p)`. The velocity solves
    `eta laplacian(u) - grad(P) + div(sigma) = 0`, `div(u) = 0`, with the stress
    `sigma = -xi (p h + h p) / 2 + (p h - h p) / 2 - zeta p p`, as in Kruse et al. It is the flow of the actin cortex
    of a cell, of a layer of motile bacteria, or of a film of microtubules and motors.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the gel, whose value is the polarisation `p`.

        a:
            The coefficient of `|p|^2 / 2` of the energy, negative in the polar phase.

        c:
            The coefficient of `|p|^4 / 4` of the energy.

        K:
            The elastic constant.

        xi:
            The flow-alignment parameter.

        gamma:
            The rotational viscosity.

        eta:
            The viscosity of the flow.

        zeta:
            The activity.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import PolarGelFlowInteraction
        >>> PolarGelFlowInteraction('flow', target='gel').zeta
        -0.5
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = -1.0,
        c: Annotated[float, RealSet.open(0, oo)] = 1.0,
        K: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        xi: float = 0.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        eta: Annotated[float, RealSet.open(0, oo)] = 1.0,
        zeta: float = -0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.c = c
        self.K = K
        self.xi = xi
        self.gamma = gamma
        self.eta = eta
        self.zeta = zeta

    @staticmethod
    def _get_molecular_field(p: FreeModuleElement, flow: SimpleNamespace) -> FreeModuleElement:
        """Return the molecular field of the polarisation `p` at a site, with the constants of the flow."""
        return -flow.a * p - flow.c * p.dot_product(p) * p + flow.K * p.apply_map(laplacian)

    @staticmethod
    def _get_velocity(p: FreeModuleElement, flow: SimpleNamespace) -> FreeModuleElement:
        """Return the velocity of the Stokes flow of the elastic and active stresses at a site."""
        field = PolarGelFlowInteraction._get_molecular_field(p, flow)
        outer = p.outer_product(field)
        stress = -flow.xi * (outer + outer.transpose()) / 2 + (outer - outer.transpose()) / 2
        stress -= flow.zeta * p.outer_product(p)
        force = tensor_divergence(stress)
        return leray_projection(force.apply_map(lambda item: inverse_helmholtz(-item / flow.eta)))

    @staticmethod
    def _check_matrix(utility: str, value: object) -> Matrix:
        """Return a square matrix, or raise an error that names the utility and the value."""
        if not isinstance(value, Matrix) or not value.is_square():
            error_msg = f'{utility} needs a square matrix, but got {value}, which has another shape.'
            raise TensorShapeError(error_msg)
        return value

    @staticmethod
    def _check_vector(utility: str, value: object) -> FreeModuleElement:
        """Return a vector, or a sequence as a vector.

        Any other value raises an error that names the utility and the value.
        """
        if isinstance(value, list | tuple):
            return vector(SR, [SR(item) for item in value])
        if not isinstance(value, FreeModuleElement):
            error_msg = f'{utility} needs a vector, but got {value}, which has another shape.'
            raise TensorShapeError(error_msg)
        return value

    @staticmethod
    def _get_advection(expression: Expression, velocity: FreeModuleElement) -> Expression:
        """Return the advection of an entry of a matrix.

        The advection is 0 for a number, whose derivatives are 0.
        """
        return SR(0) if SR(expression).is_numeric() else advection(expression, velocity)

    @staticmethod
    def _get_corotational_transport(
        value: Matrix | FreeModuleElement,
        velocity: Sequence[object] | FreeModuleElement,
        xi: object = 0,
    ) -> Matrix | FreeModuleElement:
        """Return the corotational transport of a symmetric tensor or a vector.

        The flow rotates and aligns the value. A symmetric tensor `T` gets the Beris-Edwards transport `u.grad(T) - S`,
        where `S = (xi E + W)(T + I/d) + (T + I/d)(xi E - W) - 2 xi (T + I/d) tr(T grad(u))`, with the strain rate `E`,
        the vorticity tensor `W`, the antisymmetric part of `vector_gradient(u)`, and the dimension `d`. A vector `p`
        gets `u.grad(p) - W p - xi E p`, so both turn with the flow. The value is a symmetric square matrix or a vector,
        the velocity holds one component per dimension, and `xi` is the flow-alignment parameter. The result is the
        matrix or the vector to subtract from the rate of the value. Any other value raises a `TensorShapeError`.
        """
        flow = PolarGelFlowInteraction._check_vector('the corotational transport', velocity)
        size = len(flow)
        gradients = vector_gradient(flow)
        strain, vorticity = symmetric_part(gradients), antisymmetric_part(gradients)
        if isinstance(value, FreeModuleElement):
            advected = vector(SR, [PolarGelFlowInteraction._get_advection(item, flow) for item in value])
            return advected - vorticity * value - SR(xi) * (strain * value)
        tensor = PolarGelFlowInteraction._check_matrix('the corotational transport', value)
        advected_tensor = tensor.apply_map(lambda item: PolarGelFlowInteraction._get_advection(item, flow))
        shifted_tensor = tensor + identity_matrix(SR, size) / size
        aligned = (SR(xi) * strain + vorticity) * shifted_tensor + shifted_tensor * (SR(xi) * strain - vorticity)
        stretching = 2 * SR(xi) * (tensor * gradients).trace() * shifted_tensor
        return advected_tensor - aligned + stretching

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the polarisation, its transport in the flow and its relaxation.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        p = context.target.p
        transport = self._get_corotational_transport(p, self._get_velocity(p, context), context.xi)
        self.laws_ = [RateLaw(p, -transport + self._get_molecular_field(p, context) / context.gamma)]


class NematicGelSiteElement(Element):
    """Sites of an active nematic gel, with a symmetric traceless tensor.

    The constants of the gel are parameters of `NematicGelFlowInteraction`.

    Args:
        label:
            The label of the site or the field.

        Q:
            The initial tensor, its independent components `Q_xx` and `Q_xy`, or one tensor per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import NematicGelSiteElement
        >>> NematicGelSiteElement('site', Q=(0.5, 0.0)).Q
        (0.5, 0.0)
    """

    def __init__(
        self,
        label: str,
        *,
        Q: Annotated[object, Tensor('traceless')] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.Q = Q


class NematicGelFlowInteraction(Interaction):
    """Transport and relaxation of the tensor of an active nematic gel in the Stokes flow of its stresses.

    The tensor follows `Q_t = -C(Q, u, xi) + H / gamma`, with the corotational transport `C` of Beris and Edwards
    and the molecular field `H` of the Landau-de Gennes energy. The velocity solves
    `eta laplacian(u) - grad(P) + div(sigma) = 0`, `div(u) = 0`, with the stress `sigma = -xi H + Q H - H Q - zeta Q`.
    An activity `zeta > 0` is extensile and an activity `zeta < 0` contractile. It is the active turbulence of
    microtubule bundles, of dense bacteria, or of a monolayer of cells.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the gel, whose value is the tensor `Q`.

        a:
            The coefficient of `tr(Q^2) / 2` of the energy, negative in the ordered phase.

        c:
            The coefficient of `tr(Q^2)^2 / 4` of the energy.

        K:
            The elastic constant.

        xi:
            The flow-alignment parameter.

        gamma:
            The rotational viscosity.

        eta:
            The viscosity of the flow.

        zeta:
            The activity.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import NematicGelFlowInteraction
        >>> NematicGelFlowInteraction('flow', target='gel').zeta
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = -1.0,
        c: Annotated[float, RealSet.open(0, oo)] = 2.0,
        K: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        xi: float = 0.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        eta: Annotated[float, RealSet.open(0, oo)] = 1.0,
        zeta: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.c = c
        self.K = K
        self.xi = xi
        self.gamma = gamma
        self.eta = eta
        self.zeta = zeta

    @staticmethod
    def _get_velocity(tensor: Matrix, flow: SimpleNamespace) -> FreeModuleElement:
        """Return the velocity of the Stokes flow of the elastic and active stresses at a site."""
        field = LandauDeGennesEnergyInteraction._get_molecular_field(tensor, flow.a, flow.c, flow.K)
        stress = -flow.xi * field + tensor * field - field * tensor - flow.zeta * tensor
        force = tensor_divergence(stress)
        return leray_projection(force.apply_map(lambda item: inverse_helmholtz(-item / flow.eta)))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the tensor, its transport in the flow and its relaxation.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        tensor = context.target.Q
        field = LandauDeGennesEnergyInteraction._get_molecular_field(tensor, context.a, context.c, context.K)
        velocity = self._get_velocity(tensor, context)
        transport = PolarGelFlowInteraction._get_corotational_transport(tensor, velocity, context.xi)
        self.laws_ = [RateLaw(tensor, -transport + field / context.gamma)]


class LandauDeGennesEnergyInteraction(GradientInteraction):
    """Landau-de Gennes free energy gradient flow of a symmetric traceless tensor `Q`.

    The free energy is `F = integral a tr(Q^2) / 2 + c tr(Q^2)^2 / 4 + K |grad Q|^2 / 2`. Its negative functional
    derivative among symmetric traceless tensors is the molecular field `H = -a Q - c tr(Q^2) Q + K laplacian(Q)`, and
    the tensor relaxes as `Q_t = H / gamma`. A uniform tensor `S (n n - I / 2)` in two dimensions with `a < 0` relaxes
    to the scalar order `S = sqrt(-2 a / c)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field.

        state:
            The name of the value of the field that holds the tensor.

        a:
            The coefficient of `tr(Q^2) / 2`, negative in the ordered phase.

        c:
            The coefficient of `tr(Q^2)^2 / 4`.

        K:
            The elastic constant.

        gamma:
            The rotational viscosity, which divides the molecular field.

        quadratic:
            A function of the namespace that returns the coefficient of `tr(Q^2) / 2` instead of `a`, such as an
            expression of a density, or `None` for `a`.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import LandauDeGennesEnergyInteraction
        >>> LandauDeGennesEnergyInteraction('energy', target='nematic', a=-1.0).a
        -1.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'Q',
        a: float = -1.0,
        c: Annotated[float, RealSet.open(0, oo)] = 2.0,
        K: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        quadratic: Callable[[SimpleNamespace], object] | None = None,
    ) -> None:
        super().__init__(label, target=target, states=state, variational=True)
        self.state = state
        self.a = a
        self.c = c
        self.K = K
        self.gamma = gamma
        self.quadratic = quadratic

    @staticmethod
    def _get_density(tensor: Matrix, a: object, c: object, K: object) -> Expression:
        """Return the density of the free energy, with the gradient term by parts."""
        square = (tensor * tensor).trace()
        return a * square / 2 + c * square**2 / 4 - K * (tensor * tensor.apply_map(laplacian)).trace() / 2

    @classmethod
    def _get_molecular_field(cls, tensor: Matrix, a: object, c: object, K: object) -> Matrix:
        """Return the molecular field of a tensor.

        The field is the negative functional derivative of the free energy.
        """
        energy = cls('energy', target='field')
        return -energy._get_matrix_derivative(cls._get_density(tensor, a, c, K), tensor)

    def _get_potential(self, namespace: SimpleNamespace) -> Expression:
        """Return the density of the free energy over the rotational viscosity.

        Its gradient is `H / gamma`.

        Args:
            namespace:
                The namespace of the symbols the density can use.

        Returns:
            density:
                The density that the tensor moves down.
        """
        quadratic = namespace.a if self.quadratic is None else self.quadratic(namespace)
        tensor = getattr(namespace.target, self.state)
        return self._get_density(tensor, quadratic, namespace.c, namespace.K) / namespace.gamma


class DryActiveNematicsSystem(BaseSystem):
    """A dry active nematic.

    A conserved density is coupled to a symmetric traceless alignment tensor.

    On a periodic lattice the density and the tensor follow Section II.2 of Marchetti et al.,

        rho_t = -div(J),    J = -D grad(rho) - current div(Q),
        Q_t = H / gamma + beta (partial_i partial_j rho - delta_ij laplacian(rho) / 2),

    with the molecular field `H` of the Landau-de Gennes energy, whose coefficient `a (1 - rho / rho_c)` turns negative
    above the critical density `rho_c`. The current along `div(Q)` is the active current, which no free energy gives.
    The system has the fields `nematic.rho` and `nematic.Q`.

    `simulate()` runs to time 100 in frames 5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.physics.active_matter import DryActiveNematicsSystem
        >>> DryActiveNematicsSystem(shape=(8, 8)).prepare().system_.interactions[0].beta
        0.5
    """

    _horizon = np.arange(21) * 5.0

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


def _get_velocity_x(s: SimpleNamespace) -> Expression:
    """Return the velocity along the first axis at a site."""
    return _get_gel_velocity(s)[0]


def _get_velocity_y(s: SimpleNamespace) -> Expression:
    """Return the velocity along the second axis at a site."""
    return _get_gel_velocity(s)[1]


def _get_sites(values: np.ndarray) -> np.ndarray:
    """Return the values of every site, the observed field itself."""
    return np.array(values)


def _get_gel_velocity(s: SimpleNamespace) -> FreeModuleElement:
    """Return the velocity of the flow of a gel at a site, by the order the namespace holds.

    The constants of the gel are the parameters of the interaction `flow`.
    """
    if hasattr(s, 'p'):
        return PolarGelFlowInteraction._get_velocity(s.p, s.flow)
    return NematicGelFlowInteraction._get_velocity(s.Q, s.flow)


class ActiveGelsSystem(BaseSystem):
    """An active gel.

    A nematic tensor or a polarisation is transported in the Stokes flow of its own stresses.

    On a periodic lattice with spectral operators, the order parameter follows its co-rotational derivative in the flow,
    Section III of Marchetti et al. The flow solves the overdamped Stokes equation of the elastic stress and the active
    stress, `-zeta Q` for the nematic and `-zeta p p` for the polar gel, and the elastic energy relaxes the order. An
    extensile nematic, `zeta > 0`, is unstable to bend, and a contractile polar gel, `zeta < 0`, is unstable to splay
    above a threshold.

    The defaults of the nematic are the chaotic state of Giomi et al. 2012, cited by Marchetti et al., whose free energy
    has the same form: a box of side 10, the critical density `3 pi / 2`, the density twice that, which give `a` and
    `c`, the activity `3` times the squared density, and the flow alignment 0.1, in units of the elastic constant, the
    rotational viscosity, and the viscosity. The density stays uniform here. At these defaults pairs of `+1/2` and
    `-1/2` defects move in a chaotic flow, active turbulence.

    The nematic starts from the tensor along the first axis at the order `sqrt(-2 a / c)`, and the polar gel from the
    polarisation along the first axis at the length `sqrt(-a / c)`, both with noise. With `film=True` the polarisation
    along the second axis is odd about the sites 0 and `shape[1] / 2` of the second axis, and the other one even, which
    holds the polarisation along the first axis at these two walls, with stress-free flow there. The system has the
    field `gel.Q` or `gel.p`. The tuned run is that of the nematic, and the polar gel, whose flow is slow, runs with
    RK4 at the step 0.05 and is best simulated for 200 time units with frames every time unit.

    `simulate()` runs to time 0.5 in frames 0.025 apart by default.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice, in two dimensions, or `None` for `(128, 128)`
            for the nematic and `(32, 32)` for the polar gel.

        order:
            `'nematic'` or `'polar'`.

        spacing:
            The distance between neighbouring sites, or `None` for a nematic box of side 10 along the first axis and 1
            for the polar gel.

        a:
            The coefficient of the quadratic energy, negative in the ordered phase, or `None` for `-3 pi / 4` for the
            nematic and -1 for the polar gel.

        c:
            The coefficient of the quartic energy, or `None` for `3 pi` for the nematic and 1 for the polar gel.

        K:
            The elastic constant.

        xi:
            The flow-alignment parameter, or `None` for 0.1 for the nematic and 0 for the polar gel.

        gamma:
            The rotational viscosity.

        eta:
            The viscosity of the flow.

        zeta:
            The activity, or `None` for `3 (3 pi)^2` for the nematic and -0.5 for the polar gel.

        film:
            Whether the polar gel lies between walls of fixed polarisation.

        perturbation:
            The standard deviation of the initial noise of the order parameter, or `None` for 0.1 for the nematic and
            0.01 for the polar gel.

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
            The solver of the problem: `'auto'` for RK4 with the step 5e-4 for the nematic and 0.05 for the polar gel,
            the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The order is unknown, or a nematic is asked to lie in a film.

    References:
        - Marchetti et al. 2013
        - arXiv:1207.2929
        - Kruse et al. 2005
        - Voituriez, Joanny, and Prost 2005
        - Giomi et al. 2012
        - arXiv:1110.4338

    Examples:
        >>> from skcomplex.systems.physics.active_matter import ActiveGelsSystem
        >>> ActiveGelsSystem(shape=(8, 8), order='polar').prepare().system_.interactions[0].zeta
        -0.5
        >>> ActiveGelsSystem(order='polar').prepare().system_.elements[0].space.shape
        (32, 32)
    """

    _horizon = np.arange(21) * 0.025

    _topics = ('field', 'active matter', 'nematic', 'polar', 'tensor', 'gel', 'stokes flow', 'active turbulence', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = None,
        order: str = 'nematic',
        spacing: float | None = None,
        a: float | None = None,
        c: float | None = None,
        K: float = 1.0,
        xi: float | None = None,
        gamma: float = 1.0,
        eta: float = 1.0,
        zeta: float | None = None,
        film: bool = False,
        perturbation: float | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('u_x', _get_velocity_x, group='gel', kind=_get_sites),
            Observable('u_y', _get_velocity_y, group='gel', kind=_get_sites),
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
        self.order = order
        self.spacing = spacing
        self.a = a
        self.c = c
        self.K = K
        self.xi = xi
        self.gamma = gamma
        self.eta = eta
        self.zeta = zeta
        self.film = film
        self.perturbation = perturbation

    def _get_constants(self) -> dict[str, float]:
        """Return the constants of the gel, with the defaults of its order for those left `None`."""
        polar = self.order == 'polar'
        return {
            'a': (-1.0 if polar else (NEMATIC_CRITICAL_DENSITY - NEMATIC_DENSITY) / 2) if self.a is None else self.a,
            'c': (1.0 if polar else NEMATIC_DENSITY) if self.c is None else self.c,
            'K': self.K,
            'xi': (0.0 if polar else NEMATIC_XI) if self.xi is None else self.xi,
            'gamma': self.gamma,
            'eta': self.eta,
            'zeta': (-0.5 if polar else NEMATIC_ACTIVITY * NEMATIC_DENSITY**2) if self.zeta is None else self.zeta,
        }

    def _get_gel(self) -> Element:
        """Return the gel on its spectral lattice, from the tensor or the polarisation along the first axis."""
        polar = self.order == 'polar'
        shape = ((32, 32) if polar else (128, 128)) if self.shape is None else tuple(self.shape)
        sites = int(np.prod(shape))
        rng = check_random_state(self.random_state)
        constants = self._get_constants()
        quadratic, cubic = constants['a'], constants['c']
        distance = (1.0 if polar else NEMATIC_BOX / shape[0]) if self.spacing is None else self.spacing
        amplitude = (0.01 if polar else 0.1) if self.perturbation is None else self.perturbation
        noise = amplitude * rng.standard_normal((sites, 2))
        size = np.sqrt(-quadratic / cubic) if polar else np.sqrt(-2 * quadratic / cubic) / 2
        start = np.column_stack([np.full(sites, size), np.zeros(sites)]) + noise if quadratic < 0 else noise
        symmetry = {'p': ((None, 'even'), (None, 'odd'))} if self.film else None
        space = LatticeSpace(shape, spacing=distance, discretization='spectral', symmetry=symmetry)
        if polar:
            return PolarGelSiteElement('gel', p=start, space=space)
        return NematicGelSiteElement('gel', Q=start, space=space)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The order is unknown, or a nematic is asked to lie in a film.
        """
        super()._check()
        if self.order not in GEL_ORDERS:
            error_msg = f'The order of {self._get_owner()} is {self.order!r}. Use one of {", ".join(GEL_ORDERS)}.'
            raise ValidationError(error_msg)
        if self.film and self.order != 'polar':
            error_msg = f'The film of {self._get_owner()} holds a polarisation at its walls. Use order=polar.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the gel and the flow of its order."""
        polar = self.order == 'polar'
        constants = self._get_constants()
        flow = (
            PolarGelFlowInteraction('flow', target='gel', **constants)
            if polar
            else NematicGelFlowInteraction('flow', target='gel', **constants)
        )
        return System(
            self.label,
            elements=[self._get_gel()],
            interactions=[flow],
            solver=RungeKuttaSolver(dt=POLAR_STEP if polar else NEMATIC_STEP),
        )
