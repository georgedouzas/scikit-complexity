"""
# Active nematic gels

An extensile nematic in a viscous fluid drives a flow by its own stress, and this flow bends the axes further, so an
aligned state is unstable. Pairs of `+1/2` and `-1/2` defects appear and move in a chaotic flow, active turbulence.
"""

# %%
# The example builds `ActiveGelsSystem` on a periodic square of 128 sites and side 10, at the constants of the
# chaotic state of Giomi et al. 2012. The catalog defaults integrate it with RK4 and stream the velocity as the
# observables `u_x` and `u_y`.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, identity_matrix, matrix, oo, var, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet
from sage.structure.element import Matrix
from scipy.integrate import solve_ivp

from shared.checks import check_system
from shared.physics.nematics import LandauDeGennesEnergyInteraction
from skcomplex.analysis import alignment, defects
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    advection,
    antisymmetric_part,
    inverse_helmholtz,
    laplacian,
    leray_projection,
    partial,
    symmetric_part,
    tensor_divergence,
    upwind,
    vector_gradient,
)
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import TensorShapeError, ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, Tensor, check_random_state

GEL_ORDERS = ('nematic', 'polar')


NEMATIC_BOX = 10.0


NEMATIC_CRITICAL_DENSITY = 3 * np.pi / 2


NEMATIC_DENSITY = 2 * NEMATIC_CRITICAL_DENSITY


NEMATIC_ACTIVITY = 3.0


NEMATIC_XI = 0.1


NEMATIC_STEP = 5e-4


POLAR_STEP = 0.05


FLOW_CONSTANTS = ('a', 'c', 'K', 'xi', 'gamma', 'eta', 'zeta')


class PolarGelSiteElement(Element):
    """Sites of an active polar gel, with a polarisation.

    The constants of the gel are constants of `PolarGelFlowInteraction`.

    Args:
        label:
            The label of the site or the field.

        p:
            The initial polarisation, or one polarisation per site.

        space:
            The lattice of the sites, or `None` for one site.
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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        flow = SimpleNamespace(**{name: context.get_value(name) for name in FLOW_CONSTANTS})
        p = context.get_value(f'{self.target}.p')
        transport = self._get_corotational_transport(p, self._get_velocity(p, flow), flow.xi)
        self.laws_ = [DynamicLaw(target=p, rate=-transport + self._get_molecular_field(p, flow) / flow.gamma)]


class NematicGelSiteElement(Element):
    """Sites of an active nematic gel, with a symmetric traceless tensor.

    The constants of the gel are constants of `NematicGelFlowInteraction`.

    Args:
        label:
            The label of the site or the field.

        Q:
            The initial tensor, its independent components `Q_xx` and `Q_xy`, or one tensor per site.

        space:
            The lattice of the sites, or `None` for one site.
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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        flow = SimpleNamespace(**{name: context.get_value(name) for name in FLOW_CONSTANTS})
        tensor = context.get_value(f'{self.target}.Q')
        field = LandauDeGennesEnergyInteraction._get_molecular_field(tensor, flow.a, flow.c, flow.K)
        velocity = self._get_velocity(tensor, flow)
        transport = PolarGelFlowInteraction._get_corotational_transport(tensor, velocity, flow.xi)
        self.laws_ = [DynamicLaw(target=tensor, rate=-transport + field / flow.gamma)]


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

    The constants of the gel are the constants of the interaction `flow`.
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
    """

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
        """Raise an error for a model constant the system cannot take.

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
            components=[self._get_gel(), flow],
            solver=RungeKuttaSolver(dt=POLAR_STEP if polar else NEMATIC_STEP),
        )


SYSTEM = 'active_gels'

system = ActiveGelsSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(21) * 0.025)

# %%
# Defects and flow
# ----------------
# Every defect of a periodic lattice has a partner of the opposite charge, so the total charge should stay 0 at every
# frame. The kinetic energy should rise from the nearly still start while the instability grows, and then settle.

tensors = trajectory.get_lattice('gel.Q')
axes = alignment(tensors, kind='principal-axis').axes
found = defects(np.arctan2(axes[..., 1], axes[..., 0]), period=np.pi)
energy = 0.5 * (np.asarray(trajectory.get_values('u_x')) ** 2 + np.asarray(trajectory.get_values('u_y')) ** 2).mean(
    axis=1,
)

fig, (count, kinetic) = plt.subplots(1, 2, figsize=(10, 4))
count.plot(trajectory.times, [len(item) for item in found.charges])
count.set_xlabel('time')
count.set_ylabel('number of defects')
kinetic.plot(trajectory.times, energy)
kinetic.set_xlabel('time')
kinetic.set_ylabel('mean kinetic energy')
fig.tight_layout()
assert max(abs(item.sum()) for item in found.charges) < 1e-6


# %%
# Checks
# ------
# The system works as every system of the library must. The corotational transport keeps the shape of a tensor and
# turns a tensor and a vector at half the vorticity. A passive nematic has no flow and relaxes to the scalar order
# `sqrt(-2 a / c)`. The polar and nematic gels tune their own lattice and solver step to their constants. The
# extensile nematic turbulence makes defects in pairs and keeps the charge 0 while its kinetic energy settles, and a
# polar film flows only above the threshold of the linear stability analysis.


def _kinetic_energy(run):
    """Return the mean kinetic energy per site at every frame."""
    return 0.5 * (np.asarray(run.get_values('u_x')) ** 2 + np.asarray(run.get_values('u_y')) ** 2).mean(axis=1)


def _polar_film_threshold(width, *, K, gamma, eta, length, xi):
    """Return the threshold activity of the lowest mode of a polar film from the linear stability analysis."""
    half = (1 - xi) / 2
    return -K * (np.pi / width) ** 2 * (eta / (gamma * half * length**2) + half)


def _polar_film(zeta):
    """Return the kinetic energy of a polar film at an activity at every frame."""
    sites, width = 16, 16.0
    film = ActiveGelsSystem(
        shape=(4, sites),
        order='polar',
        spacing=2 * width / sites,
        film=True,
        zeta=zeta,
        perturbation=0.0,
        solver=RungeKuttaSolver(dt=0.5),
        random_state=0,
    )
    rows = np.tile(np.arange(sites) * 2 * width / sites, 4)
    start = np.column_stack([np.ones(4 * sites), 0.01 * np.sin(np.pi * rows / width)])
    return _kinetic_energy(film.prepare({'gel.p': start}).simulate(horizon=np.arange(0.0, 1001.0, 50.0)))


check_system(ActiveGelsSystem(random_state=0))
a, b = var('a, b')
assert PolarGelFlowInteraction._get_corotational_transport(
    matrix(SR, [[a, b], [b, -a]]),
    [var('u'), 0],
).dimensions() == (2, 2)
omega = 0.8
a, b, u, v = var('a, b, u, v')
transport = PolarGelFlowInteraction._get_corotational_transport(matrix(SR, [[a, b], [b, -a]]), [u, v])
flow = {partial(u, 0): 0, partial(u, 1): -omega / 2, partial(v, 0): omega / 2, partial(v, 1): 0}
uniform = {upwind(item, axis, speed): 0 for item in (a, b) for axis, speed in enumerate((u, v))}
rates = [(-transport[0, column]).subs(flow | uniform) for column in (0, 1)]
solution = solve_ivp(
    lambda _, y: [float(rate.subs(a=y[0], b=y[1])) for rate in rates],
    (0.0, 2.0),
    [0.5, 0.0],
    rtol=1e-11,
    atol=1e-12,
)
assert math.isclose(0.5 * np.arctan2(solution.y[1, -1], solution.y[0, -1]), omega / 2 * 2.0, rel_tol=1e-6)
p, q = var('p, q')
transport = PolarGelFlowInteraction._get_corotational_transport(vector(SR, [p, q]), [u, v])
uniform = {upwind(item, axis, speed): 0 for item in (p, q) for axis, speed in enumerate((u, v))}
rates = [(-item).subs(flow | uniform) for item in transport]
assert bool(rates[0] == -omega / 2 * q)
assert bool(rates[1] == omega / 2 * p)

a_value, c_value = -0.5, 2.0
passive = ActiveGelsSystem(
    shape=(8, 8),
    a=a_value,
    c=c_value,
    zeta=0.0,
    perturbation=0.0,
    solver=RungeKuttaSolver(dt=0.05),
    random_state=0,
)
run = passive.prepare({'gel.Q': np.tile([0.2, 0.0], (64, 1))}).simulate(horizon=np.arange(0.0, 31.0, 10.0))
assert np.abs(np.asarray(run.get_values('u_x'))).max() < 1e-8
assert np.abs(np.asarray(run.get_values('u_y'))).max() < 1e-8
order = alignment(np.asarray(run.get_lattice('gel.Q')), kind='principal-axis').order
assert np.abs(order[-1] - np.sqrt(-2 * a_value / c_value)).max() < 1e-6

polar = ActiveGelsSystem(order='polar').prepare().system_
assert polar.components[0].space.shape == (32, 32)
assert polar.components[0].space.spacing == 1.0
assert np.abs(polar.components[0].p[:, 1]).max() < 0.1
assert polar.solver.dt == 0.05
assert ActiveGelsSystem()._get_gel().space.shape == (128, 128)
assert ActiveGelsSystem(shape=(8, 8)).prepare().system_.solver.dt == 5e-4
assert ActiveGelsSystem(shape=(4, 4), random_state=0).prepare().solver_.dt == 5e-4
tuned = ActiveGelsSystem(shape=(4, 4), order='polar', random_state=0).prepare()
assert tuned.solver_.dt == 0.05
assert tuned.simulate(horizon=2.0).times[-1] == 2.0

turbulent = ActiveGelsSystem(random_state=0)
constants = turbulent._get_constants()
assert constants['zeta'] > 10 * 2 * constants['K'] * (2 * np.pi / 10.0) ** 2
run = trajectory  # the run above: the default gel, seeded 0, over 0.5 time units every 0.025
axes = alignment(np.asarray(run.get_lattice('gel.Q')), kind='principal-axis').axes
found = defects(np.arctan2(axes[..., 1], axes[..., 0]), period=np.pi)
charges = [item.sum() for item in found.charges]
assert np.max(np.abs(charges)) < 1e-6
late = len(charges) // 2
assert max(len(item) for item in found.charges[late:]) >= 2
assert any(0.5 in item.tolist() and -0.5 in item.tolist() for item in found.charges[late:])
energy = _kinetic_energy(run)
middle = late + (len(energy) - late) // 2
assert energy[middle:].mean() > 1e-4
assert abs(energy[late:middle].mean() - energy[middle:].mean()) < 0.5 * energy[middle:].mean()

threshold = _polar_film_threshold(16.0, K=1.0, gamma=1.0, eta=1.0, length=1.0, xi=0.0)
below = _polar_film(0.8 * threshold)
above = _polar_film(1.2 * threshold)
assert below[-1] < 1e-3 * below[1]
assert above[-1] > 10 * above[1]
assert abs(above[-1] - above[-2]) < 1e-3 * above[-1]
