"""Fluid dynamics systems.

The module covers incompressible flow, convection, turbulence, shocks, and shallow water.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import divergence, gradient, inverse_helmholtz, laplacian
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver, SplitSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ..common.fields import AdvectionInteraction, DiffusivityInteraction

KURAMOTO_SIVASHINSKY_SOLVER = SplitSolver(method='etdrk4', dt=0.25)
DECAYING_TURBULENCE_SOLVER = SplitSolver(method='etdrk4', dt=0.05)
RAYLEIGH_BENARD_SOLVER = SplitSolver(method='etdrk4', dt=0.005)
FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class BoussinesqElement(Element):
    """Sites of Boussinesq convection, with the vorticity `omega` and the temperature departure `theta`.

    The units are those of the thermal diffusion time.

    The temperature `theta` is the departure from the linear profile between a hot bottom and a cold top, so
    `dtheta/dt + u . grad(theta) = w + laplacian(theta)` and
    `domega/dt + u . grad(omega) = Pr laplacian(omega) + Ra Pr dtheta/dx`. The advections, the diffusions, and the
    buoyancy are interactions of the system, which hold the Rayleigh number `Ra` and the Prandtl number `Pr` of the
    layer.

    Args:
        label:
            The label of the layer.

        omega:
            The initial vorticity, one value per site or one for all.

        theta:
            The initial temperature departure, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.fluids import BoussinesqElement
        >>> BoussinesqElement('site', theta=0.5).theta
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        omega: object = 0.0,
        theta: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.omega = omega
        self.theta = theta


class BurgersElement(Element):
    """Cells of a field `u` carried by the Burgers equation.

    The equation is `du/dt + d(u^2 / 2)/dx = 0`.

    Args:
        label:
            The label of the line.

        u:
            The initial value, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.physics.fluids import BurgersElement
        >>> BurgersElement('site', u=1.5).u
        1.5
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class KuramotoSivashinskyElement(Element):
    """Sites of a flame front or a thin film.

    The field follows `du/dt = -d(u^2 / 2)/dx - laplacian(u) - laplacian(laplacian(u))`.

    The conservation of the flux `u^2 / 2` and the rate of the linear operator are interactions of the system.

    Args:
        label:
            The label of the front.

        u:
            The initial height of the front, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.fluids import KuramotoSivashinskyElement
        >>> KuramotoSivashinskyElement('site', u=0.5).u
        0.5
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class ShallowWaterElement(Element):
    """Cells of a channel of shallow water.

    Every cell has the depth `h` and the discharge `q` per unit width.

    The mass `h` and the momentum `q` are conserved by two conservation laws, with the fluxes `q` and
    `q^2 / h + g h^2 / 2` at the gravitational acceleration `g` of the momentum interaction of the system, which form
    one hyperbolic system.

    Args:
        label:
            The label of the channel.

        h:
            The initial depth, one value per cell or one for all.

        q:
            The initial discharge, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.

    Examples:
        >>> from skcomplex.systems.physics.fluids import ShallowWaterElement
        >>> ShallowWaterElement('site', h=2.0).h
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        h: object = 1.0,
        q: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.h = h
        self.q = q


class VorticityElement(Element):
    """Sites of the vorticity of an incompressible two-dimensional flow.

    The vorticity follows `domega/dt + u . grad(omega) = nu laplacian(omega) + f`.

    The velocity comes from the streamfunction, the solution of a Poisson equation, so the flow is divergence free,
    and the advection is written in conservative form so that dealiasing applies to it. The advection, the viscosity,
    and the forcing are interactions of the system. The viscosity holds the kinematic viscosity `nu`, and
    `VorticityForcingInteraction` the forcing `f`.

    Args:
        label:
            The label of the flow.

        omega:
            The initial vorticity, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.fluids import VorticityElement
        >>> VorticityElement('site', omega=0.5).omega
        0.5
    """

    def __init__(self, label: str, *, omega: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.omega = omega


class VorticityForcingInteraction(Interaction):
    """Forcing `f` of the vorticity of a flow, one value per site.

    The vorticity `omega` of every site of the target grows at the forcing of the site, `omega' = f`. It is the stirring
    that keeps a turbulent flow going, such as the Kolmogorov forcing `sin(k y)` of a channel.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the flow.

        f:
            The forcing of the vorticity, one value per site of the target or one for all.

    Examples:
        >>> from skcomplex.systems.physics.fluids import VorticityForcingInteraction
        >>> VorticityForcingInteraction('forcing', target='flow', f=0.5).f
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, f: Annotated[npt.ArrayLike, PerMember('target')] = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.f = f

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the vorticity of the flow to the forcing.

        Args:
            context:
                The namespace of the flow, the forcing, and the time `t`.
        """
        super()._prepare(context)
        omega = context.target.omega
        self.laws_ = [RateLaw(omega.diff(context.t), context.f)]


class KuramotoSivashinskySystem(BaseSystem):
    """The Kuramoto-Sivashinsky equation `u_t = -u u_x - u_xx - u_xxxx`.

    The equation is spatiotemporally chaotic.

    The field is spectral on a periodic line, started from `cos(x / 16) (1 + sin(x / 16))` as in Kassam and Trefethen,
    and the stiff fourth derivative suits exponential time differencing.

    The derivative of the nonlinear term `u²/2` is dealiased by the two-thirds rule: it keeps only the wavenumbers below
    a third of `2 π n_modes / length`, 2.67 for the defaults, so the spectrum drops to round-off from `q = 2.69` on. The
    cut costs little, since the modes there decay at the rate `q⁴ - q²` above 45, and with the defaults the power at the
    last kept mode is five decades below the peak near `q = 0.6`. More modes on the same length move the cut up in
    proportion. The system has the field `line.u`.

    `simulate()` runs to time 150 in frames 1 apart by default.

    Args:
        n_modes:
            The number of sites, and of Fourier modes.

        length:
            The length of the line.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for exponential steps of 0.25, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Kuramoto 1978
        - Sivashinsky 1977
        - Kassam and Trefethen 2005

    Examples:
        >>> from skcomplex.systems.physics.fluids import KuramotoSivashinskySystem
        >>> KuramotoSivashinskySystem(n_modes=32).prepare().system_.elements[0].space.discretization
        'spectral'
    """

    _horizon = np.arange(151.0)

    _topics = ('field', 'chaos', 'spectral', 'stiff', 'pde')

    def __init__(
        self,
        *,
        n_modes: int = 128,
        length: float = 32 * math.pi,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KURAMOTO_SIVASHINSKY_SOLVER,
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
        self.n_modes = n_modes
        self.length = length

    def _build_system(self) -> System:
        """Return the system of the Kuramoto-Sivashinsky equation from the start of Kassam and Trefethen."""
        spacing = self.length / self.n_modes
        positions = np.arange(1, self.n_modes + 1) * spacing
        u = np.cos(positions / 16) * (1 + np.sin(positions / 16))
        space = LatticeSpace(self.n_modes, spacing=spacing, discretization='spectral')
        transport = Interaction(
            'transport',
            roles={'target': 'line'},
            laws=lambda s: [RateLaw(s.target.u, -divergence([s.target.u**2 / 2]))],
        )
        linear = Interaction(
            'linear',
            roles={'target': 'line'},
            laws=lambda s: [
                RateLaw(s.target.u.diff(s.t), -laplacian(s.target.u) - laplacian(laplacian(s.target.u))),
            ],
        )
        return System(
            self.label,
            elements=[KuramotoSivashinskyElement('line', u=u, space=space)],
            interactions=[transport, linear],
        )


def _velocity(omega: Expression) -> tuple[Expression, Expression]:
    """Return the velocity of a vorticity.

    The velocity comes from its streamfunction `psi` with `laplacian(psi) = -omega`.
    """
    slopes = gradient(inverse_helmholtz(-omega), 2)
    return slopes[1], -slopes[0]


def _get_flow_interactions(
    nu: float,
    buoyancy: Mapping[str, float] | None,
    forcing: npt.ArrayLike = 0.0,
) -> list[Interaction]:
    """Return the advection and the viscosity of the vorticity.

    The laws include its forcing `forcing`, or the buoyancy and the heat at the Rayleigh number `Ra` and the Prandtl
    number `Pr` of `buoyancy`.
    """
    advection = AdvectionInteraction(
        'advection',
        target='flow',
        state='omega',
        drift=lambda s: _velocity(s.target.omega),
    )
    if buoyancy is None:
        viscosity = DiffusivityInteraction('viscosity', target='flow', state='omega', coefficient=nu)
        return [advection, viscosity, VorticityForcingInteraction('forcing', target='flow', f=forcing)]
    Ra, Pr = (float(buoyancy[name]) for name in ('Ra', 'Pr'))
    return [
        advection,
        DiffusivityInteraction('viscosity', target='flow', state='omega', coefficient=Pr),
        Interaction(
            'buoyancy',
            roles={'target': 'flow'},
            params={'Ra': Ra, 'Pr': Pr},
            laws=lambda s: [RateLaw(s.target.omega.diff(s.t), s.Ra * s.Pr * gradient(s.target.theta, 2)[0])],
        ),
        AdvectionInteraction(
            'convection',
            target='flow',
            state='theta',
            drift=lambda s: _velocity(s.target.omega),
            source=lambda s: _velocity(s.target.omega)[1],
        ),
        DiffusivityInteraction('conduction', target='flow', state='theta', coefficient=1.0),
    ]


def incompressible_flow(
    shape: Sequence[int] = (64, 64),
    size: Sequence[float] = (2 * math.pi, 2 * math.pi),
    *,
    nu: float = 1e-3,
    forcing: npt.ArrayLike | None = None,
    buoyancy: Mapping[str, float] | None = None,
    walls: bool = False,
    vorticity: npt.ArrayLike | None = None,
    temperature: npt.ArrayLike | None = None,
    solver: BaseSolver | str = 'auto',
    solver_params: Mapping[str, object] | None = None,
    label: str = 'system',
) -> System:
    """Return incompressible two-dimensional flow in vorticity-streamfunction form.

    The flow is on a periodic spectral lattice.

    Args:
        shape:
            The number of sites along both axes.

        size:
            The lengths of the domain along both axes.

        nu:
            The kinematic viscosity, unused with buoyancy, whose viscosity is the Prandtl number.

        forcing:
            The forcing of the vorticity at every site, or `None`.

        buoyancy:
            The Rayleigh number `Ra` and the Prandtl number `Pr` of Boussinesq convection with a temperature field,
            or `None` for a flow without temperature.

        walls:
            Whether the second axis is twice the height of a layer between free-slip walls in its middle and at its
            ends, the vorticity and temperature being odd about them.

        vorticity:
            The initial vorticity, or `None` for rest.

        temperature:
            The initial temperature departure of convection, or `None` for zero.

        solver:
            The solver of the flow, or `'auto'` for the one the system chooses.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        label:
            The label of the system.

    Returns:
        system:
            The flow, with the vorticity `flow.omega` and, with buoyancy, the temperature `flow.theta`.

    Examples:
        >>> from skcomplex.systems.physics.fluids import incompressible_flow
        >>> type(incompressible_flow((16, 16), buoyancy={'Ra': 800.0, 'Pr': 1.0}).elements[0]).__name__
        'BoussinesqElement'
    """
    shape = tuple(int(item) for item in shape)
    states = ['omega'] if buoyancy is None else ['omega', 'theta']
    space = LatticeSpace(
        shape,
        spacing=tuple(length / count for length, count in zip(size, shape, strict=True)),
        discretization='spectral',
        symmetry=dict.fromkeys(states, (None, 'odd')) if walls else None,
    )
    omega = 0.0 if vorticity is None else np.asarray(vorticity, dtype=float).ravel()
    flow: Element
    f = 0.0 if forcing is None else np.asarray(forcing, dtype=float).ravel()
    if buoyancy is None:
        flow = VorticityElement('flow', omega=omega, space=space)
    else:
        theta = 0.0 if temperature is None else np.asarray(temperature, dtype=float).ravel()
        flow = BoussinesqElement('flow', omega=omega, theta=theta, space=space)
    interactions = _get_flow_interactions(nu, buoyancy, f)
    return System(label, elements=[flow], interactions=interactions, solver=solver, solver_params=solver_params)


class DecayingTurbulenceSystem(BaseSystem):
    """Decaying two-dimensional turbulence from a random vorticity field.

    The field lies on a periodic square of side 2 pi.

    Energy flows to large scales and enstrophy to small scales, where viscosity removes it, so vortices merge while the
    enstrophy decays faster than the energy. The system has the vorticity `flow.omega`.

    `simulate()` runs to time 20 in frames 1 apart by default.

    Args:
        shape:
            The number of sites along both axes.

        nu:
            The kinematic viscosity.

        modes:
            The largest wavenumber of the initial vorticity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial vorticity.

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
            The solver of the problem: `'auto'` for exponential steps of 0.05, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Kraichnan 1967
        - Satz 2022

    Examples:
        >>> from skcomplex.systems.physics.fluids import DecayingTurbulenceSystem
        >>> DecayingTurbulenceSystem(shape=(16, 16)).prepare().simulate(horizon=0).get_values('flow.omega').shape[1]
        256
    """

    _horizon = np.arange(21.0)

    _topics = ('field', 'turbulence', 'spectral', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        nu: float = 0.001,
        modes: int = 6,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DECAYING_TURBULENCE_SOLVER,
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
        self.nu = nu
        self.modes = modes

    @staticmethod
    def _smooth_noise(shape: tuple[int, ...], modes: int, random_state: int | np.random.Generator | None) -> Array:
        """Return random values with only the Fourier modes below a wavenumber.

        The values are scaled to unit largest value.
        """
        rng = check_random_state(random_state)
        spectrum = np.fft.rfftn(rng.standard_normal(shape))
        frequencies = np.meshgrid(
            *[np.abs(np.fft.fftfreq(size, d=1.0 / size)) for size in shape[:-1]],
            np.fft.rfftfreq(shape[-1], d=1.0 / shape[-1]),
            indexing='ij',
        )
        spectrum[np.sqrt(sum(item**2 for item in frequencies)) > modes] = 0
        values = np.fft.irfftn(spectrum, s=shape, axes=range(len(shape)))
        return values / np.abs(values).max()

    def _build_system(self) -> System:
        """Return the system of a random vorticity field that decays."""
        shape = tuple(self.shape)
        vorticity = 5 * self._smooth_noise(shape, self.modes, self.random_state)
        return incompressible_flow(
            shape,
            nu=self.nu,
            vorticity=vorticity,
            label=self.label,
        )


class RayleighBenardSystem(BaseSystem):
    """Rayleigh-Bénard convection between free-slip walls.

    The convection starts from a small perturbation of the critical mode.

    The layer has height 1 and width `2 sqrt(2)`, the wavelength of the critical mode, and convection sets in above `Ra
    = 27 pi^4 / 4`, about 657.5. The lattice holds twice the layer's height with odd states, which gives the free-slip
    walls. The default step `SplitSolver(method='etdrk4', dt=0.005)` is stable up to about `Ra = 4000`, and faster
    convection needs a smaller step, such as `SplitSolver(method='etdrk4', dt=0.0025)` at `Ra = 5000`. The system has
    the vorticity `flow.omega` and the temperature departure `flow.theta`.

    `simulate()` runs to time 10 in frames 0.5 apart by default.

    Args:
        Ra:
            The Rayleigh number.

        Pr:
            The Prandtl number.

        shape:
            The number of sites along the width and twice the height.

        amplitude:
            The amplitude of the initial temperature perturbation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for exponential steps of 0.005, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Rayleigh 1916
        - Chandrasekhar 1961
        - Mihailović et al. 2023

    Examples:
        >>> from skcomplex.systems.physics.fluids import RayleighBenardSystem
        >>> [interaction.label for interaction in RayleighBenardSystem(Ra=500.0).prepare().system_.interactions]
        ['advection', 'viscosity', 'buoyancy', 'convection', 'conduction']
    """

    _horizon = np.arange(21) * 0.5

    _topics = ('field', 'convection', 'instability', 'spectral', 'pde')

    def __init__(
        self,
        *,
        Ra: float = 1000.0,
        Pr: float = 1.0,
        shape: Sequence[int] = (32, 32),
        amplitude: float = 0.001,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = RAYLEIGH_BENARD_SOLVER,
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
        self.Ra = Ra
        self.Pr = Pr
        self.shape = shape
        self.amplitude = amplitude

    def _build_system(self) -> System:
        """Return the system of convection between free-slip walls from a small perturbation of the critical mode."""
        width, height = 2 * math.sqrt(2), 2.0
        x = (np.arange(self.shape[0]) * width / self.shape[0])[:, None]
        z = (np.arange(self.shape[1]) * height / self.shape[1])[None, :]
        temperature = self.amplitude * np.cos(math.pi / math.sqrt(2) * x) * np.sin(math.pi * z)
        return incompressible_flow(
            self.shape,
            (width, height),
            buoyancy={'Ra': self.Ra, 'Pr': self.Pr},
            walls=True,
            temperature=temperature,
            label=self.label,
        )


class BurgersSystem(BaseSystem):
    """The inviscid Burgers equation on a periodic interval of length 2 pi.

    Its sine steepens into a shock.

    The cells hold averages updated by MUSCL reconstruction with a minmod limiter and Rusanov fluxes, so the total is
    conserved and the shock forms no new extrema. The shock forms at time `1 / amplitude`. The system has the velocity
    `line.u`.

    `simulate()` runs to time 2 in frames 0.1 apart by default.

    Args:
        n_cells:
            The number of cells.

        mean:
            The mean of the initial wave.

        amplitude:
            The amplitude of the initial wave.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for strong stability preserving Runge-Kutta steps, the name of a solver,
            or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Burgers 1948
        - LeVeque 2002

    Examples:
        >>> from skcomplex.systems.physics.fluids import BurgersSystem
        >>> BurgersSystem(n_cells=16).prepare().simulate(horizon=0).get_values('line.u').shape[1]
        16
    """

    _horizon = np.arange(21) * 0.1

    _topics = ('field', 'shocks', 'conservation law', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        mean: float = 1.5,
        amplitude: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FINITE_VOLUME_SOLVER,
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
        self.n_cells = n_cells
        self.mean = mean
        self.amplitude = amplitude

    def _build_system(self) -> System:
        """Return the system of a sine that steepens into a shock."""
        spacing = 2 * math.pi / self.n_cells
        centers = (np.arange(self.n_cells) + 0.5) * spacing
        space = LatticeSpace(self.n_cells, spacing=spacing, discretization='finite-volume')
        return System(
            self.label,
            elements=[BurgersElement('line', u=self.mean + self.amplitude * np.sin(centers), space=space)],
            interactions=[
                Interaction(
                    'transport',
                    roles={'target': 'line'},
                    laws=lambda s: [RateLaw(s.target.u, -divergence([s.target.u**2 / 2]))],
                ),
            ],
        )


class ShallowWaterSystem(BaseSystem):
    """The shallow-water dam break.

    Still water at two depths was separated at the middle by a removed dam.

    A shock runs downstream and a rarefaction upstream, with the depth and the discharge conserved by finite volumes and
    open edges. The system has the depth `channel.h` and the discharge `channel.q`.

    `simulate()` runs to time 0.5 in frames 0.05 apart by default.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the channel.

        upstream:
            The depth upstream of the dam.

        downstream:
            The depth downstream of the dam.

        g:
            The gravitational acceleration.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for strong stability preserving Runge-Kutta steps, the name of a solver,
            or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Stoker 1957
        - LeVeque 2002

    Examples:
        >>> from skcomplex.systems.physics.fluids import ShallowWaterSystem
        >>> float(ShallowWaterSystem(n_cells=10).prepare().system_.elements[0].h[0])
        2.0
    """

    _horizon = np.arange(11) * 0.05

    _topics = ('field', 'waves', 'shocks', 'conservation law', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 400,
        length: float = 10.0,
        upstream: float = 2.0,
        downstream: float = 1.0,
        g: float = 9.81,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FINITE_VOLUME_SOLVER,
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
        self.n_cells = n_cells
        self.length = length
        self.upstream = upstream
        self.downstream = downstream
        self.g = g

    def _build_system(self) -> System:
        """Return the system of still water at two depths released at the middle."""
        depth = np.where(np.arange(self.n_cells) < self.n_cells // 2, self.upstream, self.downstream).astype(float)
        space = LatticeSpace(
            self.n_cells,
            spacing=self.length / self.n_cells,
            boundary={'h': 'zero-flux', 'q': 'zero-flux'},
            discretization='finite-volume',
        )
        channel = ShallowWaterElement('channel', h=depth, q=np.zeros(self.n_cells), space=space)
        mass = Interaction(
            'mass',
            roles={'target': 'channel'},
            laws=lambda s: [RateLaw(s.target.h, -divergence([s.target.q]))],
        )
        momentum = Interaction(
            'momentum',
            roles={'target': 'channel'},
            params={'g': self.g},
            laws=lambda s: [
                RateLaw(s.target.q, -divergence([s.target.q**2 / s.target.h + s.g * s.target.h**2 / 2])),
            ],
        )
        return System(
            self.label,
            elements=[channel],
            interactions=[mass, momentum],
        )
