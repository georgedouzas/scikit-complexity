"""Wind-driven gyres.

The module holds the circulation of a closed ocean basin under a wind stress on the beta plane.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import inverse_helmholtz, partial
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role
from ..common.fields import AdvectionInteraction, DiffusivityInteraction

DOUBLE_GYRE_SOLVER = RungeKuttaSolver(dt=0.4)


class QuasiGeostrophicSiteElement(Element):
    """Sites of a quasi-geostrophic ocean basin.

    Every site holds the relative potential vorticity of the water column at one position.

    A site holds the relative potential vorticity `zeta = laplacian(psi) - psi / Rd**2`, the potential vorticity
    without the planetary part `beta y`, which the deformation radius `Rd` of the stratified water turns into the
    streamfunction `psi`. The interactions of the system hold the deformation radius, the planetary vorticity gradient
    `beta`, the curl of the wind stress, and the viscosity `nu`.

    Args:
        label:
            The label of the basin.

        zeta:
            The initial relative potential vorticity, one value or one per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.oceanography import QuasiGeostrophicSiteElement
        >>> QuasiGeostrophicSiteElement('site', zeta=0.5).zeta
        0.5
    """

    def __init__(self, label: str, *, zeta: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.zeta = zeta


def _get_inversion(zeta: Expression, Rd: Expression) -> Expression:
    """Return the streamfunction of the relative potential vorticity `zeta`, inverted with walls at rest."""
    streamfunction: Expression = inverse_helmholtz(zeta, 1 / Rd, ('fixed', 0))
    return streamfunction


def _get_streamfunction(s: SimpleNamespace) -> Expression:
    """Return the streamfunction of a site, with the deformation radius of the interaction `transport`."""
    return _get_inversion(s.zeta, s.transport.Rd)


class WindStressInteraction(Interaction):
    """Input of vorticity into a basin by the curl of the wind stress.

    The relative potential vorticity `zeta` of every site of the target grows at the curl `curl` of the wind stress at
    the site, `zeta' = curl`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the basin.

        curl:
            The curl of the wind stress, one value per site of the target or one for all.

    Examples:
        >>> from skcomplex.systems.physics.oceanography import WindStressInteraction
        >>> WindStressInteraction('wind', target='basin', curl=0.5).curl
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, curl: Annotated[npt.ArrayLike, PerMember('target')] = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.curl = curl

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the vorticity of the basin to the curl of the wind stress.

        Args:
            context:
                The namespace of the basin, the curl, and the time `t`.
        """
        super()._prepare(context)
        zeta = context.target.zeta
        self.laws_ = [RateLaw(zeta.diff(context.t), context.curl)]


def _get_sites(values: np.ndarray) -> np.ndarray:
    """Return the values of every site, the observed field itself."""
    return np.array(values)


class DoubleGyreSystem(BaseSystem):
    """The quasi-geostrophic double gyre.

    It is the wind-driven circulation of a closed ocean basin.

    The potential vorticity `q = laplacian(psi) - psi / Rd**2 + beta y` of a square basin of side `length` is carried by
    the geostrophic velocity `(-psi_y, psi_x)` of the streamfunction `psi`, driven by the curl of the wind stress
    `-tau0 cos(2 pi y / length)`, and damped by the viscosity `nu`. The state is the relative potential vorticity
    `zeta = q - beta y`, held at zero on the walls for free slip, so that

        zeta_t + divergence(u zeta) = -beta psi_x - tau0 (2 pi / length) sin(2 pi y / length) + nu laplacian(zeta),

    with `psi = inverse_helmholtz(zeta, 1 / Rd, ('fixed', 0))`. In the viscous steady regime the interior follows the
    Sverdrup balance `beta psi_x = curl(tau)`, and the return flow closes in Munk western boundary layers of width `(nu
    / beta) ** (1 / 3)`, so the streamfunction forms a subtropical and a subpolar gyre of opposite sign whose extrema
    lie close to the western wall. The defaults keep the wind weak, so the boundary layers stay viscous rather than
    inertial, and the circulation is steady after a few hundred units of time. The catalog entry streams the
    streamfunction as the observable `psi`. The system has the relative potential vorticity `basin.zeta`.

    `simulate()` runs to time 400 in frames 0.4 apart by default.

    Args:
        n_sites:
            The number of sites along each side of the basin.

        length:
            The side of the basin.

        beta:
            The gradient of the planetary vorticity.

        Rd:
            The deformation radius.

        nu:
            The viscosity.

        tau0:
            The amplitude of the wind stress.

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

    Raises:
        ValidationError:
            The deformation radius is not positive.

    References:
        - Munk 1950
        - arXiv:1910.00583

    Examples:
        >>> from skcomplex.systems.physics.oceanography import DoubleGyreSystem
        >>> DoubleGyreSystem(n_sites=16).prepare().system_.get_params()['transport__Rd']
        1.0
    """

    _horizon = np.arange(1001) * 0.4

    _topics = ('quasi-geostrophic', 'gyre', 'western boundary current', 'field', 'inversion', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 64,
        length: float = 1.0,
        beta: float = 1.0,
        Rd: float = 1.0,
        nu: float = 0.000125,
        tau0: float = 1e-05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('psi', _get_streamfunction, group='basin', kind=_get_sites),),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DOUBLE_GYRE_SOLVER,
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
        self.n_sites = n_sites
        self.length = length
        self.beta = beta
        self.Rd = Rd
        self.nu = nu
        self.tau0 = tau0

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The deformation radius is not positive.
        """
        super()._check()
        if not self.Rd > 0:
            error_msg = f'The deformation radius Rd of {self._get_owner()} is {self.Rd}. Use a positive number.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_velocity(s: SimpleNamespace) -> list[Expression]:
        """Return the geostrophic velocity of a site, `(-psi_y, psi_x)`."""
        streamfunction = _get_inversion(s.target.zeta, s.Rd)
        return [-partial(streamfunction, 1), partial(streamfunction, 0)]

    @staticmethod
    def _get_beta_drift(s: SimpleNamespace) -> Expression:
        """Return the advection of the planetary vorticity, `-beta psi_x`."""
        drift: Expression = -s.beta * partial(_get_inversion(s.target.zeta, s.Rd), 0)
        return drift

    def _build_system(self) -> System:
        """Return the system of the wind-driven circulation of a closed ocean basin."""
        spacing = self.length / self.n_sites
        latitudes = (np.arange(self.n_sites) + 0.5) * spacing
        curl = -self.tau0 * (2 * np.pi / self.length) * np.sin(2 * np.pi * latitudes / self.length)
        basin = QuasiGeostrophicSiteElement(
            'basin',
            zeta=np.zeros(self.n_sites**2),
            space=LatticeSpace((self.n_sites, self.n_sites), spacing=spacing, boundary='fixed'),
        )
        transport = AdvectionInteraction(
            'transport',
            target='basin',
            state='zeta',
            drift=self._get_velocity,
            source=self._get_beta_drift,
            params={'Rd': self.Rd, 'beta': self.beta},
        )
        wind = WindStressInteraction(
            'wind',
            target='basin',
            curl=np.broadcast_to(curl, (self.n_sites, self.n_sites)).ravel(),
        )
        viscosity = DiffusivityInteraction('viscosity', target='basin', state='zeta', coefficient=self.nu)
        return System(
            self.label,
            elements=[basin],
            interactions=[transport, wind, viscosity],
        )
