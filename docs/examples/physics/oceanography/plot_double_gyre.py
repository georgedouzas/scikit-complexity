"""
# Quasi-geostrophic double gyre

A steady wind over a closed basin on the beta plane spins up two gyres of opposite sign. In the interior the Sverdrup
balance sets the flow, and the return flow closes in narrow boundary layers along the western wall, the viscous system
of currents such as the Gulf Stream. The state is the potential vorticity, inverted into a streamfunction at each step.
"""

# %%
# The example builds `DoubleGyreSystem` on a square basin of 64 by 64 sites with walls, in its viscous steady
# regime, and integrates it with RK4 for 400 time units. The catalog entry streams the streamfunction as the observable
# `psi`, and the default blueprint shows it as an image.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.fft
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from shared.physics.fields import AdvectionInteraction, DiffusivityInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import inverse_helmholtz, partial
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend, NumpyBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role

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
    """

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


SYSTEM = 'double_gyre'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=50)
trajectory = DoubleGyreSystem(random_state=0).prepare().simulate(horizon=np.arange(1001) * 0.4, observers=[observer])

# %%
# Western intensification
# -----------------------
# The streamfunction should be positive in the southern half and negative in the northern one, with its extrema near the
# western wall. Along the central latitude of each gyre, it should follow the Sverdrup balance `beta psi_x = curl(tau)`
# away from the boundary layer.

psi = np.asarray(trajectory.get_values('psi'))[-1].reshape(64, 64)
positions = (np.arange(64) + 0.5) / 64
sverdrup = 1e-5 * 2 * np.pi * np.sin(2 * np.pi * positions[16]) * (1 - positions)

fig, (field, section) = plt.subplots(1, 2, figsize=(10, 4))
limit = np.abs(psi).max()
image = field.imshow(psi.T, origin='lower', extent=(0, 1, 0, 1), cmap='RdBu_r', vmin=-limit, vmax=limit)
fig.colorbar(image, ax=field, label='streamfunction')
field.set_xlabel('longitude')
field.set_ylabel('latitude')
field.set_title('Two gyres with western boundary currents')
section.plot(positions, psi[:, 16], label='streamfunction')
section.plot(positions, sverdrup, 'k--', label='Sverdrup balance')
section.set_xlabel('longitude at the centre of the southern gyre')
section.set_ylabel('streamfunction')
section.set_title('The interior follows the Sverdrup balance')
section.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. After 400 time units the wind has spun up two gyres of
# opposite sign whose extrema lie against the western wall, the interior follows the Sverdrup balance within 10
# percent and has settled, one rate solves for the streamfunction once, and the vorticity at rest grows at the curl of
# the wind, set per site after the build.

check_system(DoubleGyreSystem(random_state=0))
spun_up = DoubleGyreSystem(random_state=0).prepare().simulate(horizon=np.arange(1001) * 0.4)
frames = np.asarray(spun_up.get_values('psi'))
psi, earlier = frames[-1].reshape(64, 64), frames[-11].reshape(64, 64)
cells = (np.arange(64) + 0.5) / 64
south, north = psi[:, :32], psi[:, 32:]
assert south.max() > 0 > north.min()
assert np.abs(south).max() == south.max()
assert np.abs(north).max() == -north.min()
for half in (south, north):
    column, _ = np.unravel_index(np.argmax(np.abs(half)), half.shape)
    assert cells[column] < 0.2
interior = (cells > 0.4) & (cells < 0.8)
for row in (16, 48):
    sverdrup = 1e-5 * 2 * np.pi * np.sin(2 * np.pi * cells[row]) * (1 - cells)
    assert np.abs(psi[interior, row] - sverdrup[interior]).max() / np.abs(sverdrup[interior]).max() < 0.1
assert np.abs(psi - earlier).max() < 1e-3 * np.abs(psi).max()

solves = []
transform = scipy.fft.dstn
scipy.fft.dstn = lambda *args, **kwargs: solves.append(1) or transform(*args, **kwargs)
try:
    problem = DoubleGyreSystem(n_sites=16, backend=NumpyBackend()).prepare().system_._problem
    problem.drift(0.0, problem.initial_state, problem.initial_parameters)
finally:
    scipy.fft.dstn = transform
assert len(solves) == 1

built = DoubleGyreSystem(n_sites=4, backend=NumpyBackend()).prepare().system_
curl = np.arange(16.0)
problem = built.set_params(wind__curl=curl).prepare()._problem
rates = problem.drift(0.0, problem.initial_state, problem.initial_parameters)
entry = problem.states.get_entry('basin.zeta')
np.testing.assert_allclose(rates[entry.start : entry.start + 16], curl, atol=1e-12)
