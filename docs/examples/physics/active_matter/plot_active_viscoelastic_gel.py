"""
# Active viscoelastic gel

Contractile cells pull on the gel around them with a stress that grows with their density, and the gel drags them along.
Above a threshold of contractility, this feedback beats their diffusion, and a nearly uniform density concentrates into
peaks. The gel has no inertia, so its velocity solves a force balance at every step.
"""

# %%
# The example builds `ActiveViscoelasticGelSystem` on a periodic line of length 10 in 128 sites, around the density 1,
# with `c Ta'(c) = 1` above `gamma D = 0.1`. The catalog entry solves the force balance with `inverse_helmholtz` and
# streams the velocity as an observable, and the default blueprint shows the history of the density.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.fields import DiffusivityInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, inverse_helmholtz, partial
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

ACTIVE_VISCOELASTIC_GEL_SOLVER = RungeKuttaSolver(dt=0.005)


class ContractileGelSiteElement(Element):
    """Sites of a one-dimensional active viscoelastic gel.

    Every site has the density of contractile cells and the gel displacement.

    A site holds the density `c` of the cells and the displacement `u` of a Kelvin-Voigt gel. The stiffness, the
    viscosity, the friction against the substrate and the active stress of the cells are constants of the interaction
    that moves the gel, such as `stress` of `ActiveViscoelasticGelSystem`.

    Args:
        label:
            The label of the gel.

        c:
            The initial density of the cells, one value per site or one for all.

        u:
            The initial displacement of the gel, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        c: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        u: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.c = c
        self.u = u


def _get_velocity(gel: SimpleNamespace, stress: SimpleNamespace) -> Expression:
    """Return the velocity of a gel from its sites and the constants of its stress.

    The velocity solves `(gamma - eta d_xx) v = d_x (E d_x u + T0 c / (c + c_sat))`.
    """
    active = stress.E * partial(gel.u, 0) + stress.T0 * gel.c / (gel.c + stress.c_sat)
    velocity: Expression = inverse_helmholtz(-partial(active, 0) / stress.eta, sqrt(stress.gamma / stress.eta))
    return velocity


def _get_gel_velocity(s: SimpleNamespace) -> Expression:
    """Return the velocity at a site of the gel, with the constants of the interaction `stress`."""
    return _get_velocity(s, s.stress)


def _get_sites(values: np.ndarray) -> np.ndarray:
    """Return the values of every site, the observed field itself."""
    return np.array(values)


class ActiveViscoelasticGelSystem(BaseSystem):
    """A one-dimensional active viscoelastic gel.

    Contractile cells concentrate by dragging the gel.

    On a periodic line, the density `c` of the cells and the displacement `u` of a Kelvin-Voigt gel follow

        c_t + (v c)_x = D c_xx,    u_t = v,    (gamma - eta d_xx) v = d_x (E u_x + Ta(c)),

    with the active stress `Ta(c) = T0 c / (c + c_sat)`. The force balance holds at every step, as the modified
    Helmholtz inversion of the stress gradient with the screening `sqrt(gamma / eta)`. Without stiffness the uniform
    state loses stability at long wavelengths above the contractile threshold `c Ta'(c) > gamma D`, and the density
    concentrates into peaks. The source leaves the active stress open, and the saturating one keeps the peaks finite.
    The catalog entry streams the velocity as the observable `v`. The system has the density `gel.c` and the
    displacement `gel.u`.

    Args:
        n_sites:
            The number of sites.

        length:
            The length of the line.

        density:
            The mean density of the cells.

        perturbation:
            The standard deviation of the initial density around its mean.

        D:
            The diffusion coefficient of the cells.

        gamma:
            The friction of the gel with the substrate.

        eta:
            The viscosity of the gel.

        E:
            The stiffness of the gel.

        T0:
            The largest active stress of the cells.

        c_sat:
            The density at which the active stress is half its largest value.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial density.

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
            The solver of the problem: `'auto'` for Runge-Kutta steps of 0.005, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Brauns and Marchetti 2024
        - arXiv:2306.08868
    """

    _topics = ('active gel', 'contractile', 'viscoelastic', 'field', 'inversion', 'pattern formation', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 128,
        length: float = 10.0,
        density: float = 1.0,
        perturbation: float = 0.01,
        D: float = 0.1,
        gamma: float = 1.0,
        eta: float = 1.0,
        E: float = 0.1,
        T0: float = 4.0,
        c_sat: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('v', _get_gel_velocity, group='gel', kind=_get_sites),),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ACTIVE_VISCOELASTIC_GEL_SOLVER,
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
        self.density = density
        self.perturbation = perturbation
        self.D = D
        self.gamma = gamma
        self.eta = eta
        self.E = E
        self.T0 = T0
        self.c_sat = c_sat

    @staticmethod
    def _get_stress_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the rate of the displacement, the velocity, and the transport of the cells in it."""
        stress = SimpleNamespace(**{name: s.get_value(name) for name in ('gamma', 'eta', 'E', 'T0', 'c_sat')})
        velocity = _get_velocity(s.get_value('gel'), stress)
        return [
            DynamicLaw(target=s.get_value('gel.u', order=1), rate=velocity),
            DynamicLaw(target=s.get_value('gel.c'), rate=-divergence([velocity * s.get_value('gel.c')])),
        ]

    def _build_system(self) -> System:
        """Return the system of contractile cells that concentrate by dragging the gel."""
        rng = check_random_state(self.random_state)
        gel = ContractileGelSiteElement(
            'gel',
            c=self.density + self.perturbation * rng.standard_normal(self.n_sites),
            u=0.0,
            space=LatticeSpace(self.n_sites, spacing=self.length / self.n_sites),
        )
        stress = Interaction(
            'stress',
            constants={'gamma': self.gamma, 'eta': self.eta, 'E': self.E, 'T0': self.T0, 'c_sat': self.c_sat},
            laws=self._get_stress_laws,
        )
        diffusion = DiffusivityInteraction('diffusion', target='gel', state='c', coefficient=self.D)
        return System(self.label, components=[gel, stress, diffusion])


SYSTEM = 'active_viscoelastic_gel'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    ActiveViscoelasticGelSystem(random_state=0).prepare().simulate(horizon=np.arange(301) * 0.1, observers=[observer])
)

# %%
# Concentration and force balance
# -------------------------------
# The largest density should rise far above 1 while the total stays fixed, and the cells should flow toward the peak.
# Applying `gamma - eta d_xx` to the streamed velocity should return the gradient of the stress to rounding.

density = trajectory.get_lattice('gel.c')
displacement = trajectory.get_lattice('gel.u')
velocity = np.asarray(trajectory.get_values('v'))
spacing = 10 / 128
centers = (np.arange(128) + 0.5) * spacing


def central(field):
    """Return the central difference of a field along the line."""
    return (np.roll(field, -1, axis=-1) - np.roll(field, 1, axis=-1)) / (2 * spacing)


stress = 0.1 * central(displacement) + 4.0 * density / (density + 1.0)
second = (np.roll(velocity, -1, axis=-1) - 2 * velocity + np.roll(velocity, 1, axis=-1)) / spacing**2
residual = np.abs(velocity - second - central(stress)).max()

fig, (growth, profile) = plt.subplots(1, 2, figsize=(10, 4))
growth.semilogy(trajectory.times, np.ptp(density, axis=1))
growth.set_xlabel('time')
growth.set_ylabel('range of the density')
growth.set_title(f'Force balance holds within {residual:.0e}')
profile.plot(centers, density[-1], label='density')
profile.plot(centers, velocity[-1], label='velocity')
profile.set_xlabel('position')
profile.set_title('The gel flows toward the peak')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Above the contractile threshold the cells concentrate into
# peaks while the velocity solves the force balance `(gamma - eta d_xx) v = d_x (E u_x + Ta(c))` at every step, below
# it a perturbation decays, and the velocity reads the stiffness set after the build.


def _force_balance_residual(density, displacement, velocity, spacing, stiffness=0.1):
    """Return the largest residual of the force balance on the stencils of the field."""

    def central(field):
        return (np.roll(field, -1, axis=-1) - np.roll(field, 1, axis=-1)) / (2 * spacing)

    stress = stiffness * central(displacement) + 4.0 * density / (density + 1.0)
    second = (np.roll(velocity, -1, axis=-1) - 2 * velocity + np.roll(velocity, 1, axis=-1)) / spacing**2
    return np.abs(velocity - second - central(stress)).max()


def _fields(run):
    """Return the density, the displacement, and the velocity of a run."""
    return tuple(np.asarray(run.get_values(name)) for name in ('gel.c', 'gel.u', 'v'))


check_system(ActiveViscoelasticGelSystem(random_state=0))
density, displacement, velocity = _fields(
    ActiveViscoelasticGelSystem(random_state=0).prepare().simulate(horizon=np.arange(301) * 0.1),
)
assert density[-1].max() > 3.0
assert density[-1].min() > 0.0
assert abs(density[-1].sum() - density[0].sum()) < 1e-9
assert np.abs(velocity).max() > 0.1
assert _force_balance_residual(density, displacement, velocity, 10.0 / 128) < 1e-10
uniform = ActiveViscoelasticGelSystem(T0=0.2, random_state=0).prepare().simulate(horizon=np.arange(301) * 0.1)
uniform = np.asarray(uniform.get_values('gel.c'))
assert np.ptp(uniform[-1]) < np.ptp(uniform[0])
built = ActiveViscoelasticGelSystem(n_sites=32, random_state=0).prepare().system_.set_params(stress__E=0.5).prepare()
density, displacement, velocity = _fields(built.simulate(horizon=np.array([0.0, 0.1, 0.2])))
assert _force_balance_residual(density, displacement, velocity, 10.0 / 32, stiffness=0.5) < 1e-10
