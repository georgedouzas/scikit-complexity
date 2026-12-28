"""
# Directed percolation Langevin field

An active density fed by an energy field sits slightly above its absorbing-state transition. Its multiplicative noise
vanishes where the density does, so activity survives in shifting patches that spread, merge, and die out. The view
shows the active density on a 64 x 64 lattice, small bright patches of activity scattered over dark regions near the
absorbing state.
"""

# %%
# The example builds `DirectedPercolationLangevinSystem` with the energy `nu = 1.05`, slightly above the threshold
# `nu_c = 1` of the growth rate `a + b nu` with `a = -1` and `b = 1`, and with the noise amplitude `e = 0.5`. Without
# drive and dissipation the energy stays fixed, so it is the control parameter. The Euler-Maruyama solver of the catalog
# integrates the noise. The default blueprint puts the view of the active density `rho` first, with the energy beside
# it.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import sqrt

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

DIRECTED_PERCOLATION_LANGEVIN_SOLVER = SDESolver(dt=0.01)


class ActiveFieldElement(Element):
    """Sites of the Langevin equation of directed percolation with a conserved field.

    Every site has an activity `rho` and a field `nu`. `ActivePercolationInteraction` grows, saturates, spreads, and
    shakes the activity, and feeds and drains the field.

    Args:
        label:
            The label of the site or the field.

        rho:
            The initial activity, or one value per site.

        nu:
            The initial field, or one value per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        rho: object = 0.5,
        nu: object = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.nu = nu


class ActivePercolationInteraction(Interaction):
    """Directed percolation of an activity fed by a conserved field.

    The activity follows `rho_t = (a + b nu) rho - c rho^2 + d laplacian(rho) + e sqrt(rho) eta`, and the field
    follows `nu_t = laplacian(nu) + f - g rho`. Both stay nonnegative.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose values are `rho` and `nu`.

        a:
            The linear growth rate of the activity.

        b:
            The growth of the activity per unit of the field.

        c:
            The saturation of the activity.

        d:
            The diffusion coefficient of the activity.

        e:
            The amplitude of the noise.

        f:
            The input of the field.

        g:
            The consumption of the field by the activity.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = -1.0,
        b: float = 1.0,
        c: float = 1.0,
        d: float = 1.0,
        e: float = 0.2,
        f: float = 0.0,
        g: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f
        self.g = g

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates, the noise, and the bounds of the activity and the field.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        rho, nu = s.get_value(f'{self.target}.rho'), s.get_value(f'{self.target}.nu')
        self.laws_ = [
            DynamicLaw(
                target=rho.diff(t),
                rate=(s.get_value('a') + s.get_value('b') * nu) * rho
                - s.get_value('c') * rho**2
                + s.get_value('d') * laplacian(rho),
            ),
            DynamicLaw(target=rho, noise=s.get_value('e') * sqrt(rho)),
            DynamicLaw(target=nu.diff(t), rate=laplacian(nu) + s.get_value('f') - s.get_value('g') * rho),
            DynamicLaw(target=rho, update=(rho + abs(rho)) / 2),
            DynamicLaw(target=nu, update=(nu + abs(nu)) / 2),
        ]


class DirectedPercolationLangevinSystem(BaseSystem):
    """The Langevin field theory of an absorbing-state transition.

    An active density is fed by an energy field.

    The active density `rho` grows at the local rate `a + b nu`, saturates through `-c rho^2`, spreads with the
    diffusivity `d`, and fluctuates with the multiplicative noise `e sqrt(rho)`, which vanishes in the absorbing state
    `rho = 0`. The energy field `nu` diffuses, gains the drive `f`, and loses the dissipation `g rho`, so `rho_t = (a +
    b nu) rho - c rho^2 + d laplacian(rho) + e sqrt(rho) xi` and `nu_t = laplacian(nu) + f - g rho` (Tian et al., Eqs.
    3-4). Both fields stay nonnegative. Without drive and dissipation the energy is a fixed control parameter: below the
    threshold `nu_c = -a / b` activity dies out, and above it the density settles near `(a + b nu) / c`. The system has
    the activity `neurons.rho` and the energy `neurons.nu`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        a:
            The bare growth rate of the activity.

        b:
            The gain of the growth rate per unit of energy.

        c:
            The saturation of the activity.

        d:
            The diffusivity of the activity.

        e:
            The amplitude of the multiplicative noise.

        f:
            The drive of the energy.

        g:
            The dissipation of the energy per unit of activity.

        energy:
            The initial energy at every site.

        density:
            The mean initial activity, drawn uniformly between 0 and twice this value.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial activity.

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
        - Tian et al. 2022
        - Henkel, Hinrichsen, and Lübeck 2008
        - Bonachela and Muñoz 2009
    """

    _topics = ('field', 'absorbing state', 'directed percolation', 'multiplicative noise', 'spde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        a: float = -1.0,
        b: float = 1.0,
        c: float = 1.0,
        d: float = 1.0,
        e: float = 0.2,
        f: float = 0.0,
        g: float = 0.0,
        energy: float = 1.2,
        density: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DIRECTED_PERCOLATION_LANGEVIN_SOLVER,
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
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f
        self.g = g
        self.energy = energy
        self.density = density

    def _build_system(self) -> System:
        """Return the system of the activity and the energy on a periodic lattice."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        neurons = ActiveFieldElement(
            'neurons',
            rho=rng.uniform(0.0, 2 * self.density, shape).ravel(),
            nu=np.full(int(np.prod(shape)), self.energy),
            space=LatticeSpace(shape),
        )
        percolation = ActivePercolationInteraction(
            'percolation',
            target='neurons',
            a=self.a,
            b=self.b,
            c=self.c,
            d=self.d,
            e=self.e,
            f=self.f,
            g=self.g,
        )
        return System(
            self.label,
            components=[neurons, percolation],
        )


SYSTEM = 'directed_percolation_langevin'

system = DirectedPercolationLangevinSystem(energy=1.05, e=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='neurons/rho', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(101.0))

# %%
# The absorbing transition
# ------------------------
# In mean field the stationary density is `(a + b nu) / c`, so it is zero up to `nu_c = 1` and grows linearly above
# it (Tian et al., Eqs. 5-10). The stationary density of short runs on a 16 x 16 lattice should vanish below the
# threshold and follow the mean-field line above it, rounded near the threshold by the fluctuations.

energies = np.linspace(0.6, 1.8, 13)
densities = []
for energy in energies:
    run = DirectedPercolationLangevinSystem(shape=(16, 16), energy=energy).prepare().simulate(horizon=np.arange(41.0))
    densities.append(np.asarray(run.get_values('neurons.rho'))[-10:].mean())

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(energies, densities, 'o', label='Langevin field, 16 x 16')
ax.plot(energies, np.maximum(energies - 1.0, 0.0), 'k--', label='mean field (a + b nu) / c')
ax.axvline(1.0, color='gray', linewidth=0.8, linestyle=':')
ax.set_xlabel('energy nu')
ax.set_ylabel('stationary active density')
ax.set_title('Activity vanishes below nu_c = 1')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the stationary activity vanishes below the threshold
# energy 1 and grows above it as `nu - 1`.


def _stationary_density(energy):
    """Return the late mean activity of the directed percolation field at a fixed energy."""
    field = DirectedPercolationLangevinSystem(shape=(16, 16), energy=energy, random_state=0)
    return float(np.asarray(field.prepare().simulate(horizon=40).get_values('neurons.rho'))[-10:].mean())


check_system(DirectedPercolationLangevinSystem(energy=1.05, e=0.5, random_state=0))
below = [_stationary_density(energy) for energy in (0.5, 0.8)]
above = [_stationary_density(energy) for energy in (1.4, 1.8)]
assert max(below) < 0.01
assert above[0] < above[1]
np.testing.assert_allclose(above, [0.4, 0.8], atol=0.06)
