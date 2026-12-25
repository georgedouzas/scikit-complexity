"""
# Active System B+

Active particles that slow down where they crowd separate into a dense liquid and a dilute vapour, like a passive
mixture. Active System B+ adds the two lowest-order currents that no free energy gives. With them, the Ostwald ripening
of vapour bubbles in the liquid reverses: small bubbles take vapour from large ones, so the bubbles stop coarsening
at a finite size. The image shows the density at the end of the run: a yellow liquid holding many dark purple bubbles
of about the same size, roughened by the conserved noise.
"""

# %%
# The example builds `ActiveSystemBSystem` on a periodic square of 64 sites with unit spacing, at the mean
# density 0.4, with the active terms `lam = 1` and `zeta = 4` and the noise temperature `D = 0.05`. The catalog
# defaults integrate it with Euler-Maruyama on the Numba backend, and the default blueprint shows the density as an
# image, one frame every 30 time units.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import spectrum
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw
from skcomplex.components.laws.utils import divergence, gradient, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

ACTIVE_SYSTEM_B_SOLVER = SDESolver(dt=0.02)


class ActiveScalarElement(Element):
    """Sites of a conserved scalar field `phi`, such as the density of active particles.

    Args:
        label:
            The label of the field.

        phi:
            The initial field, one value per site or shared.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, phi: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.phi = phi


class ActiveCahnHilliardInteraction(Interaction):
    """Cahn-Hilliard dynamics of a conserved field with active currents, Active System B+.

    The field follows `phi_t = laplacian(mu) - div(zeta laplacian(phi) grad phi) + div(sqrt(2 D) eta)`, with the
    chemical potential `mu = -phi + phi^3 - kappa laplacian(phi) + lam |grad phi|^2`. The active terms `lam` and `zeta`
    break the detailed balance of the Cahn-Hilliard equation, and a large `zeta` reverses Ostwald ripening. It is the
    density of swimming bacteria or of self-propelled colloids that cluster.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the field `phi`.

        kappa:
            The stiffness of the interfaces.

        lam:
            The active term of the chemical potential.

        zeta:
            The active current.

        D:
            The strength of the conserved noise.
    """

    _law_classes = (NoiseLaw, RateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        kappa: Annotated[float, RealSet.open(0, oo)] = 1.0,
        lam: float = 1.0,
        zeta: float = 4.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.kappa = kappa
        self.lam = lam
        self.zeta = zeta
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the conserved rate and the conserved noise of the field of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        phi = s.target.phi
        slope = gradient(phi)
        potential = -phi + phi**3 - s.kappa * laplacian(phi) + s.lam * sum(item**2 for item in slope)
        active = [s.zeta * laplacian(phi) * item for item in slope]
        self.laws_ = [
            DynamicLaw(target=phi.diff(s.t), rate=laplacian(potential) - divergence(active)),
            DynamicLaw(target=phi, noise=sqrt(2 * s.D), noise_params={'conserved': True}),
        ]


class ActiveSystemBSystem(BaseSystem):
    """Active System B+, the conserved field theory of the density of active particles.

    The density `phi` follows `phi_t = laplacian(mu) - div(zeta laplacian(phi) grad(phi)) + div(sqrt(2 D) eta)`, with
    the chemical potential `mu = -phi + phi^3 - kappa laplacian(phi) + lam |grad(phi)|^2` and a conserved white noise
    `eta`, Equation 4 of Fodor, Jack, and Cates with unit mobility. The terms `lam` and `zeta` are the lowest-order
    active currents that no free energy gives. With `zeta = 0` it is Active System B, where `lam` shifts the coexisting
    densities and the phases still coarsen. With `lam = 1`, `zeta = 4`, and a majority of the dense phase, the Ostwald
    ripening of the dilute bubbles reverses, so they stop growing at a finite size, a microphase separation. The noise
    conserves the total of `phi`, so its mean stays fixed. The lattice has unit spacing, and an explicit step must stay
    below about 1/32. The system has the field `fluid.phi`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        mean:
            The mean of `phi`, which the dynamics conserve.

        kappa:
            The stiffness of the interfaces.

        lam:
            The active term `lam |grad(phi)|^2` of the chemical potential.

        zeta:
            The active current `zeta laplacian(phi) grad(phi)`.

        D:
            The temperature of the conserved noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial noise of amplitude 0.05 around the mean.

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
        - Fodor, Jack, and Cates 2022
        - Wittkowski et al. 2014
        - Tjhung, Nardini, and Cates 2018
    """

    _topics = (
        'field',
        'active matter',
        'phase separation',
        'microphase separation',
        'conserved noise',
        'system b',
        'spde',
    )

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        mean: float = 0.4,
        kappa: float = 1.0,
        lam: float = 1.0,
        zeta: float = 4.0,
        D: float = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ACTIVE_SYSTEM_B_SOLVER,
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
        self.mean = mean
        self.kappa = kappa
        self.lam = lam
        self.zeta = zeta
        self.D = D

    def _build_system(self) -> System:
        """Return the system of Active System B+, the conserved field theory of the density of active particles."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        phi = self.mean + 0.05 * rng.uniform(-1.0, 1.0, shape)
        currents = ActiveCahnHilliardInteraction(
            'currents',
            target='fluid',
            kappa=self.kappa,
            lam=self.lam,
            zeta=self.zeta,
            D=self.D,
        )
        return System(
            self.label,
            elements=[ActiveScalarElement('fluid', phi=phi.ravel(), space=LatticeSpace(shape))],
            interactions=[currents],
            backend=NumbaBackend(),
        )


SYSTEM = 'active_system_b'

system = ActiveSystemBSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    system.set_params(backend=NumbaBackend())
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(51) * 30, observers=[observer])
)

# %%
# Arrested coarsening
# -------------------
# The domain size is `2 pi / <k>`, from the mean wavenumber of the structure factor. In passive System B it grows
# without bound as `t^(1/3)`, the Lifshitz-Slyozov law. With reverse Ostwald ripening it should rise while the bubbles
# form and then level off well below the `t^(1/3)` curve through its early values. The noise is the divergence of a
# random flux, so the mean density should stay at its initial value to rounding.

phi = trajectory.get_lattice('fluid.phi')
times = trajectory.times
sizes = []
for field in phi[1:]:
    factor = spectrum(field - field.mean(), kind='structure-factor')
    sizes.append(2 * np.pi * factor.power.sum() / (factor.wavenumbers * factor.power).sum())
sizes = np.array(sizes)
early = np.searchsorted(times[1:], 300.0)

fig, (growth, mean) = plt.subplots(1, 2, figsize=(10, 4))
growth.loglog(times[1:], sizes, 'o', markersize=3, label='domain size')
growth.loglog(times[1:], sizes[early] * (times[1:] / times[1:][early]) ** (1 / 3), 'k--', label='t^(1/3)')
growth.set_xlabel('time')
growth.set_ylabel('domain size 2 pi / <k>')
growth.set_title(f'Bubbles stop growing at size {sizes[-1]:.0f}')
growth.legend()
mean.plot(times, phi.mean(axis=(1, 2)) - phi[0].mean())
mean.set_xlabel('time')
mean.set_ylabel('change of the mean density')
mean.set_title('The conserved noise keeps the mean')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The field keeps its mean under the conserved noise and
# separates into two phases, and activity reverses Ostwald ripening: without it the small bubble dissolves into the
# large one, and with `zeta = 4` it grows at the expense of the large one.


def _bubble_areas(zeta):
    """Return the areas of a small and a large bubble of the dilute phase, after relaxation and at the end."""
    rows, columns = np.indices((24, 48))
    bubbles = (np.hypot(rows - 12, columns - 12) < 4) | (np.hypot(rows - 12, columns - 36) < 7)
    fluid = ActiveScalarElement('fluid', phi=np.where(bubbles, -1.0, 1.0).ravel(), space=LatticeSpace((24, 48)))
    currents = ActiveCahnHilliardInteraction('currents', target='fluid', zeta=zeta, D=0.0)
    run = System(elements=[fluid], interactions=[currents]).prepare().simulate(horizon=np.arange(0.0, 301.0, 50.0))
    phi = run.get_lattice('fluid.phi')[[1, -1]] < 0
    return phi[:, :, :24].sum(axis=(1, 2)), phi[:, :, 24:].sum(axis=(1, 2))


check_system(ActiveSystemBSystem(backend=NumbaBackend(), random_state=0))
phi = ActiveSystemBSystem(shape=(32, 32), random_state=0).prepare().simulate(horizon=np.arange(0.0, 301.0, 50.0))
phi = phi.get_lattice('fluid.phi')
np.testing.assert_allclose(phi.mean(axis=(1, 2)), phi[0].mean(), rtol=1e-9)
assert phi[-1].max() > 0.9
assert phi[-1].min() < -0.9
(small_start, small_end), (large_start, large_end) = _bubble_areas(0.0)
assert small_end == 0
assert large_end > large_start
(small_start, small_end), (large_start, large_end) = _bubble_areas(4.0)
assert small_end > small_start
assert large_end < large_start
