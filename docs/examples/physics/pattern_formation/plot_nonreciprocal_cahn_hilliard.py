"""
# Nonreciprocal Cahn-Hilliard

A demixing field coupled nonreciprocally to a diffusing one cannot settle into still domains: the domains of one
field chase those of the other, so phase separation turns into traveling bands that stop coarsening. The space-time
image shows the demixing field on a periodic line of length 40, one row per saved step with the earliest at the top,
where the domains draw parallel diagonal stripes: they move along the line at a constant speed instead of
coarsening.
"""

# %%
# The example builds `NonreciprocalCahnHilliardSystem` with 128 sites, the purely nonreciprocal coupling `alpha = 0.3`,
# and the diffusivity `D = 0.1` of the second field, above the threshold `alpha > D` of Brauns and Marchetti. Both
# fields start from noise of amplitude 0.01 around the mixed state. The observer saves every frame of 2 time units with
# the default blueprint, whose primary view is the space-time image of `phi`.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.analysis import stability
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state


class NonreciprocalMixtureElement(Element):
    """Site of a mixture with a demixing field `phi` and a diffusing field `psi`.

    Args:
        label:
            The label of the site or the field.

        phi:
            The initial demixing field.

        psi:
            The initial diffusing field.

        space:
            The lattice whose sites hold one site each, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        phi: object = 0.0,
        psi: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.phi = phi
        self.psi = psi


class NonreciprocalCahnHilliardInteraction(Interaction):
    """Cross-diffusion of two conserved fields that couples them nonreciprocally.

    The fields follow `phi_t = laplacian(-phi + phi^3 - kappa laplacian(phi) + (chi + alpha) psi)` and
    `psi_t = laplacian(D psi + (chi - alpha) phi)`. The reciprocal coupling `chi` derives from a free energy, and the
    nonreciprocal coupling `alpha` does not, so above a threshold the demixed domains travel. It is a mixture of active
    colloids, two chemical species that chase each other, or predator and prey that diffuse.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the mixture.

        chi:
            The reciprocal coupling.

        alpha:
            The nonreciprocal coupling.

        D:
            The diffusion coefficient of `psi`.

        kappa:
            The stiffness of the interfaces of `phi`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        chi: float = 0.0,
        alpha: float = 0.3,
        D: float = 0.1,
        kappa: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.chi = chi
        self.alpha = alpha
        self.D = D
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the conserved rates of both fields of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        phi, psi = s.get_value(f'{self.target}.phi'), s.get_value(f'{self.target}.psi')
        potential = (
            -phi + phi**3 - s.get_value('kappa') * laplacian(phi) + (s.get_value('chi') + s.get_value('alpha')) * psi
        )
        self.laws_ = [
            DynamicLaw(target=phi.diff(t), rate=laplacian(potential)),
            DynamicLaw(
                target=psi.diff(t),
                rate=laplacian(s.get_value('D') * psi + (s.get_value('chi') - s.get_value('alpha')) * phi),
            ),
        ]


class NonreciprocalCahnHilliardSystem(BaseSystem):
    """The nonreciprocal Cahn-Hilliard equations.

    A demixing field is coupled to a diffusing one.

    The conserved field `phi` phase separates and the conserved field `psi` diffuses, and they are coupled through
    cross-diffusion, `phi_t = laplacian(-phi + phi^3 - kappa laplacian(phi) + (chi + alpha) psi)` and `psi_t =
    laplacian(D psi + (chi - alpha) phi)`, the minimal system of Brauns and Marchetti. The coupling `chi` is reciprocal
    and `alpha` is not. When `alpha^2 - chi^2` exceeds `D^2`, the unstable band of the dispersion relation of the mixed
    state reaches the propagating modes, and the demixed domains travel instead of coarsening. The system has the
    demixing field `mixture.phi` and the diffusing field `mixture.psi`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        length:
            The side of the domain.

        chi:
            The reciprocal part of the cross-diffusion.

        alpha:
            The nonreciprocal part of the cross-diffusion.

        D:
            The diffusivity of `psi`.

        kappa:
            The stiffness of the interfaces of `phi`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the small random initial fields around the mixed state.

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
        - Brauns and Marchetti 2024
        - Saha, Agudo-Canalejo, and Golestanian 2020
        - Frohoff-Hülsmann 2021
    """

    _topics = ('field', 'conserved', 'nonreciprocal', 'traveling waves', 'phase separation', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (128,),
        length: float = 40.0,
        chi: float = 0.0,
        alpha: float = 0.3,
        D: float = 0.1,
        kappa: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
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
        self.length = length
        self.chi = chi
        self.alpha = alpha
        self.D = D
        self.kappa = kappa

    def _build_system(self) -> System:
        """Return the mixture with small random fields around the mixed state."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        phi = 0.01 * rng.uniform(-1.0, 1.0, shape)
        psi = 0.01 * rng.uniform(-1.0, 1.0, shape)
        space = LatticeSpace(shape, spacing=self.length / shape[0])
        coupling = NonreciprocalCahnHilliardInteraction(
            'coupling',
            target='mixture',
            chi=self.chi,
            alpha=self.alpha,
            D=self.D,
            kappa=self.kappa,
        )
        mixture = NonreciprocalMixtureElement('mixture', phi=phi.ravel(), psi=psi.ravel(), space=space)
        return System(self.label, components=[mixture, coupling])


SYSTEM = 'nonreciprocal_cahn_hilliard'
LENGTH = 40.0

system = NonreciprocalCahnHilliardSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 2, observers=[observer])

# %%
# A propagating unstable band
# ---------------------------
# Around the mixed state, every Fourier mode of wavenumber `q` grows at the rate and turns at the frequency of an
# eigenvalue of the linearised laws. Above threshold the band of unstable modes ends at `q+ = sqrt(1 - D)`, where the
# frequency is `q+^2 sqrt(alpha^2 - D^2)` (Brauns and Marchetti, Eq. 5): the growing modes near the edge propagate.
# Below threshold, at `alpha = 0.05`, the whole band is stationary. The relations are computed on a long line of 512
# sites, whose wavenumbers resolve the band finely. In the run above, the phase of the dominant Fourier
# mode of `phi` should advance at a constant rate once the domains form, the signature of domains that travel.

above = stability(NonreciprocalCahnHilliardSystem(shape=(512,), length=400.0).prepare().system_, kind='dispersion')
below = stability(
    NonreciprocalCahnHilliardSystem(shape=(512,), length=400.0, alpha=0.05).prepare().system_,
    kind='dispersion',
)
edge = np.sqrt(1 - 0.1)
phi = trajectory.get_lattice('mixture.phi')
times = 2.0 * np.arange(len(phi))
modes = np.fft.rfft(phi, axis=1)
mode = 1 + np.argmax(np.abs(modes[-1, 1:]))
phase = np.unwrap(np.angle(modes[:, mode]))
late = times > 150
drift = np.polyfit(times[late], phase[late], 1)[0]
speed = abs(drift) / (2 * np.pi * mode / LENGTH)

fig, (rates, turning) = plt.subplots(1, 2, figsize=(11, 4))
for relation, label in [(above, 'alpha = 0.3'), (below, 'alpha = 0.05')]:
    order = np.argsort(relation.magnitudes)
    rates.plot(relation.magnitudes[order], relation.growth_rates[order], label=f'growth rate, {label}')
    rates.plot(
        relation.magnitudes[order],
        np.abs(relation.frequencies[order]),
        '--',
        color=rates.lines[-1].get_color(),
        label=f'|frequency|, {label}',
    )
rates.axhline(0.0, color='gray', linewidth=0.8)
rates.axvline(edge, color='black', linestyle=':', label='band edge q+ = sqrt(1 - D)')
rates.plot([edge], [edge**2 * np.sqrt(0.3**2 - 0.1**2)], 'k*', markersize=10, label='q+^2 sqrt(alpha^2 - D^2)')
rates.set_xlim(0, 1.2)
rates.set_ylim(-0.3, 0.35)
rates.set_xlabel('wavenumber q')
rates.set_ylabel('growth rate and frequency')
rates.set_title('The unstable band propagates above threshold')
rates.legend(fontsize=7)
turning.plot(times, phase, label=f'mode {mode}')
turning.plot(times[late], np.polyval(np.polyfit(times[late], phase[late], 1), times[late]), 'k--', label='linear fit')
turning.set_xlabel('time')
turning.set_ylabel('unwrapped phase of the dominant mode')
turning.set_title(f'The domains travel at speed {speed:.3f}')
turning.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the demixed domains travel when `alpha^2 - chi^2` exceeds `D^2`
# and stay put otherwise, and the unstable band propagates above threshold on the band edge of Brauns and Marchetti.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(NonreciprocalCahnHilliardSystem(random_state=0))


def _domain_speed(**coupling):
    """Return the speed of the domains of the nonreciprocal Cahn-Hilliard system over the second half of a run."""
    system = NonreciprocalCahnHilliardSystem(shape=(64,), length=LENGTH, random_state=0, **coupling)
    phi = system.prepare().simulate(horizon=_horizon(300, 2)).get_lattice('mixture.phi')
    modes = np.fft.rfft(phi, axis=1)
    mode = 1 + np.argmax(np.abs(modes[-1, 1:]))
    phases = np.unwrap(np.angle(modes[75:, mode]))
    drift = np.polyfit(2.0 * np.arange(75, len(phi)), phases, 1)[0]
    return abs(drift) / (2 * np.pi * mode / LENGTH)


assert _domain_speed(alpha=0.3) > 0.05
assert _domain_speed(alpha=0.05) < 0.005
assert _domain_speed(chi=0.3, alpha=0.0) < 0.005
for alpha, travels in [(0.3, True), (0.05, False)]:
    built = NonreciprocalCahnHilliardSystem(shape=(256,), length=200.0, alpha=alpha).prepare().system_
    relation = stability(built, kind='dispersion')
    growing = relation.growth_rates > 1e-9
    assert (np.abs(relation.frequencies[growing]).max() > 1e-6) == travels
    edge = np.sqrt(1 - 0.1) if travels else np.sqrt(1 - alpha**2 / 0.1)
    np.testing.assert_allclose(relation.magnitudes[growing].max(), edge, atol=2 * np.pi / 200.0)
