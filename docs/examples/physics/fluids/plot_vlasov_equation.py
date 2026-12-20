"""
# Vlasov-Poisson plasma

Electrons stream through a neutralizing background and feel only the electric field of their own density, with no
collisions at all. Two beams passing through each other are unstable: a small density wave bunches the beams, the
bunches strengthen the wave, and the wave grows until it traps the electrons, which roll up into a vortex in the plane
of position and velocity. The image shows the density in that plane, with position down and velocity across.
"""

# %%
# The example builds `VlasovEquationSystem` in its two-stream set-up, with beams of temperature 0.25 at the
# velocities -1.5 and 1.5, a density wave of relative amplitude 1e-4, a periodic position axis of 64 cells, and a
# velocity axis of 128. The catalog registers the semi-Lagrangian stepper for this system, which shifts the density
# along its characteristics. The observer saves every frame of 0.25 up to `t = 50`, with the default blueprint and the
# image of the density first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression
from scipy.optimize import brentq
from scipy.special import wofz

from shared.checks import check_system, expect_error
from shared.physics.fields import AdvectionInteraction
from shared.physics.kinetic_equations import GasDensityElement
from skcomplex.core.components.laws.utils import coordinate, gradient, inverse_helmholtz, moment
from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SemiLagrangianSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

SETUPS = ('landau', 'two-stream')


VLASOV_EQUATION_SOLVER = SemiLagrangianSolver(0.25)


class VlasovEquationSystem(BaseSystem):
    """The Vlasov-Poisson equation of electrons over a neutralizing background.

    The position axis is periodic.

    The electric field is solved from the density moment at every step. The set-up `'landau'` starts from a Maxwellian
    with a density wave of wave number 0.5, whose electric energy decays at twice the Landau damping rate 0.1533. The
    set-up `'two-stream'` starts from two beams of temperature 0.25 at the velocities -1.5 and 1.5, which are unstable
    at the wave number 0.5. The system has the density `gas.x`.

    Args:
        positions:
            The number of positions.

        velocities:
            The number of points of the velocity axis.

        setup:
            `'landau'` or `'two-stream'`.

        amplitude:
            The relative amplitude of the initial density wave.

        half_width:
            The half-width of the velocity axis.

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
            The solver of the problem: `'auto'` for semi-Lagrangian steps of 0.25, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The set-up is unknown.

    References:
        - Bellomo et al. 2017
        - Cheng and Knorr 1976
    """

    _topics = ('field', 'kinetic', 'phase space', 'plasma', 'pde')

    def __init__(
        self,
        *,
        positions: int = 32,
        velocities: int = 64,
        setup: str = 'landau',
        amplitude: float = 0.01,
        half_width: float = 6.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = VLASOV_EQUATION_SOLVER,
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
        self.positions = positions
        self.velocities = velocities
        self.setup = setup
        self.amplitude = amplitude
        self.half_width = half_width

    @staticmethod
    def _get_poisson_drift(s: SimpleNamespace) -> list[Expression]:
        """Return the velocity along position and the potential force along velocity.

        The potential is that of the density.
        """
        density = moment(s.target.x, 0, axes=('v',))
        return [coordinate('v'), -gradient(inverse_helmholtz(1 - density), 1)[0]]

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The set-up is unknown.
        """
        super()._check()
        if self.setup not in SETUPS:
            error_msg = f'The setup of {self._get_owner()} is {self.setup!r}. Use one of {", ".join(SETUPS)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of electrons over a neutralizing background from the set-up."""
        length = 4 * math.pi
        space = PhaseSpace(
            LatticeSpace((self.positions,), spacing=length / self.positions, discretization='finite-volume'),
            [('v', self.velocities, -self.half_width, self.half_width, False)],
        )
        space.prepare()
        x = np.arange(self.positions) * length / self.positions
        v = space.coordinates_['v']
        profile = np.exp(-(v**2) / 2) / np.sqrt(2 * np.pi)
        if self.setup == 'two-stream':
            profile = (np.exp(-2 * (v - 1.5) ** 2) + np.exp(-2 * (v + 1.5) ** 2)) * np.sqrt(2 / np.pi) / 2
        gas = GasDensityElement('gas', x=np.outer(1.0 + self.amplitude * np.cos(0.5 * x), profile).ravel(), space=space)
        return System(
            self.label,
            elements=[gas],
            interactions=[AdvectionInteraction('vlasov', target='gas', state='x', drift=self._get_poisson_drift)],
        )


SYSTEM = 'vlasov_equation'
WAVE_NUMBER = 0.5

system = VlasovEquationSystem(positions=64, velocities=128, setup='two-stream', amplitude=1e-4)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='gas/x', interval=1)
solver = SemiLagrangianSolver(0.25)
simulation = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.25)

# %%
# Damping and growth of the density wave
# --------------------------------------
# With no collisions to dissipate it, a density wave can still decay or grow, by exchanging energy with the electrons
# that move with it. Linear theory gives the rates. On a single Maxwellian, the wave of wave number 0.5 should oscillate
# inside an envelope that decays at the Landau damping rate 0.1533. On the two beams, it should grow at the rate at
# which the kinetic dispersion relation vanishes, on the imaginary frequency axis, until trapping saturates it.


def dispersion(rate):
    """Return the dielectric function of the two beams at a purely growing frequency."""
    response = 0.0
    for beam in (-1.5, 1.5):
        argument = (1j * rate / WAVE_NUMBER - beam) / np.sqrt(2 * 0.25)
        plasma = 1j * np.sqrt(np.pi) * wofz(argument)
        response += 0.5 * (1 + argument * plasma) / (WAVE_NUMBER**2 * 0.25)
    return np.real(1 + response)


def wave_amplitude(trajectory, positions, velocities):
    """Return the amplitude of the density wave of every frame."""
    density = np.asarray(trajectory.get_values('gas.x')).reshape(-1, positions, velocities).sum(axis=2)
    return np.abs(np.fft.rfft(density, axis=1)[:, 1])


growth_rate = brentq(dispersion, 0.01, 1.0)
times = np.asarray(simulation.times)
amplitude = wave_amplitude(simulation, 64, 128)
landau = VlasovEquationSystem().set_params(solver=solver).prepare().simulate(horizon=np.arange(121) * 0.25)
landau_times = np.asarray(landau.times)
landau_amplitude = wave_amplitude(landau, 32, 64)

fig, (damping, growth) = plt.subplots(1, 2, figsize=(10, 4))
damping.semilogy(landau_times, landau_amplitude, label='density wave, simulation')
damping.semilogy(landau_times, landau_amplitude[0] * np.exp(-0.1533 * landau_times), 'k--', label='rate 0.1533')
damping.set_xlabel('time t')
damping.set_ylabel('amplitude of the density wave')
damping.set_title('A Maxwellian damps the wave')
damping.legend()
growth.semilogy(times, amplitude, label='density wave, simulation')
anchor = np.searchsorted(times, 20.0)
linear = amplitude[anchor] * np.exp(growth_rate * (times - times[anchor]))
growth.semilogy(times, linear, 'k--', label=f'rate {growth_rate:.3f}')
growth.set_ylim(amplitude.min() / 2, amplitude.max() * 2)
growth.set_xlabel('time t')
growth.set_ylabel('amplitude of the density wave')
growth.set_title('Two beams grow it until trapping saturates it')
growth.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the default set-up damps the electric energy at the
# Landau rate, two beams grow a density wave, and an unknown set-up is refused.


def amplitude_of(values, positions, velocities):
    """Return the amplitude of the first Fourier mode of the density moment of every frame."""
    density = values.reshape(-1, positions, velocities).sum(axis=2)
    return np.abs(np.fft.rfft(density, axis=1)[:, 1])


check_system(VlasovEquationSystem(positions=64, velocities=128, setup='two-stream', amplitude=1e-4))
damped = VlasovEquationSystem().prepare().simulate(horizon=np.arange(121) * 0.25)
amplitude = amplitude_of(np.asarray(damped.get_values('gas.x')), 32, 64)
times = np.asarray(damped.times)
peaks = [
    index
    for index in range(1, times.size - 1)
    if amplitude[index] > amplitude[index - 1] and amplitude[index] > amplitude[index + 1]
]
assert abs(-np.polyfit(times[peaks], np.log(amplitude[peaks]), 1)[0] - 0.1533) < 0.05 * 0.1533
beams = VlasovEquationSystem(positions=32, velocities=64, setup='two-stream', amplitude=0.001)
amplitude = amplitude_of(np.asarray(beams.prepare().simulate(horizon=40.0).get_values('gas.x')), 32, 64)
assert amplitude.max() > 10 * amplitude[0]
with expect_error(ValidationError, 'The setup of'):
    VlasovEquationSystem(setup='other').prepare()
