"""
# Stochastic resonance

A particle sits in one well of the double well `U = x^4 / 4 - x^2 / 2`, which a weak periodic force tilts back and
forth. The force alone is far too weak to push the particle over the barrier, but noise of the right intensity makes
it hop between the wells about once every half period, so the hops lock to the forcing. The view shows the position
of the particle jumping between `-1` and `1` in step with the slow forcing of period 100.
"""

# %%
# The example builds `StochasticResonanceSystem` with forcing amplitude `A = 0.1`, frequency `f = 0.01`, and noise
# intensity `D = 0.1`. The Euler-Maruyama stepper takes steps of 0.05 and the observer saves every frame of 4 with the
# default blueprint, whose primary view is the time series of the position.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.particles import DoubleWellElement, DoubleWellInteraction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class StochasticResonanceSystem(BaseSystem):
    """A particle in a double well.

    The particle follows `dx = (x - x^3 + A cos(2 pi f t)) dt + sqrt(2 D) dW`.

    The forcing alone is too weak to move the particle between the wells, but noise of the right intensity makes the
    hops follow the forcing. The system has the position `particle.x`.

    Args:
        x:
            The initial position.

        amplitude:
            The amplitude of the periodic forcing.

        frequency:
            The frequency of the forcing.

        D:
            The noise intensity.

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

    References:
        - Benzi, Sutera, and Vulpiani 1981
        - Gammaitoni et al. 1998
    """

    _topics = ('noise', 'sde', 'forcing', 'resonance')

    def __init__(
        self,
        *,
        x: float = -1.0,
        amplitude: float = 0.1,
        frequency: float = 0.01,
        D: float = 0.12,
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
        self.x = x
        self.amplitude = amplitude
        self.frequency = frequency
        self.D = D

    def _build_system(self) -> System:
        """Return the system of a particle in a double well."""
        well = DoubleWellInteraction(
            'well',
            target='particle',
            amplitude=self.amplitude,
            frequency=self.frequency,
            D=self.D,
        )
        return System(self.label, elements=[DoubleWellElement('particle', x=self.x)], interactions=[well])


SYSTEM = 'stochastic_resonance'

system = StochasticResonanceSystem(D=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.05)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(251) * 4.0)

# %%
# Resonance in the noise intensity
# --------------------------------
# The response of the particle to the forcing is the amplitude of the Fourier component of its well, `sign(x)`, at
# the forcing frequency. Too little noise and the particle stays in one well. Too much and it hops at random. The
# response should peak at an intermediate intensity, near the one at which the Kramers time
# `2 pi / sqrt(2) exp(1 / (4 D))` between hops equals half the forcing period.

intensities = np.array([0.04, 0.06, 0.08, 0.1, 0.12, 0.16, 0.22, 0.3])
responses = []
for intensity in intensities:
    particle = StochasticResonanceSystem(D=intensity, solver=solver, random_state=1).prepare()
    run = particle.simulate(horizon=np.arange(4001.0))
    times = run.times
    well = np.sign(run.get_values('particle.x'))
    responses.append(2 * np.abs(np.mean(well * np.exp(-2j * np.pi * 0.01 * times))))
matching = 1 / (4 * np.log(50 * np.sqrt(2) / (2 * np.pi)))
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(intensities, responses, 'o-', label='simulation')
ax.axvline(matching, color='gray', linestyle='--', label='Kramers time = half period')
ax.set_xlabel('noise intensity D')
ax.set_ylabel('response of sign(x) at the forcing frequency')
ax.set_title('Noise of the right strength amplifies a weak signal')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, noise moves the particle between the wells, and the double well
# of `shared.physics.particles` relaxes to its minima without noise and mixes its wells with strong noise.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(StochasticResonanceSystem(D=0.1, random_state=0))

# Check that noise moves the particle between the wells of the double well.
values = StochasticResonanceSystem(random_state=0).prepare().simulate(horizon=300).get_values('particle.x')
assert values.min() < -0.5
assert values.max() > 0.5

# Check that particles without noise or forcing settle at the minimum `x = -1` or `x = 1` on their side.
particles = DoubleWellElement('particles', x=np.array([-0.5, 0.5, 2.0]), n_members=3)
well = DoubleWellInteraction('well', target='particles', amplitude=0.0, D=0.0)
system = System(elements=[particles], interactions=[well]).prepare()
np.testing.assert_allclose(
    system.simulate(horizon=_horizon(30, 30)).get_values('particles.x')[-1],
    [-1.0, 1.0, 1.0],
    rtol=1e-6,
    atol=1e-12,
)

# Check that strong noise moves particles that start in the left well into the right well.
particles = DoubleWellElement('particles', x=-1.0, n_members=200)
well = DoubleWellInteraction('well', target='particles', amplitude=0.0, D=0.3)
system = System(
    elements=[particles],
    interactions=[well],
    solver=SDESolver(dt=0.01),
    random_state=0,
).prepare()
positions = system.simulate(horizon=_horizon(50, 50)).get_values('particles.x')[-1]
assert 0.3 < (positions > 0).mean() < 0.7
