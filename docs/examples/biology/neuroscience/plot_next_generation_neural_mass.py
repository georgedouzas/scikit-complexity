"""
# Next-generation neural mass

The exact mean field of excitatory and inhibitory quadratic integrate-and-fire neurons, driven by a slow theta current,
fires bursts of gamma oscillations at every theta cycle, theta-nested gamma oscillations as recorded in the
hippocampus under optogenetic theta stimulation.
"""

# %%
# The example builds `NextGenerationNeuralMassSystem` with the PING settings of Segneri et al. (2020) and run for 600 ms
# at a theta frequency of 5 Hz. The observer saves every 2.5 ms with the default blueprint, whose primary
# view is the time series of the rates and potentials.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, oo, pi
from sage.sets.real_set import RealSet
from scipy.signal import find_peaks, welch

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

FIELDS = ('r', 's')


SETUPS = ('ping', 'ing')


class NeuralMassElement(Element):
    """Population of quadratic integrate-and-fire neurons in an exact mean field.

    The mean field is the one of Montbrió, Pazó, and Roxin.

    The excitabilities of the neurons follow a Lorentzian distribution of median `H` and half-width `delta`, so the
    firing rate `r` and the mean membrane potential `v` of the population follow `dr/dt = delta / (tau^2 pi) + 2 r v
    / tau` and `dv/dt = (v^2 + H) / tau - tau (pi r)^2` exactly, with the membrane time constant `tau`. The synaptic
    field `s` filters the rate with exponential synapses, `ds/dt = (r - s) / tau_d`. The element holds the states, a
    `NeuralMassInteraction` gives these laws with their constants, and couplings and inputs add to the rate of `v`.

    Args:
        label:
            The label of the population.

        r:
            The initial firing rate, in spikes per millisecond.

        v:
            The initial mean membrane potential.

        s:
            The initial synaptic field.
    """

    def __init__(
        self,
        label: str,
        *,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        v: float = -1.0,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.r = r
        self.v = v
        self.s = s


class NeuralMassInteraction(Interaction):
    """Exact mean-field dynamics of one population of quadratic integrate-and-fire neurons.

    It gives the population of its target the rate `dr/dt = delta / (tau^2 pi) + 2 r v / tau`, the potential
    `dv/dt = (v^2 + H) / tau - tau (pi r)^2`, and the synaptic field `ds/dt = (r - s) / tau_d`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the population.

        tau:
            The membrane time constant, in milliseconds.

        delta:
            The half-width of the Lorentzian excitabilities.

        H:
            The median of the Lorentzian excitabilities.

        tau_d:
            The decay time of the synapses, in milliseconds.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        tau: Annotated[float, RealSet.open(0, oo)] = 20.0,
        delta: Annotated[float, RealSet.open(0, oo)] = 1.0,
        H: float = -5.0,
        tau_d: Annotated[float, RealSet.open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.tau = tau
        self.delta = delta
        self.H = H
        self.tau_d = tau_d

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the mean-field rate, potential, and synaptic field of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        p, tau = context.get_value(self.target), context.get_value('tau')
        self.laws_ = [
            DynamicLaw(target=p.r, rate=context.get_value('delta') / (tau**2 * pi) + 2 * p.r * p.v / tau),
            DynamicLaw(target=p.v, rate=(p.v**2 + context.get_value('H')) / tau - tau * (pi * p.r) ** 2),
            DynamicLaw(target=p.s, rate=(p.r - p.s) / context.get_value('tau_d')),
        ]


class SynapticDriveInteraction(Interaction):
    """Synaptic drive of a population by another, `dv/dt += J x`.

    The drive is by the rate or the synaptic field of the other population.

    Instantaneous synapses pass the firing rate `r` of the source, and exponential synapses its synaptic field `s`. A
    negative strength `J` is inhibition.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the driven population.

        source:
            The path of the driving population, which may be the target.

        J:
            The strength of the synapses, negative for inhibition.

        field:
            `'r'` for instantaneous synapses or `'s'` for exponential synapses.

    Raises:
        ValidationError:
            The field is unknown.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: Role,
        J: float = 1.0,
        field: str = 'r',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.J = J
        self.field = field

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The field is unknown.
        """
        super()._check()
        if self.field not in FIELDS:
            error_msg = f'The field must be one of {", ".join(FIELDS)}, not {self.field!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive of the potential of the target.

        Args:
            context:
                The namespace of the target and the source, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.v'),
                rate=s.get_value('J') * getattr(s.get_value(self.source), self.field),
            ),
        ]


class ThetaForcingInteraction(Interaction):
    """Theta forcing of a population by the current `I0 (1 - cos(2 pi nu t)) / 2`.

    The forcing is as in optogenetic stimulation.

    The current enters the potential of the population as its excitabilities do, `dv/dt += I(t) / tau`. Time is in
    milliseconds and the frequency `nu` in hertz.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the forced population.

        I0:
            The peak current.

        nu:
            The frequency of the forcing, in hertz.

        tau:
            The membrane time constant of the population, in milliseconds.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        I0: float = 10.0,
        nu: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 20.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.I0 = I0
        self.nu = nu
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forcing current of the potential.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        current = s.get_value('I0') / 2 * (1 - cos(2 * pi * s.get_value('nu') * s.get_value('time') / 1000))
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.v'), rate=current / s.get_value('tau'))]


class NextGenerationNeuralMassSystem(BaseSystem):
    """The exact neural mass of quadratic integrate-and-fire neurons.

    Its gamma rhythm nests in a theta drive.

    In the `'ping'` setup an excitatory and an inhibitory population, with membrane time constants of 20 and 10 ms,
    couple through instantaneous synapses, and the theta current drives the excitatory one. In the `'ing'` setup a
    single inhibitory population inhibits itself through exponential synapses of 10 ms, and the current drives it.
    Without forcing the populations rest or oscillate collectively in the gamma band, about 45 Hz for `H_e = 10`, as
    their excitabilities cross a Hopf bifurcation. A slow theta current sweeps them across it, so gamma bursts appear at
    every theta peak, theta-nested gamma oscillations. The defaults are those of Segneri et al. (2020, figure 3). The
    system has the rates `excitatory.r` and `inhibitory.r`, in spikes per millisecond, and the potentials `excitatory.v`
    and `inhibitory.v`, or the inhibitory population alone in `'ing'`.

    Args:
        setup:
            `'ping'` for excitatory and inhibitory populations or `'ing'` for one inhibitory population.

        H_e:
            The median excitability of the excitatory population.

        H_i:
            The median excitability of the inhibitory population, or `None` for -5 in `'ping'` and 2 in `'ing'`.

        J_ee:
            The excitatory self-coupling of `'ping'`.

        J_ie:
            The inhibition of the excitatory population by the inhibitory one in `'ping'`.

        J_ei:
            The excitation of the inhibitory population by the excitatory one in `'ping'`.

        J_ii:
            The inhibitory self-coupling, or `None` for 0 in `'ping'` and 21 in `'ing'`.

        delta:
            The half-width of the excitabilities, or `None` for 1 in `'ping'` and 0.3 in `'ing'`.

        I0:
            The peak theta current, or `None` for 10 in `'ping'` and 9 in `'ing'`.

        nu:
            The theta frequency, in hertz.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
            The setup is unknown.

    References:
        - Montbrió, Pazó, and Roxin 2015
        - Segneri et al. 2020
    """

    _topics = ('neural mass', 'next generation', 'gamma oscillations', 'theta-gamma', 'ode')

    def __init__(
        self,
        *,
        setup: str = 'ping',
        H_e: float = 1.3,
        H_i: float | None = None,
        J_ee: float = 8.0,
        J_ie: float = 10.0,
        J_ei: float = 10.0,
        J_ii: float | None = None,
        delta: float | None = None,
        I0: float | None = None,
        nu: float = 5.0,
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
        self.setup = setup
        self.H_e = H_e
        self.H_i = H_i
        self.J_ee = J_ee
        self.J_ie = J_ie
        self.J_ei = J_ei
        self.J_ii = J_ii
        self.delta = delta
        self.I0 = I0
        self.nu = nu

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.setup not in SETUPS:
            error_msg = (
                f'NextGenerationNeuralMassSystem {self.label!r}: the setup must be one of {", ".join(SETUPS)}, not '
                f'{self.setup!r}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the exact quadratic integrate-and-fire neural mass."""
        if self.setup == 'ing':
            population = NeuralMassElement('inhibitory')
            return System(
                self.label,
                components=[
                    population,
                    NeuralMassInteraction(
                        'inhibitory_mean_field',
                        target='inhibitory',
                        tau=10.0,
                        delta=0.3 if self.delta is None else self.delta,
                        H=2.0 if self.H_i is None else self.H_i,
                    ),
                    SynapticDriveInteraction(
                        'ii',
                        target='inhibitory',
                        source='inhibitory',
                        J=-(21.0 if self.J_ii is None else self.J_ii),
                        field='s',
                    ),
                    ThetaForcingInteraction(
                        'theta',
                        target='inhibitory',
                        I0=9.0 if self.I0 is None else self.I0,
                        nu=self.nu,
                        tau=10.0,
                    ),
                ],
            )
        width = 1.0 if self.delta is None else self.delta
        return System(
            self.label,
            components=[
                NeuralMassElement('excitatory'),
                NeuralMassElement('inhibitory'),
                NeuralMassInteraction('excitatory_mean_field', target='excitatory', tau=20.0, delta=width, H=self.H_e),
                NeuralMassInteraction(
                    'inhibitory_mean_field',
                    target='inhibitory',
                    tau=10.0,
                    delta=width,
                    H=-5.0 if self.H_i is None else self.H_i,
                ),
                SynapticDriveInteraction('ee', target='excitatory', source='excitatory', J=self.J_ee),
                SynapticDriveInteraction('ie', target='excitatory', source='inhibitory', J=-self.J_ie),
                SynapticDriveInteraction('ei', target='inhibitory', source='excitatory', J=self.J_ei),
                SynapticDriveInteraction(
                    'ii',
                    target='inhibitory',
                    source='inhibitory',
                    J=-(0.0 if self.J_ii is None else self.J_ii),
                ),
                ThetaForcingInteraction(
                    'theta',
                    target='excitatory',
                    I0=10.0 if self.I0 is None else self.I0,
                    nu=self.nu,
                    tau=20.0,
                ),
            ],
        )


SYSTEM = 'next_generation_neural_mass'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = NextGenerationNeuralMassSystem().prepare().simulate(observers=[observer], horizon=np.arange(241) * 2.5)

# %%
# Theta-nested gamma
# ------------------
# The spectrum of the mean potential should peak at the theta frequency and again in the gamma band near 40 Hz, while
# the rate shows gamma bursts in every theta cycle.

fine = NextGenerationNeuralMassSystem().prepare().simulate(horizon=np.arange(4001) * 0.5)
potential = fine.get_values('excitatory.v')[400:]
frequencies, power = welch(potential - potential.mean(), fs=2000.0, nperseg=2048)
fig, (series, spectrum) = plt.subplots(1, 2, figsize=(11, 4.5))
series.plot(fine.times[:2000], 1000 * fine.get_values('excitatory.r')[:2000], label='excitatory rate')
series.plot(fine.times[:2000], 1000 * fine.get_values('inhibitory.r')[:2000], label='inhibitory rate')
series.set_xlabel('time (ms)')
series.set_ylabel('rate (Hz)')
series.set_title('Gamma bursts in every theta cycle')
series.legend()
spectrum.semilogy(frequencies, power)
spectrum.set_xlim(0, 100)
spectrum.set_xlabel('frequency (Hz)')
spectrum.set_ylabel('power of the mean potential')
spectrum.set_title(f'Gamma peak near {frequencies[np.argmax(power * (frequencies > 20))]:.0f} Hz')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the PING mass rests below and oscillates in gamma above its Hopf
# point, theta forcing nests gamma bursts, the ING mass oscillates, and the interaction gives the exact mean-field
# rates.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt):
    """Return the trajectory of a system run until a time, every `dt`."""
    return system.prepare().simulate(_frames(until, dt))


def _gamma_peaks(rates):
    """Return the peaks of the firing rate over the last half of a run sampled every 0.1 ms."""
    peaks, _ = find_peaks(rates[rates.size // 2 :], prominence=0.01)
    return peaks


check_system(NextGenerationNeuralMassSystem())

rest = _run_until(NextGenerationNeuralMassSystem(H_e=-5.0, I0=0.0), 1000, dt=0.1).get_values('excitatory.r')
assert np.ptp(rest[5000:]) < 1e-4
gamma = _run_until(NextGenerationNeuralMassSystem(H_e=10.0, I0=0.0), 1000, dt=0.1).get_values('excitatory.r')
assert 40 <= _gamma_peaks(gamma).size / 0.5 <= 50

forced = _run_until(NextGenerationNeuralMassSystem(), 1000, dt=0.1).get_values('excitatory.r')
assert 3 <= _gamma_peaks(forced).size / 2.5 <= 10

rest = _run_until(NextGenerationNeuralMassSystem(setup='ing', I0=0.0), 600, dt=0.1).get_values('inhibitory.r')
assert np.ptp(rest[3000:]) < 1e-4
rhythm = _run_until(NextGenerationNeuralMassSystem(setup='ing', I0=0.0, H_i=10.0), 600, dt=0.1)
assert _gamma_peaks(rhythm.get_values('inhibitory.r')).size > 10

with expect_error(ValidationError):
    NextGenerationNeuralMassSystem(setup='pong').prepare()

population = NeuralMassElement('e', r=0.02, v=-1.5, s=0.01)
mean_field = NeuralMassInteraction('mean_field', target='e', tau=20.0, delta=1.0, H=-5.0, tau_d=10.0)
problem = System(components=[population, mean_field]).prepare().simulate(horizon=0).problem
rates = problem.drift(0.0, problem.initial_state, problem.initial_constants)
expected = [
    1.0 / (20.0**2 * np.pi) + 2 * 0.02 * -1.5 / 20.0,
    ((-1.5) ** 2 - 5.0) / 20.0 - 20.0 * (np.pi * 0.02) ** 2,
    (0.02 - 0.01) / 10.0,
]
np.testing.assert_allclose(np.asarray(rates)[:3], expected, rtol=1e-6)
