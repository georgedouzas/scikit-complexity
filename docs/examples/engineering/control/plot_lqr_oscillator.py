"""
# Linear-quadratic regulated oscillator

A harmonic oscillator released from a displacement of 1 would swing forever. A linear-quadratic regulator, whose gain
comes from the Riccati equation of the oscillator's linearisation, pushes against the motion so that the oscillator
comes to rest in a few seconds.
"""

# %%
# The example builds `LqrOscillatorSystem` with the natural frequency 1, the weight 1 of the displacement and the
# velocity, and the weight 0.1 of the force, so the gain is `K = (2.32, 3.82)`. RK4 integrates it with steps of 1 ms,
# and the regulator sets the force after every step. The default blueprint shows the displacement and the force in one
# time series view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import linearization
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import clip
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

LQR_OSCILLATOR_SOLVER = RungeKuttaSolver(dt=0.001)


FORCE_LIMIT = 50.0


class DrivenOscillatorInteraction(Interaction):
    """Motion of a damped harmonic oscillator that a force per unit mass drives.

    It follows `x'' = -omega^2 x - 2 zeta omega x' + force`, with the natural frequency `omega` and the damping ratio
    `zeta` it holds, and the control input `force` of the element it binds. A controller that sets `force`, such as
    `StateFeedbackInteraction`, closes the loop, and without one `force` is a constant that `linearization` takes as a
    control.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator, with the values `x` and `force`.

        omega:
            The natural frequency.

        zeta:
            The damping ratio.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        omega: Annotated[float, RealSet.open(0, oo)] = 1.0,
        zeta: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega
        self.zeta = zeta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the oscillator.

        Args:
            context:
                The view of the system, which reads values by path.
        """
        super()._prepare(context)
        oscillator, t = context.get_value(self.target), context.get_value('time')
        x, omega = oscillator.x, context.get_value('omega')
        acceleration = -(omega**2) * x - 2 * context.get_value('zeta') * omega * x.diff(t) + oscillator.force
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=x.diff(t, 2), rate=acceleration)]


class StateFeedbackInteraction(Interaction):
    """Linear state feedback `u = -K x` of a control input of a plant.

    It sets the control input from the states of the plant. The control input is a state of the plant,
    which the controller sets after every solver step, so it holds within a step like a sampled controller. A gain from
    `linearization` of the plant makes the controller a linear-quadratic regulator.

    Args:
        label:
            The label of the controller.

        plant:
            The path of the element that holds the states and the control input.

        control:
            The name of the state of the plant that the controller sets.

        measured:
            The names of the fed back states of the plant, with a prime for a derivative, such as `('x', "x'")` for a
            position and its velocity.

        gain:
            The gain of every state, in the order of `states`.

        limits:
            The lower and upper limit of the control input, or `None` for no limits.
    """

    def __init__(
        self,
        label: str,
        *,
        plant: str,
        control: str = 'u',
        measured: Sequence[str] = (),
        gain: Sequence[float] = (),
        limits: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(label)
        self.plant = plant
        self.control = control
        self.measured = measured
        self.gain = gain
        self.limits = limits

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the control input the feedback sets.

        Args:
            context:
                The view of the system, which reads values by path.
        """
        super()._prepare(context)
        plant, t = context.get_value(self.plant), context.get_value('time')
        read = [getattr(plant, name.rstrip("'")).diff(t, name.count("'")) for name in self.measured]
        feedback = -sum((float(gain) * value for value, gain in zip(read, self.gain, strict=True)), 0)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=getattr(plant, self.control), update=clip(feedback, *(self.limits or (None, None)))),
        ]


def _get_oscillator_energy(s: SimpleNamespace) -> Expression:
    """Return the energy per unit mass of the oscillator, `(x'^2 + omega^2 x^2) / 2`, at the frequency of `motion`."""
    oscillator = s.oscillator
    energy: Expression = (oscillator.x.diff(s.t) ** 2 + s.motion.omega**2 * oscillator.x**2) / 2
    return energy


class LqrOscillatorSystem(BaseSystem):
    """A harmonic oscillator that a linear-quadratic regulator brings to rest.

    The gain `K` of the regulator minimises `∫ (q (x^2 + x'^2) + r force^2) dt` for the linearisation of the oscillator,
    which `linearization` computes from the Riccati equation, and the state feedback sets `force = -K (x, x')`. A
    smaller weight `r` of the force gives a larger gain and a faster return to rest. The system has the displacement
    `oscillator.x`, the force `oscillator.force`, and the observable `energy`.

    Args:
        x:
            The initial displacement.

        omega:
            The natural frequency.

        zeta:
            The damping ratio without control.

        q:
            The weight of the displacement and the velocity in the cost.

        r:
            The weight of the force in the cost.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Åström and Murray 2008
    """

    _topics = ('control', 'feedback', 'linear-quadratic regulator', 'oscillator', 'ode')
    _observables = (Observable('energy', _get_oscillator_energy),)

    def __init__(
        self,
        *,
        x: float = 1.0,
        omega: float = 1.0,
        zeta: float = 0.0,
        q: float = 1.0,
        r: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = LQR_OSCILLATOR_SOLVER,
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
        self.omega = omega
        self.zeta = zeta
        self.q = q
        self.r = r

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        oscillator = Element('oscillator', states={'x': self.x, 'force': 0.0})
        motion = DrivenOscillatorInteraction('motion', target='oscillator', omega=self.omega, zeta=self.zeta)

        linear = linearization(
            System(components=[_get_plant(self.x), motion]),
            controls=['oscillator.force'],
            state_weights=self.q * np.eye(2),
            control_weights=[[self.r]],
        )
        gain = linear.gain
        if gain is None:
            error_msg = 'The linearization of the oscillator gives no gain, since it has no cost weights.'
            raise ValidationError(error_msg)
        states = tuple(name.removeprefix('oscillator.') for name in linear.states)
        regulator = StateFeedbackInteraction(
            'regulator',
            plant='oscillator',
            control='force',
            measured=states,
            gain=tuple(float(value) for value in gain[0]),
            limits=(-FORCE_LIMIT, FORCE_LIMIT),
        )
        return System(
            self.label,
            components=[oscillator, regulator, motion],
        )


def _get_plant(x: float = 1.0) -> Element:
    """Return the open oscillator, whose force no law sets, so the force is a constant that linearization takes."""
    return Element('oscillator', states={'x': x}, constants={'force': 0.0})


SYSTEM = 'lqr_oscillator'

system = LqrOscillatorSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# The decay rate of the closed loop
# ---------------------------------
# The closed loop `x' = (A - B K) x` decays at the rate of its slowest eigenvalue, so the energy, a quadratic form of
# the state, should fall as `exp(2 Re(lambda) t)` once the faster mode has died out.

composite = system.prepare().system_
regulator, motion = composite.components[1:3]
linear = linearization(System(components=[_get_plant(), motion]), controls=['oscillator.force'])
gain = np.array([regulator.gain])
slowest = max(np.linalg.eigvals(linear.A - linear.B @ gain).real)
times, energy = trajectory.times, trajectory.get_values('energy')
decay = energy[40] * np.exp(2 * slowest * (times - times[40]))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(times, energy, label='energy of the oscillator')
ax.semilogy(times, decay, '--', label=f'exp(2 t Re lambda), Re lambda = {slowest:.2f}')
ax.set_xlabel('time')
ax.set_ylabel('energy (x\'^2 + omega^2 x^2) / 2')
ax.set_title('The regulator removes the energy at the closed-loop rate')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the regulated oscillator loses its energy while the free one
# keeps it, the oscillator is controllable, and the motion holds the frequency that the energy reads.

check_system(LqrOscillatorSystem())

checked = LqrOscillatorSystem().prepare().simulate(horizon=np.arange(201) * 0.05)
assert np.isclose(checked.get_values('energy')[0], 0.5)
assert checked.get_values('energy')[-1] < 1e-4
free = LqrOscillatorSystem(r=1e6).prepare().simulate(horizon=np.arange(201) * 0.05)
assert free.get_values('energy')[-1] > 0.4

plant = System(components=[_get_plant(), DrivenOscillatorInteraction('motion', target='oscillator')])
assert linearization(plant, controls=['oscillator.force']).controllability == 2

oscillator = LqrOscillatorSystem(r=1e6).prepare().system_
assert oscillator.get_params()['motion__omega'] == 1.0
energy = oscillator.set_params(motion__omega=2.0).prepare().simulate(horizon=0.0).get_values('energy')[0]
assert np.isclose(energy, 2.0)
