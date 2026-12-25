"""
# Vibration energy harvester

The bumps of the road shake the wheel and the body of a car, and a piezoelectric bar between them turns the motion
into a voltage that oscillates with the road. The voltage is largest when the road drives the suspension near one of
its two natural frequencies.
"""

# %%
# The example builds `VibrationEnergyHarvesterSystem` with a wheel of 40 kg, a body of 400 kg, and a road of amplitude 1
# cm driving at 9.42 rad/s, and runs for 10 seconds. The default blueprint shows the displacements of both masses with
# their rates and the voltage of the bar.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.engineering.mechanics import SpringDamperInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import LabelError, ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class RoadInteraction(Interaction):
    """Tyre between the unsprung mass of a car and a road of the profile `z(t) = A sin(omega t)`.

    The tyre pushes the mass with the force `-k1 (y1 - z(t))`, which accelerates it divided by the mass, a parameter
    of the suspension of the car, which holds the masses of both coordinates.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the unsprung mass.

        state:
            The name of the displacement of the unsprung mass.

        mass:
            The parameter of another interaction that holds the unsprung mass, as `'<interaction>.<name>'`,
            such as `'suspension.m1'`.

        k1:
            The stiffness of the tyre.

        A:
            The amplitude of the road profile.

        omega:
            The angular frequency of the road profile.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'y1',
        mass: str = 'suspension.m1',
        k1: Annotated[float, RealSet.closed_open(0, oo)] = 200000.0,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 9.42,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.mass = mass
        self.k1 = k1
        self.A = A
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the unsprung mass by the tyre on the road.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        y1, t = getattr(context.target, self.state), context.t
        force = -context.k1 * (y1 - context.A * sin(context.omega * t))
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=y1.diff(t, 2), rate=force / self._read_parameter(context, self.mass)),
        ]


def _get_piezo_voltage(s: SimpleNamespace) -> Expression:
    """Return the voltage of the piezoelectric bar, `n d k2 (y2 - y1) / C`, with the constants of the suspension."""
    harvester, bar = s.harvester, s.suspension
    return bar.n * bar.d * bar.k * (harvester.y2 - harvester.y1) / bar.C


class VibrationEnergyHarvesterSystem(BaseSystem):
    """A dual-mass piezoelectric harvester in a car suspension.

    The roughness of the road drives it. The unsprung and sprung masses follow
    `m1 y1'' + b (y1' - y2') + k2 (y1 - y2) + k1 (y1 - z(t)) = 0` and `m2 y2'' + b (y2' - y1') + k2 (y2 - y1) = 0`, with
    the road profile `z(t) = A sin(ω t)`. A lever with arm ratio `n` presses a piezoelectric bar of constant `d` and
    capacitance `C`, whose charge is `n d k2 (y2 - y1)` and whose voltage is the observable `voltage`. The damper `b`
    stands for the energy the bar absorbs. The system has the displacements `harvester.y1` and `harvester.y2`, and the
    observable `voltage`.

    Args:
        m1:
            The unsprung mass.

        m2:
            The sprung mass.

        k1:
            The stiffness of the tyre.

        k2:
            The stiffness of the suspension spring.

        b:
            The damping coefficient of the harvester.

        A:
            The amplitude of the road profile.

        omega:
            The angular frequency of the road profile.

        n:
            The ratio of the arms of the lever.

        d:
            The piezoelectric constant of the bar.

        C:
            The capacitance of the bar.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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

    References:
        - Trzaska 2023
    """

    _topics = ('energy harvesting', 'piezoelectric', 'vibration', 'vehicles', 'ode')
    _observables = (Observable('voltage', _get_piezo_voltage),)

    def __init__(
        self,
        *,
        m1: float = 40.0,
        m2: float = 400.0,
        k1: float = 2.0e5,
        k2: float = 2.0e4,
        b: float = 1500.0,
        A: float = 0.01,
        omega: float = 9.42,
        n: float = 10.0,
        d: float = 4.0e-10,
        C: float = 1.0e-8,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.m1 = m1
        self.m2 = m2
        self.k1 = k1
        self.k2 = k2
        self.b = b
        self.A = A
        self.omega = omega
        self.n = n
        self.d = d
        self.C = C

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        suspension = SpringDamperInteraction(
            'suspension',
            target='harvester',
            states=('y1', 'y2'),
            m1=self.m1,
            m2=self.m2,
            k=self.k2,
            b=self.b,
            params={'n': self.n, 'd': self.d, 'C': self.C},
        )
        road = RoadInteraction('road', target='harvester', k1=self.k1, A=self.A, omega=self.omega)
        return System(
            self.label,
            elements=[Element('harvester', values={'y1': 0.0, 'y2': 0.0})],
            interactions=[road, suspension],
        )


SYSTEM = 'vibration_energy_harvester'

system = VibrationEnergyHarvesterSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.01, observers=[observer])

# %%
# Frequency response of the voltage
# ---------------------------------
# Without damping, the two masses have natural frequencies set by the eigenvalues of `M^-1 K`, with the stiffness
# matrix `[[k1 + k2, -k2], [-k2, k2]]`: a slow mode of the body and a fast mode of the wheel. Sweeping the road
# frequency, the steady voltage amplitude should peak near them, the fast one broadened by the damper.

m1, m2, k1, k2 = 40.0, 400.0, 2e5, 2e4
natural = np.sqrt(np.linalg.eigvals(np.diag([1 / m1, 1 / m2]) @ np.array([[k1 + k2, -k2], [-k2, k2]])).real)
frequencies = np.linspace(2.0, 100.0, 50)
amplitudes = []
for omega in frequencies:
    system_system = VibrationEnergyHarvesterSystem(omega=omega)
    run = system_system.prepare().simulate(horizon=np.arange(1001) * 0.01)
    amplitudes.append(np.abs(run.get_values('voltage')[-300:]).max())
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(frequencies, amplitudes, 'o-', markersize=3, label='simulated voltage amplitude')
for value in natural:
    ax.axvline(value, color='black', linestyle='--', linewidth=0.8)
ax.axvline(9.42, color='C3', linewidth=0.8, label='road of the run above')
ax.set_xlabel('road frequency omega (rad/s)')
ax.set_ylabel('voltage amplitude')
ax.set_title('Peaks near the natural frequencies (dashed)')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the sprung mass settles on the amplitude of the linear
# response, its forces check the parameter of their mass, and the spring and damper of
# `shared.engineering.mechanics` keep the momentum and damp the relative motion.

check_system(VibrationEnergyHarvesterSystem())

run = VibrationEnergyHarvesterSystem().prepare().simulate(horizon=np.arange(3001) * 0.01)
m1, m2, k1, k2, b, A, omega = 40.0, 400.0, 2.0e5, 2.0e4, 1500.0, 0.01, 9.42
stiffness = np.array(
    [
        [k1 + k2 - m1 * omega**2 + 1j * omega * b, -k2 - 1j * omega * b],
        [-k2 - 1j * omega * b, k2 - m2 * omega**2 + 1j * omega * b],
    ],
)
amplitude = abs(np.linalg.solve(stiffness, [k1 * A, 0.0])[1])
assert np.isclose(np.ptp(run.get_values('harvester.y2')[-1000:]) / 2, amplitude, rtol=0.01)
stroke = run.get_values('harvester.y2') - run.get_values('harvester.y1')
np.testing.assert_allclose(run.get_values('voltage'), 10.0 * 4.0e-10 * 2.0e4 * stroke / 1.0e-8, rtol=1e-6, atol=1e-12)

for mass, message in [
    ('suspension.m9', "no parameter 'm9'"),
    ('suspensions.m1', 's.suspensions'),
    ('m1', "'<interaction>.<name>'"),
]:
    composite = VibrationEnergyHarvesterSystem().prepare().system_
    with expect_error(LabelError, message):
        composite.set_params(road__mass=mass).prepare()

# The spring and damper keep the momentum at 0 and damp the gap of the masses.
body = Element('body', values={'a': 1.0, 'b': 0.0})
joint = SpringDamperInteraction('joint', target='body', states=('a', 'b'), m1=1.0, m2=2.0, k=4.0, b=0.5)
pair = System(elements=[body], interactions=[joint], solver=ScipyODESolver(rtol=1e-9, atol=1e-11))
run = pair.prepare().simulate(horizon=np.arange(31.0))
np.testing.assert_allclose(run.get_values("body.a'") + 2.0 * run.get_values("body.b'"), 0.0, atol=1e-7)
assert abs((run.get_values('body.a') - run.get_values('body.b'))[-1]) < 0.01

# A spring and damper on one state or on three is rejected.
for states in [('a',), ('a', 'b', 'c')]:
    with expect_error(ValidationError, 'Give two names'):
        SpringDamperInteraction('joint', target='body', states=states).prepare()

# The masses are parameters that `set_params` reaches: a heavier second mass moves less than the first.
body = Element('body', values={'a': 1.0, 'b': 0.0})
joint = SpringDamperInteraction('joint', target='body', states=('a', 'b'), k=4.0)
run = (
    System(elements=[body], interactions=[joint])
    .set_params(joint__m2=100.0)
    .prepare()
    .simulate(horizon=np.array([0.0, 0.5]))
)
assert abs(run.get_values('body.b')[-1]) < abs(1.0 - run.get_values('body.a')[-1])
