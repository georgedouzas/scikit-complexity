"""
# Cardiovascular system

The left ventricle stiffens and relaxes with every beat, pumping blood into the arteries, through the body, and back
through the veins. The ventricular volume falls in each systole and refills in each diastole, while the arterial
volume pulses with the heartbeat and the total volume of blood stays constant.
"""

# %%
# The example builds `CardiovascularSystem` at 75 beats per minute and runs it for about six beats. The observer saves
# every frame with the default blueprint, whose primary view is the time series of the three volumes.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import mod, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ChamberElement(Element):
    """Elastic compartment of blood, a heart chamber or a vascular bed.

    Its pressure is the elastance times the volume.

    The pressure is `E(t) (V - V0)`, with the unstressed volume `V0` and the elastance `E(t)` of the chamber, which
    the flows into and out of it hold. Volumes are in ml, pressures in mmHg, and times in s.

    Args:
        label:
            The label of the chamber.

        V:
            The initial volume.
    """

    def __init__(
        self,
        label: str,
        *,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
    ) -> None:
        super().__init__(label)
        self.V = V


class ResistiveFlowInteraction(Interaction):
    """Flow of blood from one chamber to another through a resistance.

    The flow is `Q = (P_source - P_target) / R`.

    A valve lets blood pass forward only, so the flow is zero when the target pressure is higher. The pressure of a
    chamber is `E(t) (V - V0)`. The elastance of a heart chamber rises from `E_min` to `E_max` and back as a half sine
    during the systole that starts every `period`, and the elastance of a vessel stays at `E_min` when `E_max` equals
    it.

    Args:
        label:
            The label of the interaction.

        source:
            The path of the chamber the blood leaves.

        target:
            The path of the chamber the blood enters.

        R:
            The resistance in mmHg s/ml.

        valve:
            Whether a valve prevents backward flow.

        V0_source:
            The unstressed volume of the source chamber.

        E_min_source:
            The elastance of the source chamber in diastole, the inverse of its compliance.

        E_max_source:
            The largest elastance of the source chamber in systole.

        V0_target:
            The unstressed volume of the target chamber.

        E_min_target:
            The elastance of the target chamber in diastole, the inverse of its compliance.

        E_max_target:
            The largest elastance of the target chamber in systole.

        period:
            The duration of a heartbeat.

        systole:
            The duration of the contraction.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        R: Annotated[float, RealSet.open(0, oo)] = 1.0,
        valve: bool = False,
        V0_source: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        E_min_source: Annotated[float, RealSet.open(0, oo)] = 1.0,
        E_max_source: Annotated[float, RealSet.open(0, oo)] = 1.0,
        V0_target: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        E_min_target: Annotated[float, RealSet.open(0, oo)] = 1.0,
        E_max_target: Annotated[float, RealSet.open(0, oo)] = 1.0,
        period: Annotated[float, RealSet.open(0, oo)] = 1.0,
        systole: Annotated[float, RealSet.open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.R = R
        self.valve = valve
        self.V0_source = V0_source
        self.E_min_source = E_min_source
        self.E_max_source = E_max_source
        self.V0_target = V0_target
        self.E_min_target = E_min_target
        self.E_max_target = E_max_target
        self.period = period
        self.systole = systole

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flow of blood from the source chamber to the target chamber.

        Args:
            context:
                The namespace of the two chambers.
        """
        super()._prepare(context)
        flow = {context.get_value(f'{self.source}.V'): -1, context.get_value(f'{self.target}.V'): +1}
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=flow, rate=self._get_flow(context), label='flow')]

    @staticmethod
    def _get_pressure(
        s: SimpleNamespace,
        volume: Expression,
        unstressed: Expression,
        elastances: tuple[Expression, Expression],
    ) -> Expression:
        """Return the pressure of a chamber.

        It is its elastance, between the smallest and the largest, times its volume above the unstressed volume.
        """
        phase = mod(s.get_value('time'), s.get_value('period'))
        activation = where(phase < s.get_value('systole'), sin(math.pi * phase / s.get_value('systole')), 0)
        smallest, largest = elastances
        return (smallest + (largest - smallest) * activation) * (volume - unstressed)

    def _get_flow(self, s: SimpleNamespace) -> Expression:
        """Return the flow of the pressure drop through the resistance.

        It is zero backwards through a valve.
        """
        drop = self._get_pressure(
            s,
            s.get_value(f'{self.source}.V'),
            s.get_value('V0_source'),
            (s.get_value('E_min_source'), s.get_value('E_max_source')),
        ) - self._get_pressure(
            s,
            s.get_value(f'{self.target}.V'),
            s.get_value('V0_target'),
            (s.get_value('E_min_target'), s.get_value('E_max_target')),
        )
        return where(drop > 0, drop / s.get_value('R'), 0) if self.valve else drop / s.get_value('R')


class CardiovascularSystem(BaseSystem):
    """A closed lumped system of the systemic circulation.

    A left ventricle of varying elastance drives it.

    Blood leaves the ventricle through the aortic valve into the compliant arteries, flows through the systemic
    resistance into the veins, and returns through the mitral valve. The ventricle stiffens in systole, so the system
    beats, the valves open and close, and the total volume of blood stays constant. With the defaults the arterial
    pressure swings between about 80 and 120 mmHg. The system has the volumes `ventricle.V`, `arteries.V`, and
    `veins.V`.

    Args:
        heart_rate:
            The number of beats per minute.

        E_max:
            The largest elastance of the ventricle in mmHg/ml.

        R_systemic:
            The systemic resistance in mmHg s/ml.

        C_arterial:
            The arterial compliance in ml/mmHg.

        C_venous:
            The venous compliance in ml/mmHg.

        volume:
            The total volume of blood in ml, split at the start among the ventricle, arteries, and veins.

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

    References:
        - Suga and Sagawa 1974
        - Trzaska 2023
    """

    _topics = ('cardiovascular', 'circulation', 'lumped system', 'hybrid')

    def __init__(
        self,
        *,
        heart_rate: float = 75.0,
        E_max: float = 2.5,
        R_systemic: float = 1.0,
        C_arterial: float = 1.3,
        C_venous: float = 50.0,
        volume: float = 1500.0,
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
        self.heart_rate = heart_rate
        self.E_max = E_max
        self.R_systemic = R_systemic
        self.C_arterial = C_arterial
        self.C_venous = C_venous
        self.volume = volume

    def _build_system(self) -> System:
        """Return a closed lumped system of the systemic circulation."""
        period = 60.0 / self.heart_rate
        systole = 0.375 * period
        ventricle = ChamberElement('ventricle', V=0.1 * self.volume)
        arteries = ChamberElement('arteries', V=0.3 * self.volume)
        veins = ChamberElement('veins', V=0.6 * self.volume)
        chambers = {
            'ventricle': (10.0, 0.08, self.E_max),
            'arteries': (250.0, 1 / self.C_arterial, 1 / self.C_arterial),
            'veins': (500.0, 1 / self.C_venous, 1 / self.C_venous),
        }
        flows = [
            ResistiveFlowInteraction(
                label,
                source=source,
                target=target,
                R=resistance,
                valve=valve,
                V0_source=chambers[source][0],
                E_min_source=chambers[source][1],
                E_max_source=chambers[source][2],
                V0_target=chambers[target][0],
                E_min_target=chambers[target][1],
                E_max_target=chambers[target][2],
                period=period,
                systole=systole,
            )
            for label, source, target, resistance, valve in (
                ('aortic_valve', 'ventricle', 'arteries', 0.02, True),
                ('systemic', 'arteries', 'veins', self.R_systemic, False),
                ('mitral_valve', 'veins', 'ventricle', 0.02, True),
            )
        ]
        return System(self.label, components=[ventricle, arteries, veins, *flows])


SYSTEM = 'cardiovascular'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    CardiovascularSystem(heart_rate=75.0).prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.02)
)

# %%
# Stroke volume and conservation
# ------------------------------
# The ventricle ejects a stroke volume of blood into the arteries at every beat, so the arterial volume should rise as
# the ventricular volume falls. Blood only moves between compartments, so the total should be conserved to the error
# of the solver.

ventricle, arteries, veins = (
    trajectory.get_values('ventricle.V'),
    trajectory.get_values('arteries.V'),
    trajectory.get_values('veins.V'),
)
total = ventricle + arteries + veins
fig, (volumes, conservation) = plt.subplots(1, 2, figsize=(10, 4))
volumes.plot(trajectory.times, ventricle, label='ventricle')
volumes.plot(trajectory.times, arteries - arteries.mean() + ventricle.mean(), label='arteries, shifted')
volumes.set_xlabel('time (s)')
volumes.set_ylabel('volume (ml)')
volumes.set_title(f'Stroke volume {np.ptp(ventricle[trajectory.times > 2]):.0f} ml')
volumes.legend()
conservation.plot(trajectory.times, total - total[0])
conservation.set_xlabel('time (s)')
conservation.set_ylabel('change of the total volume (ml)')
conservation.set_title('The blood volume is conserved')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, conserves the volume of blood, and gives an arterial pressure
# near 120/80 mmHg.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(CardiovascularSystem(heart_rate=75.0))

run = CardiovascularSystem().prepare().simulate(horizon=_frames(6.4, 0.02))
total = run.get_values('ventricle.V') + run.get_values('arteries.V') + run.get_values('veins.V')
assert np.ptp(total) < 1e-6 * total[0]
pressure = (run.get_values('arteries.V')[run.times > 4.8] - 250.0) * 1.3**-1
assert 65 < pressure.min() < 95
assert 105 < pressure.max() < 135
