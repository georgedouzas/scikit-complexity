"""
# Three-node phosphorylation oscillator

Three proteins switch between their unphosphorylated and phosphorylated forms in turn, A, then B, then C, and the
loop keeps oscillating with a period of about 4.2.
"""

# %%
# The example builds `PhosphorylationOscillatorSystem` and runs it for 40 time units from A unphosphorylated and B and C
# phosphorylated. The Michaelis constants are a hundredth of the totals, so every phosphorylation cycle acts as a sharp
# switch. The observer saves every fourth frame with the default blueprint, whose primary view is the time series of the
# three amounts.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import MichaelisMentenInteraction
from shared.checks import check_system
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable


class PhosphorylationLoopElement(Element):
    """Three proteins that regulate each other.

    Each is phosphorylated and dephosphorylated by Michaelis-Menten kinetics.

    The states are the unphosphorylated amounts, and each total is conserved. With `u_T = A_T - A`, and so on:

    - `dA/dt = kp1 u_T / (K1 + u_T) - kd1 C A / (K1 + A)`,
    - `dB/dt = kp2 A (B_T - B) / (K2 + B_T - B) - kd2 B / (K2 + B)`,
    - `dC/dt = kp3 B (C_T - C) / (K3 + C_T - C) - kd3 C / (K3 + C)`.

    The element holds the states and has no laws of its own. The interactions of `PhosphorylationOscillatorSystem` hold
    the constants.

    Args:
        label:
            The label of the loop.

        A:
            The initial amount of unphosphorylated A.

        B:
            The initial amount of unphosphorylated B.

        C:
            The initial amount of unphosphorylated C.
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        B: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.A = A
        self.B = B
        self.C = C


class PhosphorylationOscillatorSystem(BaseSystem):
    """Three proteins whose phosphorylation cycles regulate each other in a loop.

    The loop oscillates.

    C converts A, A converts B, and B converts C, each reaction with Michaelis-Menten kinetics and each total conserved,
    so the loop is a negative feedback of three steps. The book prints the equations and no constant values. The
    defaults are a choice: totals of 1, Michaelis constants `K` far below the totals, which make every cycle an
    ultrasensitive switch, and rates that put every switch at half the total of its enzyme. The proteins then switch on
    and off in turn on a limit cycle of period about 4.2. With large `K` the switches become graded and the loop settles
    on a fixed point. The amounts are fractions of the totals. The system has the amounts `loop.A`, `loop.B`, and
    `loop.C`.

    Args:
        A:
            The initial amount of unphosphorylated A.

        B:
            The initial amount of unphosphorylated B.

        C:
            The initial amount of unphosphorylated C.

        kp1:
            The maximal rate that restores A.

        kd1:
            The catalytic rate of the conversion of A by C.

        kp2:
            The catalytic rate of the conversion of B by A.

        kd2:
            The maximal rate that removes B.

        kp3:
            The catalytic rate of the conversion of C by B.

        kd3:
            The maximal rate that removes C.

        K:
            The Michaelis constant of every reaction.

        A_T:
            The total amount of A.

        B_T:
            The total amount of B.

        C_T:
            The total amount of C.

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
        - Raman 2021
        - Mogilner, Wollman, and Marshall 2006
    """

    _topics = ('oscillator', 'phosphorylation', 'Michaelis-Menten', 'negative feedback', 'ode')

    def __init__(
        self,
        *,
        A: float = 1.0,
        B: float = 0.0,
        C: float = 0.0,
        kp1: float = 1.0,
        kd1: float = 2.0,
        kp2: float = 2.0,
        kd2: float = 1.0,
        kp3: float = 2.0,
        kd3: float = 1.0,
        K: float = 0.01,
        A_T: Annotated[float, RealSet.open(0, oo)] = 1.0,
        B_T: Annotated[float, RealSet.open(0, oo)] = 1.0,
        C_T: Annotated[float, RealSet.open(0, oo)] = 1.0,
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
        self.A = A
        self.B = B
        self.C = C
        self.kp1 = kp1
        self.kd1 = kd1
        self.kp2 = kp2
        self.kd2 = kd2
        self.kp3 = kp3
        self.kd3 = kd3
        self.K = K
        self.A_T = A_T
        self.B_T = B_T
        self.C_T = C_T

    def _build_system(self) -> System:
        """Return the system of three proteins."""
        loop = PhosphorylationLoopElement(
            'loop',
            A=self.A,
            B=self.B,
            C=self.C,
        )
        reactions = [
            MichaelisMentenInteraction(
                'a_restoration',
                target='loop',
                products={'A': 1},
                substrate=lambda s: s.get_value('A_T') - s.get_value('loop.A'),
                constants={'A_T': self.A_T},
                vmax=self.kp1,
                km=self.K,
            ),
            MichaelisMentenInteraction(
                'a_conversion',
                target='loop',
                reactants={'A': 1},
                substrate='A',
                vmax=self.kd1,
                km=lambda s: s.get_value('a_restoration.km'),
                modifiers={'C': 1},
            ),
            MichaelisMentenInteraction(
                'b_conversion',
                target='loop',
                products={'B': 1},
                substrate=lambda s: s.get_value('B_T') - s.get_value('loop.B'),
                constants={'B_T': self.B_T},
                vmax=self.kp2,
                km=lambda s: s.get_value('a_restoration.km'),
                modifiers={'A': 1},
            ),
            MichaelisMentenInteraction(
                'b_removal',
                target='loop',
                reactants={'B': 1},
                substrate='B',
                vmax=self.kd2,
                km=lambda s: s.get_value('a_restoration.km'),
            ),
            MichaelisMentenInteraction(
                'c_conversion',
                target='loop',
                products={'C': 1},
                substrate=lambda s: s.get_value('C_T') - s.get_value('loop.C'),
                constants={'C_T': self.C_T},
                vmax=self.kp3,
                km=lambda s: s.get_value('a_restoration.km'),
                modifiers={'B': 1},
            ),
            MichaelisMentenInteraction(
                'c_removal',
                target='loop',
                reactants={'C': 1},
                substrate='C',
                vmax=self.kd3,
                km=lambda s: s.get_value('a_restoration.km'),
            ),
        ]
        return System(self.label, components=[loop, *reactions])


SYSTEM = 'phosphorylation_oscillator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = PhosphorylationOscillatorSystem().prepare().simulate(horizon=np.arange(801) * 0.05, observers=[observer])

# %%
# A negative feedback loop of switches
# ------------------------------------
# C removes A, A restores B, and B restores C, so the loop is a negative feedback of three steps. Each protein should
# flip between nearly 0 and nearly 1 a fixed time after the protein before it, and the three amounts should trace one
# closed orbit, the limit cycle, once the start is forgotten.

times = trajectory.times
fig, (series, orbit) = plt.subplots(1, 2, figsize=(10, 4))
for name in ('A', 'B', 'C'):
    series.plot(times, trajectory.get_values(f'loop.{name}'), label=name)
series.set_xlabel('time')
series.set_ylabel('unphosphorylated fraction')
series.set_title('The proteins switch in turn')
series.legend()
late = times >= 10.0
orbit.plot(trajectory.get_values('loop.A')[late], trajectory.get_values('loop.B')[late])
crossings = times[1:][(trajectory.get_values('loop.A')[1:] > 0.5) & (trajectory.get_values('loop.A')[:-1] <= 0.5)]
orbit.set_xlabel('A')
orbit.set_ylabel('B')
orbit.set_title(f'Limit cycle, period {np.mean(np.diff(crossings)):.2f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the phosphorylation cycle oscillates.

SYSTEMS_PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-11)


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(PhosphorylationOscillatorSystem())

# The three switches turn on in turn and keep oscillating with a constant amplitude.
trajectory = _run_with_solver(
    PhosphorylationOscillatorSystem(),
    until=40.0,
    dt=0.05,
    solver=SYSTEMS_PRECISE,
)
times = trajectory.times
for name in ('A', 'B', 'C'):
    late = trajectory.get_values(f'loop.{name}')[times >= 20.0]
    assert late.max() > 0.9
    assert late.min() < 0.1
