"""
# Circadian clock

The PER protein of Drosophila represses the transcription of its own gene after a chain of phosphorylations and its
entry into the nucleus. The delayed negative feedback turns the gene on and off with a period close to 24 hours, a
self-sustained circadian rhythm.
"""

# %%
# The example builds `CircadianClockSystem` with Goldbeter's constants and runs it for ten days. The observer saves
# every second frame with the default blueprint, whose primary view is the time series of the mRNA and the forms of PER.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.signal import find_peaks

from shared.biology.kinetics import CompartmentElement, MichaelisMentenInteraction
from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws.utils import hill
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable


class PerClockElement(Element):
    """PER protein clock of Drosophila, after Goldbeter.

    It holds per mRNA, three phosphorylation forms, and nuclear PER.

    The mRNA `M` is transcribed under repression by nuclear PER and degraded. Cytosolic PER is translated as `P0`,
    phosphorylated reversibly to `P1` and `P2`, and `P2` is degraded or enters the nucleus as `PN`. Concentrations are
    in µM and time in hours.

    The element holds the states and has no laws of its own. The interactions of `CircadianClockSystem` hold the
    constants.

    Args:
        label:
            The label of the clock.

        M:
            The initial per mRNA concentration.

        P0:
            The initial unphosphorylated PER.

        P1:
            The initial monophosphorylated PER.

        P2:
            The initial bisphosphorylated PER.

        PN:
            The initial nuclear PER.
    """

    def __init__(
        self,
        label: str,
        *,
        M: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        P0: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        P1: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        P2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        PN: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.M = M
        self.P0 = P0
        self.P1 = P1
        self.P2 = P2
        self.PN = PN


class CircadianClockSystem(BaseSystem):
    """Goldbeter's system of the Drosophila circadian clock.

    In it, PER represses its own transcription.

    Multiple phosphorylation and nuclear entry delay the negative feedback, which yields a limit cycle with a period
    near 24 hours for the published constants. Larger degradation `v_d` lengthens the period, from 22.6 hours at `v_d =
    0.8` to 29.3 hours at `v_d = 1.6`. The system has the concentrations `clock.M`, `clock.P0`, `clock.P1`, `clock.P2`,
    and `clock.PN`.

    Args:
        v_s:
            The maximal transcription rate in µM/h.

        v_d:
            The maximal degradation rate of bisphosphorylated PER in µM/h.

        k_s:
            The translation rate per hour.

        n:
            The Hill coefficient of repression.

        v_m:
            The maximal mRNA degradation rate.

        K_m:
            The Michaelis constant of mRNA degradation.

        K_d:
            The Michaelis constant of the degradation of `P2`.

        k1:
            The rate of nuclear entry.

        k2:
            The rate of nuclear exit.

        K_I:
            The threshold of repression by nuclear PER.

        V1:
            The maximal rate of the first phosphorylation.

        V2:
            The maximal rate of the first dephosphorylation.

        V3:
            The maximal rate of the second phosphorylation.

        V4:
            The maximal rate of the second dephosphorylation.

        K:
            The Michaelis constant of the phosphorylations and dephosphorylations.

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
        - Goldbeter 1995
        - Trzaska 2023
    """

    _topics = ('circadian rhythm', 'oscillations', 'gene regulation')

    def __init__(
        self,
        *,
        v_s: float = 0.76,
        v_d: float = 0.95,
        k_s: float = 0.38,
        n: float = 4.0,
        v_m: Annotated[float, RealSet.open(0, oo)] = 0.65,
        K_m: Annotated[float, RealSet.open(0, oo)] = 0.5,
        K_d: Annotated[float, RealSet.open(0, oo)] = 0.2,
        k1: Annotated[float, RealSet.open(0, oo)] = 1.9,
        k2: Annotated[float, RealSet.open(0, oo)] = 1.3,
        K_I: Annotated[float, RealSet.open(0, oo)] = 1.0,
        V1: Annotated[float, RealSet.open(0, oo)] = 3.2,
        V2: Annotated[float, RealSet.open(0, oo)] = 1.58,
        V3: Annotated[float, RealSet.open(0, oo)] = 5.0,
        V4: Annotated[float, RealSet.open(0, oo)] = 2.5,
        K: Annotated[float, RealSet.open(0, oo)] = 2.0,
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
        self.v_s = v_s
        self.v_d = v_d
        self.k_s = k_s
        self.n = n
        self.v_m = v_m
        self.K_m = K_m
        self.K_d = K_d
        self.k1 = k1
        self.k2 = k2
        self.K_I = K_I
        self.V1 = V1
        self.V2 = V2
        self.V3 = V3
        self.V4 = V4
        self.K = K

    def _build_system(self) -> System:
        """Return Goldbeter's system of the Drosophila circadian clock."""
        clock = PerClockElement(
            'clock',
        )
        reactions = [
            ReactionInteraction(
                'transcription',
                target='clock',
                products={'M': 1},
                constants={'v_s': self.v_s, 'K_I': self.K_I, 'n': self.n},
                propensity=lambda s: s.get_value('v_s')
                * (1 - hill(s.get_value('clock.PN'), s.get_value('K_I'), s.get_value('n'))),
            ),
            MichaelisMentenInteraction(
                'mrna_degradation',
                target='clock',
                reactants={'M': 1},
                substrate='M',
                vmax=self.v_m,
                km=self.K_m,
            ),
            ReactionInteraction(
                'translation',
                target='clock',
                products={'P0': 1},
                modifiers={'M': 1},
                k=self.k_s,
            ),
            MichaelisMentenInteraction(
                'first_phosphorylation',
                target='clock',
                reactants={'P0': 1},
                products={'P1': 1},
                substrate='P0',
                vmax=self.V1,
                km=self.K,
            ),
            MichaelisMentenInteraction(
                'first_dephosphorylation',
                target='clock',
                reactants={'P1': 1},
                products={'P0': 1},
                substrate='P1',
                vmax=self.V2,
                km=lambda s: s.get_value('first_phosphorylation.km'),
            ),
            MichaelisMentenInteraction(
                'second_phosphorylation',
                target='clock',
                reactants={'P1': 1},
                products={'P2': 1},
                substrate='P1',
                vmax=self.V3,
                km=lambda s: s.get_value('first_phosphorylation.km'),
            ),
            MichaelisMentenInteraction(
                'second_dephosphorylation',
                target='clock',
                reactants={'P2': 1},
                products={'P1': 1},
                substrate='P2',
                vmax=self.V4,
                km=lambda s: s.get_value('first_phosphorylation.km'),
            ),
            ReactionInteraction(
                'nuclear_entry',
                target='clock',
                reactants={'P2': 1},
                products={'PN': 1},
                k=self.k1,
            ),
            ReactionInteraction(
                'nuclear_exit',
                target='clock',
                reactants={'PN': 1},
                products={'P2': 1},
                k=self.k2,
            ),
            MichaelisMentenInteraction(
                'per_degradation',
                target='clock',
                reactants={'P2': 1},
                substrate='P2',
                vmax=self.v_d,
                km=self.K_d,
            ),
        ]
        return System(self.label, components=[clock, *reactions])


SYSTEM = 'circadian_clock'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = CircadianClockSystem().prepare().simulate(horizon=np.arange(481) * 0.5, observers=[observer])

# %%
# Period of the clock
# -------------------
# The time between peaks of the mRNA should be close to 24 hours for the published constants. Changing the maximal
# degradation rate of PER, the constant Goldbeter used to system the period mutants of the fly, should shift the period
# by a few hours either way.

fig, (series, periods) = plt.subplots(1, 2, figsize=(11, 4))
series.plot(trajectory.times, trajectory.get_values('clock.M'), label='mRNA M')
series.plot(trajectory.times, trajectory.get_values('clock.PN'), label='nuclear PER')
series.set_xlabel('time (h)')
series.set_ylabel('concentration (µM)')
series.set_title('Self-sustained oscillations')
series.legend()
rates = np.linspace(0.8, 1.6, 9)
lengths = []
for rate in rates:
    run = CircadianClockSystem(v_d=rate).prepare().simulate(horizon=480)
    peaks, _ = find_peaks(run.get_values('clock.M'))
    lengths.append(np.diff(run.times[peaks][-4:]).mean())
periods.plot(rates, lengths, 'o-')
periods.axhline(24.0, color='grey', linestyle=':', label='24 hours')
periods.axvline(0.95, color='black', linestyle='--', label='published v_d')
periods.set_xlabel('maximal degradation rate v_d (µM/h)')
periods.set_ylabel('period (h)')
periods.set_title(
    f'Period {np.diff(trajectory.times[find_peaks(trajectory.get_values("clock.M"))[0]]).mean():.1f} h at v_d = 0.95',
)
periods.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the clock keeps its period, and the shared compartments and
# Michaelis-Menten kinetics hold.


def _crossing_periods(times, series, level):
    """Return the intervals between upward crossings of a level."""
    above = np.asarray(series) >= level
    crossings = np.flatnonzero(~above[:-1] & above[1:])
    return np.diff(np.asarray(times)[crossings])


class CellElement(Element):
    """Cell with a substrate `S`, an enzyme `E`, and a total `T` of the substrate."""

    def __init__(
        self,
        label: str,
        *,
        S: float = 1.0,
        E: float = 1.0,
        T: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.S = S
        self.E = E
        self.T = T


def _run(interaction, until=1.0, dt=0.1, **values):
    """Return the times and the substrate of one cell under one reaction."""
    system = System(components=[CellElement('cell', **values), interaction])
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))
    return np.asarray(trajectory.times), np.asarray(trajectory.get_values('cell.S'))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(CircadianClockSystem())

# Goldbeter's PER system oscillates with a period of about 23.7 hours.
trajectory = CircadianClockSystem().prepare().simulate(horizon=_horizon(240, 0.5))
keep = trajectory.times > 48
mrna = trajectory.get_values('clock.M')[keep]
periods = _crossing_periods(trajectory.times[keep], mrna, mrna.mean())
assert abs(periods.mean() - 23.7) < 1.0

# A larger maximal degradation rate of PER lengthens the period of Goldbeter's clock.
periods = []
for v_d in (0.8, 1.6):
    trajectory = CircadianClockSystem(v_d=v_d).prepare().simulate(horizon=_horizon(480, 0.1))
    keep = trajectory.times > 240
    mrna = trajectory.get_values('clock.M')[keep]
    periods.append(_crossing_periods(trajectory.times[keep], mrna, mrna.mean()).mean())
assert np.allclose(periods[0], 22.6, rtol=0, atol=0.5)
assert np.allclose(periods[1], 29.3, rtol=0, atol=0.5)

# The realization subclasses the general element and takes its value, number of members, and space.
element = CompartmentElement('a', x=0.5)
assert isinstance(element, NonnegativeElement)
assert element.get_params() == {'label': 'a', 'x': 0.5, 'n_members': None, 'space': None}

# The realization on a lattice of classes holds one value per class.
density = CompartmentElement('density', x=np.full(4, 0.25), space=LatticeSpace(4, boundary='fixed'))
decay = ReactionInteraction('decay', target='density', reactants={'x': 1}, k=1.0)
trajectory = System(components=[density, decay]).prepare().simulate(horizon=np.arange(2.0))
np.testing.assert_allclose(trajectory.get_lattice('density.x')[-1], np.full(4, 0.25 * np.exp(-1.0)), rtol=1e-4)

# Preparing rejects a negative value.
with expect_error(ValidationError):
    System(components=[CompartmentElement('a', x=-1.0)]).prepare()

# A substrate far above the Michaelis constant falls at the maximal rate.
uptake = MichaelisMentenInteraction('uptake', target='cell', reactants={'S': 1}, substrate='S', vmax=2.0, km=1.0)
times, substrate = _run(uptake, S=1e6)
np.testing.assert_allclose(substrate, 1e6 - 2.0 * times, rtol=1e-9)

# A substrate far below the Michaelis constant decays at the rate `vmax / km`.
uptake = MichaelisMentenInteraction('uptake', target='cell', reactants={'S': 1}, substrate='S', vmax=2.0, km=1e4)
times, substrate = _run(uptake, S=1e-3)
np.testing.assert_allclose(substrate, 1e-3 * np.exp(-2e-4 * times), rtol=1e-6)

# An enzyme modifier scales the propensity without changing.
uptake = MichaelisMentenInteraction(
    'uptake',
    target='cell',
    reactants={'S': 1},
    substrate='S',
    vmax=2.0,
    km=1.0,
    modifiers={'E': 1},
)
times, substrate = _run(uptake, S=1e6, E=3.0)
np.testing.assert_allclose(substrate, 1e6 - 6.0 * times, rtol=1e-9)

# A substrate function of the conserved total restores the state towards the total.
restoration = MichaelisMentenInteraction(
    'restoration',
    target='cell',
    products={'S': 1},
    substrate=lambda s: s.get_value('cell.T') - s.get_value('cell.S'),
    vmax=lambda s: s.get_value('cell.T'),
    km=0.1,
)
_, substrate = _run(restoration, until=20.0, S=0.0, T=2.0)
assert 0.0 < substrate[1] < substrate[5] < 2.0
assert np.allclose(substrate[-1], 2.0, rtol=0, atol=1e-3)

# The reaction rejects a substrate that is no name or function, and rates that are no numbers.
for arguments, message in [
    ({'substrate': '1S'}, 'substrate'),
    ({'substrate': 3}, 'substrate'),
    ({'vmax': 'fast'}, 'vmax'),
    ({'km': None}, 'km'),
]:
    with expect_error(ValidationError, message):
        MichaelisMentenInteraction('uptake', target='cell', reactants={'S': 1}, **arguments).prepare()
