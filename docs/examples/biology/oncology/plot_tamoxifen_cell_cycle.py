"""
# Gompertzian cell-cycle phases under tamoxifen

A continuous infusion of tamoxifen and its metabolite kills cells in the growth phase, and the tumour shrinks from
1000 mm³ while the drug levels settle.
"""

# %%
# The example builds `TamoxifenCellCycleSystem`: a breast tumour of 900 mm³ in the growth phase and 50 mm³ each in
# synthesis and mitosis receives 300 μg of tamoxifen a day. The run spans 100 days in hours. The observer saves every
# second frame with the default blueprint, whose primary view is the time series of the phases and the drug masses.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, log, oo
from sage.sets.real_set import RealSet

from shared.biology.pharmacokinetics import DosingInteraction
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

TAMOXIFEN_CELL_CYCLE_SOLVER = ScipyODESolver(method='LSODA')


class TamoxifenTumourElement(Element):
    """Breast tumour in three Gompertzian cell-cycle phases under tamoxifen.

    The model includes the metabolite of tamoxifen and the lymphocytes.

    The phases follow `dAg/dt = -mg Ag L + 2 mm Am L - a1 Ag (UX + delta1 UH)`, `dAs/dt = -ms As + mg Ag L`, and
    `dAm/dt = -mm Am L + ms As`, with `L = log(Asat / (Ag + As + Am))`. Tamoxifen passes from the gut `X0` through
    `X1` to the plasma `X2`, `dX0/dt = -k01 X0 + u(t)`, `dX1/dt = k01 X0 - k12 X1`,
    `dX2/dt = k12 X1 - (du1 + k23) X2`, and the plasma turns it into 4-hydroxytamoxifen,
    `dX3/dt = k23 X2 - du2 X3`, with the concentrations `UX = X2 / V` and `UH = X3 / V`. The lymphocytes follow
    `dE/dt = s - d1 E - a2 E (UX + delta2 UH)`, and tamoxifen enters the gut at the constant rate `u`.

    The element holds the states and has no laws of its own. The interactions of `TamoxifenCellCycleSystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        Ag:
            The initial volume of cells in the growth phase.

        As:
            The initial volume of cells in the synthesis phase.

        Am:
            The initial volume of cells in mitosis.

        X0:
            The initial tamoxifen in the gut.

        X1:
            The initial tamoxifen in the second compartment.

        X2:
            The initial tamoxifen in the plasma.

        X3:
            The initial 4-hydroxytamoxifen.

        E:
            The initial circulating lymphocytes, in millions.
    """

    def __init__(
        self,
        label: str,
        *,
        Ag: Annotated[float, RealSet.closed_open(0, oo)] = 900.0,
        As: Annotated[float, RealSet.closed_open(0, oo)] = 50.0,
        Am: Annotated[float, RealSet.closed_open(0, oo)] = 50.0,
        X0: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        X1: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        X2: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        X3: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.Ag = Ag
        self.As = As
        self.Am = Am
        self.X0 = X0
        self.X1 = X1
        self.X2 = X2
        self.X3 = X3
        self.E = E


class TamoxifenCellCycleSystem(BaseSystem):
    """A breast tumour in Gompertzian cell-cycle phases under daily tamoxifen.

    The active metabolite of tamoxifen also acts on the tumour.

    The cells pass from the growth phase through synthesis to mitosis and divide back into the growth phase, at rates
    that slow as the tumour approaches `Asat`. Tamoxifen is absorbed from the gut into the plasma, where it is
    metabolized into 4-hydroxytamoxifen, and both kill cells in the growth phase, the metabolite 25 times more. They
    also kill circulating lymphocytes, which stay at `s / d1` without the drug. The book gives no infusion rate, so the
    default `u` is 300 μg a day, given continuously. Volumes are in mm³, drug masses in μg, concentrations in μg/mL,
    lymphocytes in millions, and time in hours. The system has the phases `tumour.Ag`, `tumour.As`, and `tumour.Am`, the
    drug masses `tumour.X0` to `tumour.X3`, and the lymphocytes `tumour.E`.

    Args:
        Ag:
            The initial volume of cells in the growth phase.

        As:
            The initial volume of cells in the synthesis phase.

        Am:
            The initial volume of cells in mitosis.

        u:
            The infusion rate of tamoxifen.

        a1:
            The kill rate of the tumour per unit of drug.

        a2:
            The kill rate of the lymphocytes per unit of drug.

        mg:
            The transit rate out of the growth phase.

        ms:
            The transit rate out of the synthesis phase.

        mm:
            The transit rate out of mitosis.

        Asat:
            The volume at which growth saturates.

        delta1:
            The tumour kill of the metabolite relative to tamoxifen.

        delta2:
            The lymphocyte kill of the metabolite relative to tamoxifen.

        k01:
            The transfer rate from the gut.

        k12:
            The transfer rate to the plasma.

        k23:
            The rate at which the plasma metabolizes tamoxifen.

        du1:
            The elimination rate of tamoxifen.

        du2:
            The elimination rate of the metabolite.

        V:
            The volume of distribution.

        s:
            The influx of lymphocytes, in millions per unit of time.

        d1:
            The death rate of lymphocytes.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Chen, Kirkby, and Jena 2012
    """

    _topics = ('hormone therapy', 'ode', 'breast cancer', 'cell cycle', 'pharmacokinetics')

    def __init__(
        self,
        *,
        Ag: float = 900.0,
        As: float = 50.0,
        Am: float = 50.0,
        u: float = 12.5,
        a1: float = 0.0062,
        a2: float = 0.01,
        mg: Annotated[float, RealSet.closed_open(0, oo)] = 0.0013,
        ms: Annotated[float, RealSet.closed_open(0, oo)] = 0.039,
        mm: Annotated[float, RealSet.closed_open(0, oo)] = 0.0169,
        Asat: Annotated[float, RealSet.open(0, oo)] = 10000.0,
        delta1: Annotated[float, RealSet.closed_open(0, oo)] = 25.0,
        delta2: Annotated[float, RealSet.closed_open(0, oo)] = 25.0,
        k01: Annotated[float, RealSet.closed_open(0, oo)] = 0.048,
        k12: Annotated[float, RealSet.closed_open(0, oo)] = 0.993,
        k23: Annotated[float, RealSet.closed_open(0, oo)] = 35.932,
        du1: Annotated[float, RealSet.closed_open(0, oo)] = 1.145,
        du2: Annotated[float, RealSet.closed_open(0, oo)] = 39.525,
        V: Annotated[float, RealSet.open(0, oo)] = 8.592,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.121,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.012,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TAMOXIFEN_CELL_CYCLE_SOLVER,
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
        self.Ag = Ag
        self.As = As
        self.Am = Am
        self.u = u
        self.a1 = a1
        self.a2 = a2
        self.mg = mg
        self.ms = ms
        self.mm = mm
        self.Asat = Asat
        self.delta1 = delta1
        self.delta2 = delta2
        self.k01 = k01
        self.k12 = k12
        self.k23 = k23
        self.du1 = du1
        self.du2 = du2
        self.V = V
        self.s = s
        self.d1 = d1

    @staticmethod
    def _get_room(s: SimpleNamespace) -> Expression:
        """Return the Gompertz room `log(Asat / (Ag + As + Am))`, with the saturation `Asat` that the G1 exit holds.

        The room slows the passage through the cell cycle.
        """
        cells = s.get_value('tumour.Ag') + s.get_value('tumour.As') + s.get_value('tumour.Am')
        room: Expression = log(s.get_value('g1_exit.Asat') / cells)
        return room

    def _build_system(self) -> System:
        """Return a breast tumour in Gompertzian cell-cycle phases under daily tamoxifen.

        The exit from G1 holds the saturation `Asat` and the drug kill the volume `V`, which the mitosis and the kill of
        effectors read as `<label>.<name>`.
        """
        tumour = TamoxifenTumourElement('tumour', Ag=self.Ag, As=self.As, Am=self.Am)
        interactions = [
            ReactionInteraction(
                'g1_exit',
                target='tumour',
                reactants={'Ag': 1},
                products={'As': 1},
                constants={'Asat': self.Asat, 'mg': self.mg},
                propensity=lambda s: s.get_value('mg') * s.get_value('tumour.Ag') * self._get_room(s),
            ),
            ReactionInteraction(
                'synthesis',
                target='tumour',
                reactants={'As': 1},
                products={'Am': 1},
                k=self.ms,
            ),
            ReactionInteraction(
                'mitosis',
                target='tumour',
                reactants={'Am': 1},
                products={'Ag': 2},
                constants={'mm': self.mm},
                propensity=lambda s: s.get_value('mm') * s.get_value('tumour.Am') * self._get_room(s),
            ),
            ReactionInteraction(
                'drug_kill',
                target='tumour',
                reactants={'Ag': 1},
                constants={'a1': self.a1, 'V': self.V, 'delta1': self.delta1},
                propensity=lambda s: s.get_value('a1')
                * s.get_value('tumour.Ag')
                * (
                    s.get_value('tumour.X2') / s.get_value('V')
                    + s.get_value('delta1') * s.get_value('tumour.X3') / s.get_value('V')
                ),
            ),
            DosingInteraction('dosing', target='tumour', state='X0', dose=self.u),
            ReactionInteraction(
                'absorption',
                target='tumour',
                reactants={'X0': 1},
                products={'X1': 1},
                k=self.k01,
            ),
            ReactionInteraction(
                'transport',
                target='tumour',
                reactants={'X1': 1},
                products={'X2': 1},
                k=self.k12,
            ),
            ReactionInteraction(
                'metabolism',
                target='tumour',
                reactants={'X2': 1},
                products={'X3': 1},
                k=self.k23,
            ),
            ReactionInteraction(
                'tamoxifen_clearance',
                target='tumour',
                reactants={'X2': 1},
                k=self.du1,
            ),
            ReactionInteraction(
                'metabolite_clearance',
                target='tumour',
                reactants={'X3': 1},
                k=self.du2,
            ),
            Interaction(
                'effector_source',
                constants={'s': self.s},
                laws=lambda s: [DynamicLaw(target=s.get_value('tumour.E'), rate=s.get_value('s'))],
            ),
            ReactionInteraction(
                'effector_death',
                target='tumour',
                reactants={'E': 1},
                k=self.d1,
            ),
            ReactionInteraction(
                'effector_drug_kill',
                target='tumour',
                reactants={'E': 1},
                constants={'a2': self.a2, 'delta2': self.delta2},
                propensity=lambda s: s.get_value('a2')
                * s.get_value('tumour.E')
                * (
                    s.get_value('tumour.X2') / s.get_value('drug_kill.V')
                    + s.get_value('delta2') * s.get_value('tumour.X3') / s.get_value('drug_kill.V')
                ),
            ),
        ]
        return System(
            self.label,
            components=[tumour, *interactions],
        )


SYSTEM = 'tamoxifen_cell_cycle'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
simulation = (
    TamoxifenCellCycleSystem(solver=ScipyODESolver(method='LSODA'))
    .prepare()
    .simulate(horizon=np.arange(301) * 8, observers=[observer])
)

# %%
# Treated and untreated
# ---------------------
# Without the drug the tumour grows towards `Asat = 10000` mm³ and the lymphocytes stay at `s / d1`. Under tamoxifen
# the tumour should shrink and the lymphocytes settle lower, at `s / (d1 + a2 (UX + delta2 UH))`.

trajectory = simulation
untreated = (
    TamoxifenCellCycleSystem(u=0.0, solver=ScipyODESolver(method='LSODA'))
    .prepare()
    .simulate(horizon=np.arange(301) * 8)
)
days = trajectory.times / 24


def volume(run):
    """Return the total tumour volume of a run."""
    return run.get_values('tumour.Ag') + run.get_values('tumour.As') + run.get_values('tumour.Am')


exposure = trajectory.get_values('tumour.X2')[-1] / 8.592 + 25 * trajectory.get_values('tumour.X3')[-1] / 8.592
fig, (tumour, lymphocytes) = plt.subplots(1, 2, figsize=(10, 4))
tumour.plot(days, volume(trajectory), label='tamoxifen')
tumour.plot(days, volume(untreated), label='untreated')
tumour.set_xlabel('time (days)')
tumour.set_ylabel('tumour volume (mm³)')
tumour.set_title('Tamoxifen shrinks the tumour')
tumour.legend()
lymphocytes.plot(days, trajectory.get_values('tumour.E'), label='tamoxifen')
lymphocytes.plot(days, untreated.get_values('tumour.E'), label='untreated')
lymphocytes.axhline(0.121 / (0.012 + 0.010 * exposure), color='black', linestyle='--', label='treated balance')
lymphocytes.set_xlabel('time (days)')
lymphocytes.set_ylabel('circulating lymphocytes (millions)')
lymphocytes.set_title('The drug also lowers the lymphocytes')
lymphocytes.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# Without the drug the lymphocytes settle at `s / d1`, and tamoxifen shrinks the tumour and the lymphocytes.

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)
STIFF = ScipyODESolver(method='LSODA', rtol=1e-10, atol=1e-12)


def _run_seeded(system, until, dt, solver=PRECISE):
    """Return the trajectory of a system integrated tightly with a fixed seed."""
    steps = math.ceil(until / dt - 1e-9)
    horizon = np.minimum(np.arange(steps + 1) * float(dt), until)
    return system.set_params(solver=solver, random_state=0).prepare().simulate(horizon)


check_system(TamoxifenCellCycleSystem(solver=ScipyODESolver(method='LSODA')))
untreated = _run_seeded(TamoxifenCellCycleSystem(u=0.0), until=2400.0, dt=24.0, solver=STIFF)
assert abs(untreated.get_values('tumour.E')[-1] / (0.121 / 0.012) - 1) < 1e-6
treated = _run_seeded(TamoxifenCellCycleSystem(), until=2400.0, dt=24.0, solver=STIFF)
volume = treated.get_values('tumour.Ag') + treated.get_values('tumour.As') + treated.get_values('tumour.Am')
assert volume[-1] < 0.2 * volume[0]
assert treated.get_values('tumour.E')[-1] < untreated.get_values('tumour.E')[-1]
