"""
# Cell-cycle chemotherapy

A killing agent that kills 60% of the dividing cells, with a blocking agent that slows the S phase, makes every
compartment of the cell cycle decay after an initial redistribution of the cells.
"""

# %%
# The example builds `CellCycleChemotherapySystem` with the three compartments of Table 3.8, a killing agent `u1 = 0.6`,
# and a blocking agent `u2 = 0.3`. The observer saves every frame with the default blueprint, whose primary view is the
# time series of the three compartments.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.reactions import ReactionInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class CellCycleElement(Element):
    """Tumour cells in three phases of the cell cycle.

    The cells are under a killing and a blocking agent.

    The compartments hold the cells in G0 and G1 `A1`, in S `A2`, and in G2 and M `A3`, and follow
    `dA1/dt = -l1 A1 + 2 (1 - u1) l3 A3`, `dA2/dt = l1 A1 - (1 - u2) l2 A2`, and `dA3/dt = (1 - u2) l2 A2 - l3 A3`.
    The killing agent kills the fraction `u1` of the cells that divide, and the blocking agent slows the transit
    through S by the fraction `u2`.

    The element holds the states and has no laws of its own. The interactions of `CellCycleChemotherapySystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        A1:
            The initial cells in G0 and G1.

        A2:
            The initial cells in S.

        A3:
            The initial cells in G2 and M.
    """

    def __init__(
        self,
        label: str,
        *,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 3.8,
        A3: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
    ) -> None:
        super().__init__(label)
        self.A1 = A1
        self.A2 = A2
        self.A3 = A3


class DormantCellCycleElement(Element):
    """Tumour cells in a dormant phase and two cycling phases.

    The cells are under a killing and a recruiting agent.

    The compartments hold the dormant cells in G0 `A0`, the cells in G1 and S `A1`, and the cells in G2 and M `A2`.
    A fraction `b0` of the daughters enters G0 and `b1` enters G1, so `dA0/dt = -l0 (1 + v) A0 + 2 b0 (1 - u) l2 A2`,
    `dA1/dt = l0 (1 + v) A0 - l1 A1 + 2 b1 (1 - u) l2 A2`, and `dA2/dt = l1 A1 - l2 A2`. The killing agent kills the
    fraction `u` of the cells that divide, and the recruiting agent speeds the exit from G0 by the factor `1 + v`.

    The element holds the states and has no laws of its own. The interactions of `CellCycleChemotherapySystem` hold the
    constants.

    Args:
        label:
            The label of the tumour.

        A0:
            The initial dormant cells.

        A1:
            The initial cells in G1 and S.

        A2:
            The initial cells in G2 and M.
    """

    def __init__(
        self,
        label: str,
        *,
        A0: Annotated[float, RealSet.closed_open(0, oo)] = 6.5,
        A1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        A2: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.A0 = A0
        self.A1 = A1
        self.A2 = A2


class CellCycleChemotherapySystem(BaseSystem):
    """Tumour cells in cell-cycle compartments under chemotherapy agents.

    The agents kill, block, and recruit.

    Without a dormant phase the cells cycle through G0 and G1, S, and G2 and M, a killing agent kills a fraction `u1` of
    the dividing cells, and a blocking agent slows the transit through S by `u2`. With a dormant phase the cells rest in
    G0, cycle through G1 and S and through G2 and M, the killing agent kills `u1` of the dividing cells, and a
    recruiting agent speeds the exit from G0 by the factor `1 + v`. Each division gives `2 (1 - u1)` cells, so the
    tumour grows for `u1 < 1/2` and shrinks for `u1 > 1/2`, whatever the blocking and the recruitment. The constants
    and initial cells are those of Tables 3.8 and 3.9 of Padmanabhan et al., in cell counts and per unit time. The book
    prints the agents as additive terms `2 l3 u1` and garbles the indices of the dormant system, so the system takes the
    form of Świerniak et al., where the agents act on the cells of the compartment they leave. Constant agents are
    given, untreated by default. The system has the cells `tumour.A1` to `tumour.A3`, or `tumour.A0` to `tumour.A2` with
    a dormant phase.

    Args:
        dormant:
            Whether the cells have a dormant phase, the system of Table 3.9, or not, the system of Table 3.8.

        u1:
            The fraction of dividing cells the killing agent kills.

        u2:
            The fraction by which the blocking agent slows the transit through S, without a dormant phase.

        v:
            The relative increase of the exit from G0 the recruiting agent causes, with a dormant phase.

        l0:
            The rate of exit from G0, with a dormant phase.

        l1:
            The rate of exit from G0 and G1, without a dormant phase.

        l2:
            The rate of exit from S, without a dormant phase.

        l3:
            The rate of exit from G2 and M, without a dormant phase.

        l1_dormant:
            The rate of exit from G1 and S, with a dormant phase.

        l2_dormant:
            The rate of exit from G2 and M, with a dormant phase.

        b0:
            The fraction of daughters that enters G0.

        b1:
            The fraction of daughters that enters G1.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Świerniak, Ledzewicz, and Schättler 2003
    """

    _topics = ('chemotherapy', 'ode', 'cell cycle', 'compartments')

    def __init__(
        self,
        *,
        dormant: bool = False,
        u1: float = 0.0,
        u2: float = 0.0,
        v: float = 0.0,
        l0: Annotated[float, RealSet.open(0, oo)] = 0.05,
        l1: Annotated[float, RealSet.open(0, oo)] = 0.197,
        l2: Annotated[float, RealSet.open(0, oo)] = 0.395,
        l3: Annotated[float, RealSet.open(0, oo)] = 0.107,
        l1_dormant: Annotated[float, RealSet.open(0, oo)] = 0.5,
        l2_dormant: Annotated[float, RealSet.open(0, oo)] = 1.0,
        b0: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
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
        self.dormant = dormant
        self.u1 = u1
        self.u2 = u2
        self.v = v
        self.l0 = l0
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.l1_dormant = l1_dormant
        self.l2_dormant = l2_dormant
        self.b0 = b0
        self.b1 = b1

    def _build_system(self) -> System:
        """Return the system of tumour cells in cell-cycle compartments under killing.

        The division holds the kill fraction `u1` and the rate `l3`, which the kill reads, and with dormant cells the
        mitosis holds the rate of the daughters and the dormant daughters the kill fraction, as `<label>.<name>`.
        """
        if self.dormant:
            dormant_interactions = [
                ReactionInteraction(
                    'recruitment',
                    target='tumour',
                    reactants={'A0': 1},
                    products={'A1': 1},
                    constants={'l0': self.l0, 'v': self.v},
                    propensity=lambda s: s.get_value('l0') * (1 + s.get_value('v')) * s.get_value('tumour.A0'),
                ),
                ReactionInteraction(
                    'transit',
                    target='tumour',
                    reactants={'A1': 1},
                    products={'A2': 1},
                    k=self.l1_dormant,
                ),
                ReactionInteraction(
                    'mitosis',
                    target='tumour',
                    reactants={'A2': 1},
                    k=self.l2_dormant,
                ),
                Interaction(
                    'dormant_daughters',
                    constants={'b0': self.b0, 'u': self.u1},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('tumour.A0'),
                            rate=s.get_value('b0')
                            * 2
                            * (1 - s.get_value('u'))
                            * s.get_value('mitosis.k')
                            * s.get_value('tumour.A2'),
                        ),
                    ],
                ),
                Interaction(
                    'cycling_daughters',
                    constants={'b1': self.b1},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('tumour.A1'),
                            rate=s.get_value('b1')
                            * 2
                            * (1 - s.get_value('dormant_daughters.u'))
                            * s.get_value('mitosis.k')
                            * s.get_value('tumour.A2'),
                        ),
                    ],
                ),
            ]
            return System(
                self.label,
                components=[DormantCellCycleElement('tumour'), *dormant_interactions],
            )
        interactions = [
            ReactionInteraction(
                'g1_exit',
                target='tumour',
                reactants={'A1': 1},
                products={'A2': 1},
                k=self.l1,
            ),
            ReactionInteraction(
                's_exit',
                target='tumour',
                reactants={'A2': 1},
                products={'A3': 1},
                constants={'u2': self.u2, 'l2': self.l2},
                propensity=lambda s: (1 - s.get_value('u2')) * s.get_value('l2') * s.get_value('tumour.A2'),
            ),
            ReactionInteraction(
                'division',
                target='tumour',
                reactants={'A3': 1},
                products={'A1': 2},
                constants={'u1': self.u1, 'l3': self.l3},
                propensity=lambda s: (1 - s.get_value('u1')) * s.get_value('l3') * s.get_value('tumour.A3'),
            ),
            ReactionInteraction(
                'kill',
                target='tumour',
                reactants={'A3': 1},
                propensity=lambda s: s.get_value('division.u1') * s.get_value('division.l3') * s.get_value('tumour.A3'),
            ),
        ]
        return System(
            self.label,
            components=[CellCycleElement('tumour'), *interactions],
        )


SYSTEM = 'cell_cycle_chemotherapy'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    CellCycleChemotherapySystem(u1=0.6, u2=0.3).prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# The kill threshold
# ------------------
# Every division gives `2 (1 - u1)` cells, so the tumour grows for a kill below one half and shrinks above it. The
# late growth rate of the total should equal the dominant eigenvalue of the linear cycle and change sign at
# `u1 = 1/2`, whatever the blocking.

l1, l2, l3, u2 = 0.197, 0.395, 0.107, 0.3
kills = np.linspace(0.0, 0.8, 9)
rates, eigenvalues = [], []
for u1 in kills:
    trajectory = CellCycleChemotherapySystem(u1=u1, u2=u2).prepare().simulate(horizon=np.arange(151) * 2.0)
    total = np.log(
        trajectory.get_values('tumour.A1') + trajectory.get_values('tumour.A2') + trajectory.get_values('tumour.A3'),
    )
    late = trajectory.times >= 200
    rates.append(np.polyfit(trajectory.times[late], total[late], 1)[0])
    matrix = [[-l1, 0, 2 * (1 - u1) * l3], [l1, -(1 - u2) * l2, 0], [0, (1 - u2) * l2, -l3]]
    eigenvalues.append(np.linalg.eigvals(matrix).real.max())
fig, (compartments, threshold) = plt.subplots(1, 2, figsize=(10, 4))
for name in ('A1', 'A2', 'A3'):
    compartments.plot(trajectory.times, trajectory.get_values(f'tumour.{name}'), label=name)
compartments.set_xlabel('time')
compartments.set_ylabel('cells')
compartments.set_title('Under u1 = 0.6 every compartment decays')
compartments.legend()
threshold.plot(kills, rates, 'o', label='simulated')
threshold.plot(kills, eigenvalues, '-', color='black', label='dominant eigenvalue')
threshold.axhline(0, color='grey', linestyle=':')
threshold.axvline(0.5, color='grey', linestyle='--', label='u1 = 1/2')
threshold.set_xlabel('fraction of dividing cells killed u1')
threshold.set_ylabel('growth rate')
threshold.set_title('The tumour shrinks above a kill of one half')
threshold.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the tumour grows at the dominant eigenvalue of its cycle,
# which changes sign at a kill of one half.

check_system(CellCycleChemotherapySystem(u1=0.6, u2=0.3))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-12)


def _run_tightly(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


def _growth_rate(trajectory, names):
    """Return the late exponential growth rate of the total cells."""
    total = np.log(sum(trajectory.get_values(f'tumour.{name}') for name in names))
    late = trajectory.times >= 300.0
    return np.polyfit(trajectory.times[late], total[late], 1)[0]


l1, l2, l3 = 0.197, 0.395, 0.107
for u1, u2 in ((0.4, 0.5), (0.6, 0.0)):
    matrix = np.array([[-l1, 0.0, 2 * (1 - u1) * l3], [l1, -(1 - u2) * l2, 0.0], [0.0, (1 - u2) * l2, -l3]])
    rate = _growth_rate(
        _run_tightly(CellCycleChemotherapySystem(u1=u1, u2=u2), until=400.0, dt=2.0),
        ('A1', 'A2', 'A3'),
    )
    assert abs(rate - np.linalg.eigvals(matrix).real.max()) < 1e-6
    assert (rate > 0) == (u1 < 0.5)
dormant = _run_tightly(CellCycleChemotherapySystem(dormant=True, u1=0.55, v=1.0), until=400.0, dt=2.0)
assert _growth_rate(dormant, ('A0', 'A1', 'A2')) < 0
