"""
# Cell cycle and invasion of a scratch

Melanoma cells on a triangular lattice pass through the phases G1, early S, and S/G2/M of the fluorescent cell cycle
indicator, divide next to vacancies, and move into vacant sites. Cells at the edges of a scratch through a monolayer
cycle and move into it, while the crowded cells behind them stay in G1.
"""

# %%
# The lattice holds 12 rows of 24 sites, full outside a vacant scratch of the middle quarter of the columns, with the
# rates of Carr et al. per hour. The run lasts 48 hours, as the experiments do. The observer saves every frame with the
# default blueprint.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import shift_member
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import calibrate
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state

BINARY = FiniteEnumeratedSet([0, 1])


NEIGHBOURS = 6


PHASES = ('g1', 'es', 'sg2m')


STEADY_SHARES = (25.0, 5.9, 12.5)


PHASE_OBSERVABLES = tuple(Observable(f'{phase}_cells', group='cells', variable=phase, kind='sum') for phase in PHASES)


class CellSiteElement(Element):
    """Site of the triangular lattice of the cell invasion model of Carr et al. (2021).

    A site is vacant or holds one cell in the phase G1 (red), early S (yellow), or S/G2/M (green) of the fluorescent
    cell cycle indicator, with `open_k`, which is 0 where its neighbour `k` lies outside the lattice. The rates of the
    cell cycle and of moves are constants of `CellCycleInvasionInteraction`.

    Args:
        label:
            The label of the site or the group.

        g1:
            1 for a cell in G1.

        es:
            1 for a cell in early S.

        sg2m:
            1 for a cell in S/G2/M.

        open_0:
            1 when the neighbour at the first offset lies inside the lattice.

        open_1:
            1 when the neighbour at the second offset lies inside the lattice.

        open_2:
            1 when the neighbour at the third offset lies inside the lattice.

        open_3:
            1 when the neighbour at the fourth offset lies inside the lattice.

        open_4:
            1 when the neighbour at the fifth offset lies inside the lattice.

        open_5:
            1 when the neighbour at the sixth offset lies inside the lattice.

        n_members:
            The number of sites, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        g1: Annotated[float | Array, BINARY] = 0,
        es: Annotated[float | Array, BINARY] = 0,
        sg2m: Annotated[float | Array, BINARY] = 0,
        open_0: Annotated[float | Array, BINARY] = 1,
        open_1: Annotated[float | Array, BINARY] = 1,
        open_2: Annotated[float | Array, BINARY] = 1,
        open_3: Annotated[float | Array, BINARY] = 1,
        open_4: Annotated[float | Array, BINARY] = 1,
        open_5: Annotated[float | Array, BINARY] = 1,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.g1 = g1
        self.es = es
        self.sg2m = sg2m
        self.open_0 = open_0
        self.open_1 = open_1
        self.open_2 = open_2
        self.open_3 = open_3
        self.open_4 = open_4
        self.open_5 = open_5


class CellCycleInvasionInteraction(Interaction):
    """Cell cycle, divisions, and moves of the cells on the sites of a triangular lattice.

    A cell in G1 enters early S at the rate `Rr` while a neighbouring site is vacant, a cell in early S enters S/G2/M at
    the rate `Ry`, and a cell in S/G2/M divides at the rate `Rg` into two cells in G1, the daughter on a neighbouring
    site chosen at random, which aborts when that site is occupied. A cell of each phase moves to a neighbouring site
    chosen at random at the rates `Mr`, `My`, and `Mg`, which aborts when it is occupied. Every site reads its six
    neighbours at member offsets along the group order, the steps of a triangular lattice in axial coordinates.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of sites.

        offsets:
            The six member offsets of the neighbours along the group order.

        Rr:
            The rate per hour from G1 to early S.

        Ry:
            The rate per hour from early S to S/G2/M.

        Rg:
            The rate per hour of division.

        Mr:
            The rate per hour of moves of a cell in G1.

        My:
            The rate per hour of moves of a cell in early S.

        Mg:
            The rate per hour of moves of a cell in S/G2/M.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        offsets: tuple[int, ...],
        Rr: Annotated[float, RealSet.closed_open(0, oo)] = 0.04,
        Ry: Annotated[float, RealSet.closed_open(0, oo)] = 0.17,
        Rg: Annotated[float, RealSet.closed_open(0, oo)] = 0.08,
        Mr: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
        My: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
        Mg: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.offsets = offsets
        self.Rr = Rr
        self.Ry = Ry
        self.Rg = Rg
        self.Mr = Mr
        self.My = My
        self.Mg = Mg

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the jumps of the cell cycle, the divisions, and the moves of every site.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        namespace = context
        s = namespace.get_value(self.target)
        cells = (s.g1, s.es, s.sg2m)
        opens = (s.open_0, s.open_1, s.open_2, s.open_3, s.open_4, s.open_5)
        free = [
            opened * (1 - sum(shift_member(cell, offset, boundary='fixed') for cell in cells))
            for opened, offset in zip(opens, self.offsets, strict=True)
        ]
        blocked: Expression = np.prod([1 - item for item in free])
        laws: list[DynamicLaw] = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('Rr') * s.g1 * (1 - blocked),
                        'change': {s.g1: -1, s.es: 1},
                    },
                },
            ),
            DynamicLaw(jumps={'jump': {'frequency': context.get_value('Ry') * s.es, 'change': {s.es: -1, s.sg2m: 1}}}),
        ]
        for offset, vacant in zip(self.offsets, free, strict=True):
            daughter = shift_member(s.g1, offset, boundary='fixed')
            laws.append(
                DynamicLaw(
                    jumps={
                        'jump': {
                            'frequency': context.get_value('Rg') / NEIGHBOURS * s.sg2m * vacant,
                            'change': {s.sg2m: -1, s.g1: 1, daughter: 1},
                        },
                    },
                ),
            )
            for cell, rate in zip(
                cells,
                (context.get_value('Mr'), context.get_value('My'), context.get_value('Mg')),
                strict=True,
            ):
                moved = shift_member(cell, offset, boundary='fixed')
                laws.append(
                    DynamicLaw(
                        jumps={
                            'jump': {'frequency': rate / NEIGHBOURS * cell * vacant, 'change': {cell: -1, moved: 1}},
                        },
                    ),
                )
        self.laws_: list[DynamicLaw] = laws


class CellCycleInvasionSystem(BaseSystem):
    """Cell invasion with the fluorescent cell cycle, after Carr et al. (2021).

    Melanoma cells on a triangular lattice pass through G1, early S, and S/G2/M, divide into two cells in G1 next to a
    vacancy, and move to vacant neighbouring sites, run by the Gillespie algorithm, as Wang et al. (2024, arXiv
    2409.19675, section 2.1.2) use it. A cell leaves G1 only while a neighbouring site is vacant, so a full lattice
    keeps its cells in G1. The lattice is a rhombus of `height` rows of `width` sites in axial coordinates, filled at a
    density, with a vacant scratch of the columns between two fractions of the width. The system has the group `cells`
    of sites and the observables `g1_cells`, `es_cells`, and `sg2m_cells`, the number of cells in every phase, the
    summaries that ABC-SMC compares.

    Args:
        shape:
            The numbers of rows and of columns of sites of the rhombus, `(height, width)`.

        Rr:
            The rate per hour from G1 to early S.

        Ry:
            The rate per hour from early S to S/G2/M.

        Rg:
            The rate per hour of division.

        Mr:
            The rate per hour of moves of a cell in G1.

        My:
            The rate per hour of moves of a cell in early S.

        Mg:
            The rate per hour of moves of a cell in S/G2/M.

        density:
            The share of the sites outside the scratch that hold a cell at the start.

        scratch:
            The fractions of the width between which the columns start vacant, or `None` for no scratch.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells and their phases.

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
        - Carr et al. 2021
        - Simpson et al. 2018
        - Wang et al. 2024
    """

    _topics = ('cell cycle', 'invasion', 'lattice', 'stochastic', 'scratch assay')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (12, 24),
        Rr: float = 0.04,
        Ry: float = 0.17,
        Rg: float = 0.08,
        Mr: float = 0.25,
        My: float = 0.25,
        Mg: float = 0.25,
        density: float = 1.0,
        scratch: tuple[float, float] | None = (0.375, 0.625),
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = PHASE_OBSERVABLES,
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
        self.shape = shape
        self.Rr = Rr
        self.Ry = Ry
        self.Rg = Rg
        self.Mr = Mr
        self.My = My
        self.Mg = Mg
        self.density = density
        self.scratch = scratch

    def _build_system(self) -> System:
        """Return the sites of the lattice with the initial monolayer and its scratch."""
        height, width = self.shape
        rows, columns = np.divmod(np.arange(width * height), width)
        steps = ((0, 1), (0, -1), (1, 0), (-1, 0), (-1, 1), (1, -1))
        opens = {
            f'open_{index}': (
                (rows + row >= 0) & (rows + row < height) & (columns + column >= 0) & (columns + column < width)
            ).astype(float)
            for index, (row, column) in enumerate(steps)
        }
        rng = check_random_state(self.random_state)
        occupied = rng.random(width * height) < self.density
        if self.scratch is not None:
            low, high = self.scratch
            occupied &= ~((columns >= low * width) & (columns < high * width))
        shares = np.asarray(STEADY_SHARES) / sum(STEADY_SHARES)
        phases = rng.choice(len(PHASES), size=width * height, p=shares)
        cycle_phases = {phase: (occupied & (phases == index)).astype(float) for index, phase in enumerate(PHASES)}
        offsets = tuple(row * width + column for row, column in steps)
        cells = CellSiteElement('cells', **cycle_phases, **opens, n_members=width * height)
        cycle = CellCycleInvasionInteraction(
            'cycle',
            target='cells',
            offsets=offsets,
            Rr=self.Rr,
            Ry=self.Ry,
            Rg=self.Rg,
            Mr=self.Mr,
            My=self.My,
            Mg=self.Mg,
        )
        return System(self.label, components=[cells, cycle])


SYSTEM = 'cell_cycle_invasion'
PHASES = ('g1', 'es', 'sg2m')

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = CellCycleInvasionSystem(random_state=0).prepare().simulate(horizon=np.arange(49), observers=[observer])

# %%
# Cells per phase and the closing scratch
# ---------------------------------------
# The cells per phase are the observables of the system. The cells inside the scratch should rise as the edges invade
# it, and the cells in G1 should hold most of the monolayer, since a cell leaves G1 only next to a vacancy.

columns = np.arange(24 * 12) % 24
inside = (columns >= 9) & (columns < 15)
occupied = sum(np.asarray(trajectory.get_values(f'cells.{phase}')) for phase in PHASES)
fig, (phases, scratch) = plt.subplots(1, 2, figsize=(10, 4))
for phase, colour in zip(PHASES, ('tab:red', 'gold', 'tab:green'), strict=True):
    phases.plot(trajectory.times, trajectory.get_values(f'{phase}_cells'), color=colour, label=phase)
phases.set_xlabel('time (hours)')
phases.set_ylabel('cells')
phases.set_title('Cells per phase')
phases.legend()
scratch.plot(trajectory.times, occupied[:, inside].sum(axis=1), color='black')
scratch.set_xlabel('time (hours)')
scratch.set_ylabel('cells inside the scratch')
scratch.set_title('The edges invade the scratch')
fig.tight_layout()
plt.show()

# %%
# Calibrating the transition out of G1 by ABC-SMC
# -----------------------------------------------
# The counts of the three phases at 48 hours are the summaries of Carr et al. ABC-SMC compares them for every
# simulation with those of one run at `Rr = 0.1`, with a uniform prior on `Rr` between 0.01 and 0.5 and a small budget
# of simulations. The weighted posterior should concentrate around the true rate.

truth = CellCycleInvasionSystem(shape=(6, 12), Rr=0.1, random_state=1).prepare().simulate(horizon=np.arange(49.0))
times = np.arange(0.0, 49.0, 12.0)
data = {
    f'{phase}_cells': (times, np.interp(times, truth.times, truth.get_values(f'{phase}_cells'))) for phase in PHASES
}


def final_counts(series):
    """Return the cells of every phase at the last data time."""
    return [series[f'{phase}_cells'][-1] for phase in PHASES]


posterior = calibrate(
    CellCycleInvasionSystem(shape=(6, 12), random_state=0),
    data,
    {'Rr': (0.01, 0.5)},
    method='abc_smc',
    method_params={'summary': final_counts, 'n_samples': 30, 'max_simulations': 90},
    random_state=0,
)
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(posterior.samples['Rr'], bins=20, weights=posterior.weights, color='tab:blue', alpha=0.7, label='posterior')
ax.axvline(0.1, color='black', linestyle='--', label='true rate')
ax.axvline(posterior.estimates['Rr'], color='tab:red', label=f'median {posterior.estimates["Rr"]:.3f}')
ax.set_xlabel('rate from G1 to early S (per hour)')
ax.set_ylabel('weight')
ax.set_title('ABC-SMC on the counts of the phases')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The cells invade the scratch, a full lattice keeps its cells in
# G1, the phases are observables, and ABC-SMC compares the three phase counts.

check_system(CellCycleInvasionSystem(random_state=0))


def _cells(run):
    """Return the occupation of every site at every frame."""
    return sum(np.asarray(run.get_values(f'cells.{phase}')) for phase in PHASES)


run = CellCycleInvasionSystem(shape=(12, 24), random_state=0).prepare().simulate(horizon=48)
columns = np.arange(24 * 12) % 24
inside = (columns >= 9) & (columns < 15)
occupied = _cells(run)
assert occupied[0][inside].sum() == 0
assert occupied[-1][inside].sum() > 5
assert np.all((occupied == 0) | (occupied == 1))

full = CellCycleInvasionSystem(shape=(6, 10), Mr=0.0, My=0.0, Mg=0.0, scratch=None, random_state=0)
run = full.prepare().simulate(horizon=48)
assert np.all(_cells(run).sum(axis=1) == 60)
g1 = run.get_values('g1_cells')
assert np.all(g1 == g1[0])
assert run.get_values('es_cells')[-1] < run.get_values('es_cells')[0]

run = CellCycleInvasionSystem(shape=(6, 12), random_state=1).prepare().simulate(horizon=10)
total = sum(run.get_values(f'{phase}_cells') for phase in PHASES)
np.testing.assert_array_equal(total, _cells(run).sum(axis=1))

# The ABC-SMC run of the script above, on the final counts of the three phases, compares three statistics.
result = posterior
assert result.diagnostics['summaries'] == 3
assert 0.01 <= result.estimates['Rr'] <= 0.5
