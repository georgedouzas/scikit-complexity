"""
# Closed contour cell exchange

Eight cells in a closed ring each run the logistic map on their concentration of signalling molecules and take up a
share of the next cell's molecules. In a calm environment, `r = 2.5`, the cells start apart and synchronize within about
ten steps to one common concentration, an equilibrium inside the stability domain of Mihailović et al. The view
shows the eight concentrations converging onto one line.
"""

# %%
# The example builds `ClosedContourCellExchangeSystem` with 8 cells, the logistic parameter `r = 2.5`, the coupling
# `c = 0.1`, and the affinity `p = 0.5`, with concentrations drawn between 0.2 and 0.8. The run lasts 40 steps, and the
# blueprint shows the concentrations of all cells over the whole run.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import SR, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import shift_member
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state


class ContourCellElement(Element):
    """Logistic cell of a closed contour that takes up molecules of the next cell.

    It takes up the signalling molecules of the next cell through a power map.

    `ContourUptakeInteraction` iterates `x_i <- (1 - c_i) r x_i (1 - x_i) + c_i x_{i+1}^{p_i}`, where the logistic map
    is the intracellular dynamics, `c_i` the share of the exchange with the environment between the cells, and `p_i`
    the affinity of the cell for the uptake, both held by the interaction with one value per cell. The last cell of the
    contour takes up from the first.

    Args:
        label:
            The label of the group of cells.

        x:
            The initial concentration of signalling molecules in the cell, between 0 and 1.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ContourUptakeInteraction(Interaction):
    """Uptake of every cell of a contour from the next cell.

    It is `x_i <- (1 - c_i) r x_i (1 - x_i) + c_i x_{i+1}^p_i`, with the growth rate `r` of the logistic map.

    It is the map form of coupling to the next member of the group, with the power `x_{i+1}^{p_i}` of the next cell
    combined with the logistic map of the cell. The last cell of the contour takes up from the first.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of cells.

        r:
            The growth rate of the logistic map of a cell.

        c:
            The coupling of every cell to the next one.

        p:
            The affinity of every cell for the uptake of signalling molecules.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 2.5,
        c: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.1,
        p: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r
        self.c = c
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the logistic map of every cell mixed with the power uptake from the next cell.

        Args:
            context:
                The namespace of the group of cells.
        """
        super()._prepare(context)
        member = context.target
        uptake = shift_member(member.x, 1) ** context.p * SR(1)
        mixed = (1 - context.c) * context.r * member.x * (1 - member.x) + context.c * uptake
        self.laws_: list[BaseLaw] = [UpdateLaw(member.x, mixed)]


class ClosedContourCellExchangeSystem(BaseSystem):
    """The exchange of signalling molecules between logistic cells.

    The cells are arranged in a closed contour.

    Every cell runs the logistic map on its concentration and takes up a share `c_i` of its next state from the next
    cell through the power map `x_{i+1}^{p_i}`, `x_i <- (1 - c_i) r x_i (1 - x_i) + c_i x_{i+1}^{p_i}`. Mihailović et
    al. show that an equilibrium is asymptotically stable for every coupling when every `x_i` lies in `((r - 1) / 2r, (r
    + 1) / 2r)` and above `p_{i-1}^(1 / (1 - p_{i-1}))`. In this domain the cells synchronize to a common concentration,
    and a chaotic environment, `r` near 4, desynchronizes them. The system has the concentrations `cells.x`, cell `i +
    1` next to cell `i`.

    Args:
        n_cells:
            The number of cells of the contour.

        r:
            The logistic parameter of every cell.

        c:
            The coupling of every cell to the next, one value or one per cell.

        p:
            The affinity of every cell for the uptake, one value or one per cell.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial concentrations, uniform between 0.2 and 0.8.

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
        - Mihailović et al. 2023
    """

    _topics = ('map', 'logistic', 'coupled maps', 'ring', 'synchronization', 'cell communication')

    def __init__(
        self,
        *,
        n_cells: int = 8,
        r: float = 2.5,
        c: float | Sequence[float] = 0.1,
        p: float | Sequence[float] = 0.5,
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
        self.n_cells = n_cells
        self.r = r
        self.c = c
        self.p = p

    def _build_system(self) -> System:
        """Return the exchange of signalling molecules between logistic cells."""
        rng = check_random_state(self.random_state)
        cells = ContourCellElement(
            'cells',
            x=rng.uniform(0.2, 0.8, self.n_cells),
            n_members=self.n_cells,
        )
        uptake = ContourUptakeInteraction(
            'uptake',
            target='cells',
            r=self.r,
            c=np.broadcast_to(np.asarray(self.c, dtype=float), self.n_cells).copy(),
            p=np.broadcast_to(np.asarray(self.p, dtype=float), self.n_cells).copy(),
        )
        return System(self.label, elements=[cells], interactions=[uptake])


SYSTEM = 'closed_contour_cell_exchange'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/cells',
        name='concentrations',
        axis_x=rrb.TimeAxis(view_range=whole_run),
        defaults=[rr.SeriesLines.from_fields(widths=2.0)],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = ClosedContourCellExchangeSystem(r=2.5, random_state=0).prepare().simulate(observers=[observer], horizon=40)

# %%
# Stability domain and desynchronization
# --------------------------------------
# An equilibrium is stable for every coupling when it lies in `((r - 1) / 2r, (r + 1) / 2r)` and above
# `p^(1 / (1 - p)) = 0.25`. Swept through `r`, the synchronized equilibrium should stay inside the shaded domain while
# the cells agree, and the cells should split onto many values once the logistic map turns chaotic near `r = 3.6`.

rates = np.linspace(2.0, 4.0, 41)
fig, (diagram, spread) = plt.subplots(1, 2, figsize=(10, 4))
spreads = []
for rate in rates:
    late = (
        ClosedContourCellExchangeSystem(r=rate, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(201))
        .get_values('cells.x')[-30:]
    )
    diagram.plot(np.full(late.size, rate), late.ravel(), '.', markersize=2, color='tab:blue')
    spreads.append(np.ptp(late, axis=1).max())
diagram.fill_between(rates, (rates - 1) / (2 * rates), (rates + 1) / (2 * rates), color='tab:green', alpha=0.2)
diagram.set_xlabel('logistic parameter r')
diagram.set_ylabel('concentration of the cells, last 30 steps')
diagram.set_title('Synchronized equilibria lie in the stability domain')
spread.semilogy(rates, np.maximum(spreads, 1e-16), 'o-', markersize=3)
spread.set_xlabel('logistic parameter r')
spread.set_ylabel('largest spread between cells')
spread.set_title('The cells desynchronize in a chaotic environment')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the contour cells synchronize at a stable equilibrium in its
# domain and not in a chaotic environment, and every cell mixes its logistic map with the power of the next.

check_system(ClosedContourCellExchangeSystem(r=2.5, random_state=0))

stable = ClosedContourCellExchangeSystem(r=2.5, random_state=0).prepare().simulate(horizon=np.arange(201.0))
stable = stable.get_values('cells.x')
chaotic = ClosedContourCellExchangeSystem(r=3.9, random_state=0).prepare().simulate(horizon=np.arange(201.0))
chaotic = chaotic.get_values('cells.x')
equilibrium = stable[-1]
assert np.ptp(stable[-20:], axis=0).max() < 1e-9
assert np.ptp(equilibrium) < 1e-9
assert (2.5 - 1) / 5 < equilibrium[0] < (2.5 + 1) / 5
assert equilibrium[0] > 0.5 ** (1 / (1 - 0.5))
assert np.ptp(chaotic[-20:], axis=1).max() > 0.1

x, r, c, p = np.array([0.2, 0.5, 0.7]), 3.0, np.array([0.1, 0.2, 0.3]), np.array([0.5, 1.0, 2.0])
mixing = System(
    elements=[ContourCellElement('cells', x=x, n_members=3)],
    interactions=[ContourUptakeInteraction('uptake', target='cells', r=r, c=c, p=p)],
)
found = mixing.prepare().simulate(horizon=1).get_values('cells.x')[-1]
np.testing.assert_allclose(found, (1 - c) * r * x * (1 - x) + c * np.roll(x, -1) ** p)
