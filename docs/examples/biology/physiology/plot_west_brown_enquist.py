"""
# West-Brown-Enquist

A space-filling distribution network of area-preserving vessels ends in capillaries of one size in every organism. The
number of capillaries, the metabolic rate, grows as the blood volume, the mass, to the power 3/4, Kleiber's law.
"""

# %%
# The static system is solved once for a tree of six branchings, and the observer saves its one frame with the default
# blueprint, whose primary view is the tree with the radii of its vessels.

import math
import time
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import oo, pi
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import ConstraintLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.components.spaces import BaseSpace, NetworkSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role


class BranchingVesselElement(Element):
    """Vessels of a space-filling branching network, with their sizes and levels.

    Args:
        label:
            The label of the vessel or of the group on the edges.

        r:
            The radius.

        l:
            The length.

        volume:
            The volume.

        terminal:
            Whether the vessel is a capillary.

        level:
            The level of the vessel, 1 for the aorta's daughters and `depth` for the capillaries.

        space:
            The space whose sites hold one member each, or `None` for one member.

        on:
            `'edges'` for one member per edge of a network space, or `None` for one per site.
    """

    def __init__(
        self,
        label: str,
        *,
        r: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        l: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        volume: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        terminal: Annotated[float | Array, RealSet.closed(0, 1)] = 0.0,
        level: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.r = r
        self.l = l
        self.volume = volume
        self.terminal = terminal
        self.level = level


class VesselSizingInteraction(Interaction):
    """Sizes of the vessels of a space-filling branching network, set by their levels.

    The sizes make the network minimize transport energy.

    Every vessel branches into `n` daughters. Area-preserving branching gives the radii the ratio `n^(-1/2)` between
    levels and space filling the lengths the ratio `n^(-1/3)`, and the capillaries at the last level `depth` have the
    same radius `r_c` and length `l_c` in every organism, so `r = r_c n^((depth - level) / 2)`, `l = l_c n^((depth -
    level) / 3)`, and the volume of the vessel is `pi r^2 l`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the vessels, whose values are `r`, `l`, `volume`, `terminal`, and `level`.

        depth:
            The level of the capillaries.

        n:
            The branching ratio.

        r_c:
            The radius of a capillary.

        l_c:
            The length of a capillary.
    """

    _law_classes = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        depth: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        n: Annotated[float, RealSet.open(1, oo)] = 2.0,
        r_c: Annotated[float, RealSet.open(0, oo)] = 1.0,
        l_c: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.depth = depth
        self.n = n
        self.r_c = r_c
        self.l_c = l_c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the radius, the length, the volume, and the capillary flag of the vessel.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, p = context.target, context
        height = p.depth - s.level
        self.laws_ = [
            ConstraintLaw(s.r == p.r_c * p.n ** (height / 2), target=s.r),
            ConstraintLaw(s.l == p.l_c * p.n ** (height / 3), target=s.l),
            ConstraintLaw(s.volume == pi * s.r**2 * s.l, target=s.volume),
            ConstraintLaw(s.terminal == where(s.level > p.depth - 1 / 2, 1, 0), target=s.terminal),
        ]


class WestBrownEnquistSystem(BaseSystem):
    """The distribution network of West, Brown, and Enquist.

    It is a space-filling tree of invariant capillaries.

    The tree branches `n` ways at every level down to the capillaries at level `depth`. The metabolic rate is
    proportional to the number of capillaries, `n^depth`, and the body mass to the blood volume, which the
    area-preserving and space-filling vessels make `V = pi r_c^2 l_c n^depth (n^(depth / 3) - 1) / (n^(1 / 3) - 1)`,
    which grows as `n^(4 depth / 3)` for deep trees. So the metabolic rate scales as the mass to the power 3/4,
    Kleiber's law, which the exponent between consecutive depths approaches from below. A `sweep` over `depth`
    fits it. The system has the radii `vessels.r`, lengths `vessels.l`, and volumes `vessels.volume` on the edges of the
    tree and the observables `blood_volume` and `capillaries` of the catalog, which a run passes in `observables`.

    Args:
        depth:
            The level of the capillaries, the number of branchings.

        n:
            The branching ratio.

        r_c:
            The radius of a capillary.

        l_c:
            The length of a capillary.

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
        - West, Brown, and Enquist 1997
        - Ribeiro and Netto 2024
    """

    _topics = ('allometry', 'kleiber law', 'fractal network', 'static', 'metabolic scaling')

    def __init__(
        self,
        *,
        depth: int = 6,
        n: int = 2,
        r_c: float = 1.0,
        l_c: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('blood_volume', group='vessels', variable='volume', kind='sum'),
            Observable('capillaries', group='vessels', variable='terminal', kind='sum'),
        ),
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
        self.depth = depth
        self.n = n
        self.r_c = r_c
        self.l_c = l_c

    def _build_system(self) -> System:
        """Return the system of the distribution network of West."""
        graph = nx.balanced_tree(self.n, self.depth)
        space = NetworkSpace(graph).prepare()
        _, children = space.edges_[None]
        levels = nx.single_source_shortest_path_length(graph, 0)
        vessels = BranchingVesselElement(
            'vessels',
            level=np.array([levels[int(child)] for child in children], dtype=float),
            space=space,
            on='edges',
        )
        sizing = VesselSizingInteraction(
            'sizing',
            target='vessels',
            depth=float(self.depth),
            n=float(self.n),
            r_c=self.r_c,
            l_c=self.l_c,
        )
        return System(self.label, elements=[vessels], interactions=[sizing], space=space)


SYSTEM = 'west_brown_enquist'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = WestBrownEnquistSystem().prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Kleiber's law
# -------------
# Trees of growing depth should give metabolic rates on a power law of the mass whose exponent rises towards 3/4.

depths = [2, 3, 4, 5, 6]
volumes, capillaries = [], []
for depth in depths:
    run = WestBrownEnquistSystem(depth=depth).prepare().simulate(horizon=1.0)
    volumes.append(run.get_values('blood_volume')[-1])
    capillaries.append(run.get_values('capillaries')[-1])
exponents = np.diff(np.log(capillaries)) / np.diff(np.log(volumes))
fig, (law, slope) = plt.subplots(1, 2, figsize=(11, 4.5))
law.loglog(volumes, capillaries, 'o-', label='trees')
law.loglog(volumes, capillaries[-1] * (np.array(volumes) / volumes[-1]) ** 0.75, '--', label='slope 3/4')
law.set_xlabel('blood volume (mass)')
law.set_ylabel('capillaries (metabolic rate)')
law.set_title('Metabolic rate against mass')
law.legend()
slope.plot(depths[1:], exponents, 'o-')
slope.axhline(0.75, color='black', linestyle='--')
slope.set_xlabel('depth of the tree')
slope.set_ylabel('local exponent')
slope.set_title('The exponent approaches 3/4 from below')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the volume and the capillaries are the sums of West, Brown, and
# Enquist, the exponent rises towards Kleiber's 3/4, and one more level takes less than four times as long.


def _totals(levels):
    """Return the blood volume and the number of capillaries of a tree of a depth."""
    run = WestBrownEnquistSystem(depth=levels).prepare().simulate(horizon=1.0)
    return float(run.get_values('blood_volume')[-1]), float(run.get_values('capillaries')[-1])


check_system(WestBrownEnquistSystem())

for levels in (3, 5):
    volume, capillaries = _totals(levels)
    assert capillaries == 2**levels
    expected = math.pi * 2**levels * (2 ** (levels / 3) - 1) / (2 ** (1 / 3) - 1)
    assert abs(volume - expected) <= 1e-9 * expected

sizes = np.array([_totals(levels) for levels in (3, 4, 5, 6)])
exponents = np.diff(np.log(sizes[:, 1])) / np.diff(np.log(sizes[:, 0]))
assert np.all(np.diff(exponents) > 0)
assert 0.65 < exponents[-1] < 0.75

durations = {}
for levels in (7, 8):
    runs = []
    for _ in range(2):
        start = time.perf_counter()
        WestBrownEnquistSystem(depth=levels).prepare().simulate(horizon=1.0)
        runs.append(time.perf_counter() - start)
    durations[levels] = min(runs)
assert durations[8] < 4 * durations[7]
