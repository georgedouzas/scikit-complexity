"""Solver that applies every law of a lattice once per step."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping

from ..._tags import SolverTags, Tags
from ...types import Array
from ..problems import RunState
from ..problems._cascade_kernel import CascadeRecord
from ._solver import Solver


class LatticeSolver(Solver):
    """A solver that applies every law of a lattice once per step.

    The laws are local rules, drives, relaxations, and sampling laws, such as rule 30 that sets each cell from itself
    and its two neighbours, applied in the order they are declared at the time of the start of the step. The boundary
    laws apply after every step, a relaxation records every cascade, and an update law with an activity records every
    burst of activity, as events. A sampling law makes every unit of time a Monte Carlo sweep that redraws each site,
    such as a spin of a magnet that flips with the Boltzmann weight of its neighbours. It runs cellular automata,
    sandpiles, forest fires, magnets, and the opinions of voters on a grid.

    Read more in the user guide, under Solvers.

    Args:
        schedules:
            The schedule of the laws by label, such as `{'move': 'random'}`, the order in which the members of a law
            update at each step, or `None` for the schedule of each law. A label without a schedule updates its members
            synchronously, and a local rule also takes `'random-sequential'`, `'random-site'`,
            `'checkerboard'`, and `'colored'`.

    See Also:
        MetropolisSolver: Samples states by the Boltzmann weight of an objective.
        IterationSolver: Applies a map without a lattice.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.spaces import LatticeSpace, Neighborhood
        >>> from skcomplex.engine.solvers import LatticeSolver
        >>> from skcomplex.systems import System
        >>> rule_30 = {(1, 0, 0): 1, (0, 1, 1): 1, (0, 1, 0): 1, (0, 0, 1): 1}
        >>> row = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})
        >>> rule = Interaction('rule', roles={'target': 'cells'}, laws=lambda s: [DynamicLaw(target=s.target.alive,
        ...     update=rule_30, update_params={'neighborhood': row, 'rule': 'table'})])
        >>> cells = Element('cells', values={'alive': np.eye(11)[5]}, space=LatticeSpace(11))
        >>> system = System(elements=[cells], interactions=[rule], solver=LatticeSolver()).prepare()
        >>> system.simulate(horizon=1).get_values('cells.alive')[-1].astype(int).tolist()
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    """

    def __init__(
        self,
        *,
        schedules: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.schedules = schedules

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'lattice dynamics',
                other_forms=frozenset({'Monte Carlo sampling'}),
                time=frozenset({'discrete'}),
                space=frozenset({'cell complex', 'hypergraph', 'lattice', 'network', 'phase space'}),
                law_forms=frozenset({'boundary', 'lattice', 'map', 'sampling'}),
                orders=frozenset({'integer'}),
                stepwise=True,
            ),
        )

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Apply the lattice laws once per integer time step from `t` up to `until`.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector after the last whole step.
        """
        state = x.copy()
        self._record_activity(t, state, p, first=True)
        for step in range(round(t), math.floor(until + 1e-9)):
            current = RunState(float(step), state, p, self.random_state_)
            for item in self.problem_.lattice:
                result = item.apply(current).values_
                if isinstance(result, CascadeRecord):
                    self.locator_.records.append(result)
            state = self._get_bounded(float(step + 1), state, p)
            self._record_activity(float(step + 1), state, p)
        return state
