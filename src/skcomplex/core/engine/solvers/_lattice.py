"""Solver of lattice dynamics and Monte Carlo sampling that applies every lattice law once per step."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math

from ..._tags import SolverTags, Tags
from ...types import Array
from ..problems import RunState
from ..problems._cascade_kernel import _CascadeRecord
from ._solver import Solver


class LatticeSolver(Solver):
    """A solver that applies every law of a lattice once per step.

    The laws are local rules, drives, and relaxations, such as rule 30 that sets each cell from itself and its two
    neighbours. They apply in the order they are declared and read the time at the start of the step, as maps do. The
    boundary laws apply after every step at its end time, and a relaxation records the size, duration, area, and profile
    of every cascade as an event. An update law with an activity records every burst of activity connected in space and
    time as an event, read at the start of the run and at the end of every step. It also runs Monte Carlo sampling,
    where every unit of time is a sweep that visits each site once and redraws its value by the sampling law of the
    lattice, such as a spin of a magnet that flips with the Boltzmann weight of its neighbours, so a cold magnet of 64
    spins lines up within 50 sweeps. It runs cellular automata, the sandpiles of earthquakes, the fires of a forest,
    magnets, lattice gases, and the opinions of voters on a grid.

    Read more in the user guide, under Solvers.

    See Also:
        MetropolisSolver: Samples states by the Boltzmann weight of an objective.
        IterationSolver: Applies a map without a lattice.

    Examples:
        >>> from skcomplex.core.engine.solvers import LatticeSolver
        >>> from skcomplex.systems.computer_science.automata import ElementaryAutomatonSystem
        >>> system = ElementaryAutomatonSystem(30, size=11, solver=LatticeSolver()).prepare()
        >>> system.simulate(until=1).get_values('cells.alive')[-1].astype(int).tolist()
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
        >>> from skcomplex.core.engine.solvers import Step
        >>> from skcomplex.systems.physics.statistical_mechanics import IsingSystem
        >>> problem = IsingSystem(size=8, temperature=1.0).prepare().simulate(until=0).problem
        >>> step = Step(0.0, problem.initial_state, problem.initial_parameters, 50.0)
        >>> bool(abs(LatticeSolver().prepare(problem).run(step).state_.mean()) > 0.9)
        True
    """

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
            current = RunState(float(step), state, p, self.rng_)
            for item in self.problem_.lattice:
                result = item.run(current).values_
                if isinstance(result, _CascadeRecord):
                    self.locator_.records.append(result)
            state = self._get_bounded(float(step + 1), state, p)
            self._record_activity(float(step + 1), state, p)
        return state
