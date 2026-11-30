"""Solver of Monte Carlo sampling that sweeps the lattice once per unit of time."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ..._tags import SolverTags, Tags
from ._lattice import LatticeSolver


class MonteCarloSolver(LatticeSolver):
    """A solver of Monte Carlo sampling that sweeps a lattice once per unit of time.

    Every unit of time visits each site once and redraws its value by the sampling law of the lattice, such as a spin of
    a magnet that flips with the Boltzmann weight of its neighbours, so a cold magnet of 64 spins lines up within 50
    sweeps. It samples magnets, lattice gases, and the opinions of voters on a grid.

    Read more in the user guide, under Solvers.

    See Also:
        LatticeSolver: Applies the laws of a lattice in order.
        MetropolisSolver: Samples states by the Boltzmann weight of an objective.

    Examples:
        >>> from skcomplex.core.engine.solvers import MonteCarloSolver, Step
        >>> from skcomplex.systems.physics.statistical_mechanics import IsingSystem
        >>> problem = IsingSystem(size=8, temperature=1.0).prepare().simulate(until=0).problem
        >>> step = Step(0.0, problem.initial_state, problem.initial_parameters, 50.0)
        >>> bool(abs(MonteCarloSolver().prepare(problem).run(step).state_.mean()) > 0.9)
        True
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'Monte Carlo sampling',
                time=frozenset({'discrete'}),
                space=frozenset({'cell complex', 'hypergraph', 'lattice', 'network', 'phase space'}),
                law_forms=frozenset({'sampling'}),
                orders=frozenset({'integer'}),
                stepwise=True,
            ),
        )
