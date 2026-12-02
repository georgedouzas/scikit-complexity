"""Advance rewriting systems one generation per step."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np

from ....core import SolverTags, Tags
from ....core.engine.problems import RunState
from ....core.engine.solvers import BaseSolver
from ....core.errors import SolverError
from ....core.types import Array, StructureState
from ._patch_kernel import PatchKernel
from ._patch_structure import PatchStructure
from ._rewriting_problem import RewritingProblem
from ._word_kernel import WordKernel
from ._word_structure import WordStructure


class RewritingSolver(BaseSolver[RewritingProblem]):
    """A solver of rewriting systems, one generation per unit of time.

    It rewrites every structure in parallel once per generation. The structures live next to the state vector, whose
    components are their symbol, prototile, or label counts and sizes. Stochastic productions draw from the simulation's
    random stream.

    Unlike `IterationSolver`, which applies a map to a state vector of fixed size, it rewrites structures that grow.
    Choose it when a system holds words or patches.

    It appears in many fields. It grows plants in botany, fractal curves and tilings in mathematics, and the
    Thue-Morse sequence in computer science.

    Examples:
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.rewriting import (
        ...     ProductionLaw, RewritingInteraction, RewritingSolver, WordElement
        ... )
        >>> laws = [ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')]
        >>> growth = RewritingInteraction('growth', target='algae', laws=laws)
        >>> system = System(
        ...     elements=[WordElement('algae', axiom='A')], interactions=[growth], solver=RewritingSolver(), until=5
        ... )
        >>> trajectory = system.prepare().simulate()
        >>> trajectory.get_values('algae.size').tolist()
        [1.0, 2.0, 3.0, 5.0, 8.0, 13.0]
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'rewriting system',
                time=frozenset({'discrete'}),
                law_forms=frozenset({'rewriting'}),
                orders=frozenset({'integer'}),
                stepwise=True,
            ),
        )

    def _prepare(self, problem: RewritingProblem | None) -> None:
        """Prepare the structures at generation 0.

        Args:
            problem:
                The compiled problem.

        Raises:
            SolverError:
                No problem is given.
        """
        if problem is None:
            error_msg = 'The rewriting solver prepares for a compiled rewriting problem, but got none.'
            raise SolverError(error_msg)
        super()._prepare(problem)
        self.systems_ = problem.rewriting
        self.structures_: dict[str, WordStructure | PatchStructure] = {
            item.path: item.prepare(problem.initial_parameters).values_ for item in self.systems_
        }
        self._collect()

    def _get_state(self) -> Array:
        """Return the state vector of the counts and sizes of the current structures."""
        counts: list[float] = []
        for item in self.systems_:
            structure = self.structures_[item.path]
            if isinstance(item, WordKernel) and isinstance(structure, WordStructure):
                counts += item.get_counts(structure)
            if isinstance(item, PatchKernel) and isinstance(structure, PatchStructure):
                counts += item.get_counts(structure)
        return np.asarray(counts, dtype=float)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Rewrite every structure once per generation from `t` to `until`.

        Args:
            t:
                The current generation.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The generation to advance to.

        Returns:
            state:
                The counts and sizes at generation `until`.
        """
        for generation in range(round(until - t)):
            state = RunState(t + generation, x, p, self.random_state_)
            self.structures_ = {item.path: item.apply(state).values_ for item in self.systems_}
        return self._get_state()

    def _collect(self) -> None:
        """Set the snapshot of the current structures and their measures.

        Later generations do not change the snapshot.
        """
        reporters: dict[str, float] = {}
        for path, structure in self.structures_.items():
            if structure.has_geometry:
                reporters[f'{path}.length'] = structure.get_length()
                reporters[f'{path}.area'] = structure.get_area()
        self.events_ = []
        self.snapshot_ = StructureState(dict(self.structures_), reporters)
