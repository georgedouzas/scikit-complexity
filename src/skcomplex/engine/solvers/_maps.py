"""Iterate discrete maps, one application per unit of time."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping

from ..._tags import SolverTags, Tags
from ...types import Array
from ..compile._phase import _Phase
from ..problems import Problem
from ._base import BaseSolver
from ._solver import Solver


class IterationSolver(Solver):
    """A solver that applies a discrete map once per unit of time.

    Every step applies the update laws once, such as `x ← r x (1 - x)` of the logistic map, which takes 0.2 to 0.592 and
    then 0.894 at `r = 3.7`. A map that draws random numbers takes them from the solver's generator at every step, and a
    step may run its laws in named phases, each reading what the phases before it set, such as a count in the phase
    `count` and its copy in the phase `copy`. An update law with an activity records its runs of activity as events,
    read at the start of the run and at the end of every step. It runs the logistic map of a population, the cobweb of a
    market, and the layers of a neural network.

    Read more in the user guide, under Solvers.

    Args:
        phases:
            The named phases of a step after the default one, a dict of the settings of every phase by name, such
            as `{'count': {}, 'copy': {'period': 2}}`, in the order they run, which the `phase` of every update law
            names. A phase of period `k` runs every `k` steps, and its key `laws` lists the labels of the laws that
            run in it, such as `{'count': {'laws': ['payoff']}}`. Without phases, the phases of the update laws run in
            the order of their laws.

        schedules:
            The schedule of the laws by label, such as `{'move': 'random'}`, the order in which the members of a law
            update at each step, or `None` for the schedule of each law. A label without a schedule updates its members
            synchronously.

    See Also:
        LatticeSolver: Applies the laws of a lattice once per step.
        MesaSolver: Runs agents one step per unit of time.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.engine.solvers import IterationSolver
        >>> from skcomplex.systems import System
        >>> logistic = Interaction('logistic', roles={'target': 'map'}, laws=lambda s: [DynamicLaw(target=s.target.x,
        ...     update=3.7 * s.target.x * (1 - s.target.x))])
        >>> map_ = Element('map', values={'x': 0.2})
        >>> system = System(elements=[map_], interactions=[logistic], solver=IterationSolver()).prepare()
        >>> system.simulate(horizon=2).get_values('map.x').round(3).tolist()
        [0.2, 0.592, 0.894]
    """

    def __init__(
        self,
        *,
        phases: Mapping[str, Mapping[str, object]] | None = None,
        schedules: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.phases = phases
        self.schedules = schedules

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'discrete map',
                time=frozenset({'discrete'}),
                law_forms=frozenset({'boundary', 'linear program', 'map'}),
                orders=frozenset({'integer'}),
                stepwise=True,
            ),
        )

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the stepper for a problem."""
        super()._prepare(context)
        _Phase._get_phases_of(type(self).__name__, self.phases)
        problem = self.problem_
        BaseSolver._reject_hybrid(problem, type(self).__name__)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Apply the map once per integer time step from `t` up to `until`.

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
        update = self.problem_.update
        if update is None:
            return x
        drawn: tuple[object, ...] = (self.random_state_,) if self.problem_.stochastic else ()
        if drawn and self.draw_recorder_ is not None:
            drawn = (self.random_state_, self.draw_recorder_)
        accelerated = self.problem_.accelerated
        stepwise = self.draw_recorder_ is not None or bool(self.problem_.activities)
        if accelerated is not None and accelerated.iterate is not None and not stepwise:
            return accelerated.iterate(t, x, p, until, *drawn)
        state = x.copy()
        topology = self.problem_.topology
        self._record_activity(t, state, p, first=True)
        for step in range(round(t), math.floor(until + 1e-9)):
            following = update(float(step), state, p, *drawn)
            if topology is not None:
                fired = topology._decide(float(step), state, p, self.random_state_)
                following = topology._apply_fired(fired, float(step), following, p, self.random_state_)
            state = self._get_bounded(float(step + 1), following, p)
            self._record_activity(float(step + 1), state, p)
        return state
