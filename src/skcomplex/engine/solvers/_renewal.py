"""Exact stepper of renewal processes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ..._tags import SolverTags, Tags
from ...types import Array
from ._solver import Solver


class RenewalSolver(Solver):
    """A solver that runs renewal processes exactly, from renewal to renewal.

    Every member renews on its own clock, with waiting times of any law, such as a walker that rests for a heavy tailed
    time before each jump, and the solver jumps from one renewal to the next without a time grid. A frame holds the
    values that the last renewal at or before its time set. It runs walkers trapped in a glass, neurons that fire, and
    machines that fail and are repaired.

    Read more in the user guide, under Solvers.

    See Also:
        GillespieSolver: Runs jumps whose waiting times have no memory.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import JumpLaw
        >>> from skcomplex.core.components.laws.utils import draw
        >>> from skcomplex.core.components.spaces import ContinuousSpace
        >>> from skcomplex.core.systems import System
        >>> jumps = Interaction('jumps', roles={'target': 'walkers'}, laws=lambda s: [JumpLaw(
        ...     waiting=draw('wait', 'pareto', b=0.5, scale=1.0),
        ...     reset={x: x + draw(f'jump{i}', 'norm', loc=0, scale=1.0) for i, x in enumerate(s.target.x)})])
        >>> walkers = Element('walkers', values={'x': np.zeros((3, 2))}, n_members=3)
        >>> system = System(elements=[walkers], interactions=[jumps], space=ContinuousSpace(n_dim=2)).prepare()
        >>> run = system.simulate(horizon=[0.0, 10.0])
        >>> type(system.system_.solver_).__name__, run.get_values('walkers.x').shape
        ('RenewalSolver', (2, 3, 2))
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'renewal process',
                time=frozenset({'continuous'}),
                law_forms=frozenset({'boundary', 'constraint', 'jump', 'noise', 'rate', 'renewal'}),
                noise=frozenset({'diagonal'}),
                orders=frozenset({'integer'}),
                renewing=True,
            ),
        )

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Fire every renewal from time `t` up to time `until`, each member in time order.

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
                The state vector at time `until`.
        """
        clock = self.renewals_
        if until <= t or clock is None:
            return x
        clock.begin(t, x, p)
        return self._get_bounded(until, clock.fire_until(until, x, p), p)
