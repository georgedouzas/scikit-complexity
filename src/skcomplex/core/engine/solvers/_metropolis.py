"""Define the solver that samples states with the Boltzmann weight of an objective."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from ..._tags import SolverTags, Tags
from ...components.spaces import BaseNeighborhood
from ...errors import ValidationError
from ...types import Array
from ..problems import Problem
from ._lattice import LatticeSolver
from ._solver import Solver


class MetropolisSolver(Solver):
    """A solver that samples states by the Boltzmann weight of an objective.

    Every unit of time is one sweep in which each target state takes a proposal `x + step * N(0, 1)`, kept with the
    chance `min(1, exp(-(U_new - U) / T))` at the temperature `T`, so states with low objective come up often and high
    ones rarely. With `moves` it samples the members of a group on a lattice, a network, or the edges of a cell complex
    one by one, such as the spins of a magnet flipped by `moves={'spins.spin': 'flip'}`, where the objective is the
    local energy of a member over the temperature. Each move, `'flip'`, `'random-value'`, `'rotate'`, `'gaussian'`,
    `'cluster'`, or a function `move(values, random)`, is kept by `rule`, `'metropolis'`, `'glauber'`, or `'heat-bath'`,
    in the order of `schedule`. It samples a particle in a well, the spins of a magnet, and the parameters of a model
    from a posterior.

    Read more in the user guide, under Solvers.

    See Also:
        MinimizeSolver: Finds the minimum of the objective, the limit of zero temperature.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import ObjectiveLaw
        >>> from skcomplex.core.components.laws.utils import neighbors
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.engine.solvers import MetropolisSolver
        >>> from skcomplex.core.systems import System
        >>> ising = Interaction('ising', roles={'target': 'spins'},
        ...     laws=lambda s: [ObjectiveLaw(-s.target.spin * neighbors(s.target.other.spin), s.target.spin)])
        >>> spin = np.random.default_rng(0).choice([-1.0, 1.0], 64)
        >>> spins = Element('spins', values={'spin': spin}, space=LatticeSpace((8, 8)))
        >>> solver = MetropolisSolver(moves={'spins.spin': 'flip'})
        >>> system = System(elements=[spins], interactions=[ising], solver=solver, random_state=0).prepare()
        >>> abs(float(system.simulate(horizon=50).get_values('spins.spin')[-1].mean()))
        1.0
    """

    def __init__(
        self,
        *,
        temperature: float = 1.0,
        step: float = 0.1,
        moves: Mapping[str, str | Callable[..., object]] | None = None,
        rule: str = 'metropolis',
        schedule: str = 'auto',
        neighborhood: BaseNeighborhood | None = None,
        values: Mapping[str, Sequence[float]] | None = None,
        width: float = 1.0,
    ) -> None:
        """Store the settings of the solver.

        Args:
            temperature:
                The temperature `T` of the Boltzmann weight, in the units of the objective.

            step:
                The width of a proposal.

            moves:
                The move of every state of the members of a group that the solver samples member by member, by its
                dotted name, such as `{'spins.s': 'flip'}`, or `None` to sample the states of single elements.

            rule:
                The acceptance of the moves of members, `'metropolis'`, `'glauber'`, or `'heat-bath'`.

            schedule:
                The order of the moves of members, `'checkerboard'`, `'colored'`, `'random-sequential'`, or `'auto'`
                for the checkerboard when the lattice allows it and the random sequential order otherwise.

            neighborhood:
                The neighbourhood the local objective of a member reduces over, or `None` for the von Neumann
                neighbourhood of a square lattice.

            values:
                The values a random-value move draws from, by the dotted name of the state.

            width:
                The largest change of a rotation, or the deviation of a Gaussian move.
        """
        super().__init__()
        self.temperature = temperature
        self.step = step
        self.moves = moves
        self.rule = rule
        self.schedule = schedule
        self.neighborhood = neighborhood
        self.values = values
        self.width = width

    def _get_member_solver(self) -> LatticeSolver:
        """Return the solver of the sweeps of members, which carries the moves."""
        return _MemberMetropolisSolver(metropolis=self)

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'static solution',
                time=frozenset({'static'}),
                space=frozenset(
                    {'cell complex', 'continuous', 'hypergraph', 'lattice', 'network', 'none', 'phase space'},
                ),
                law_forms=frozenset({'objective'}),
                orders=frozenset({'integer'}),
            ),
        )

    def _check(self) -> None:
        """Raise an error for a temperature or a step that is not positive."""
        super()._check()
        for name, value in {'temperature': self.temperature, 'step': self.step}.items():
            if not value > 0:
                error_msg = f'The {name} of MetropolisSolver must be positive, but it is {value!r}.'
                raise ValidationError(error_msg)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the solver for a problem, reading the objective."""
        super()._prepare(context)
        self.evaluate_ = self._get_objective_function(self.problem_)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Return the state after one sweep of proposals per unit of time until `until`.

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
                The state vector at `until`.
        """
        state = np.asarray(x, dtype=float).copy()
        energy, _ = self.evaluate_(state, p)
        for _ in range(max(1, math.ceil(until - t - 1e-9))):
            for index in self.problem_.objective_targets:
                proposal = state.copy()
                proposal[index] += self.step * self.random_state_.standard_normal()
                proposed, _ = self.evaluate_(proposal, p)
                if self.random_state_.random() < math.exp(min(0.0, -(proposed - energy) / self.temperature)):
                    state, energy = proposal, proposed
        return state


class _MemberMetropolisSolver(LatticeSolver):
    """A solver of the sweeps of members by the moves of a Metropolis solver.

    The compiler reads the moves of `metropolis` to turn the objective of every member into a Monte Carlo sweep.

    Args:
        metropolis:
            The Metropolis solver whose moves the sweeps follow.
    """

    def __init__(
        self,
        *,
        metropolis: MetropolisSolver,
    ) -> None:
        super().__init__()
        self.metropolis = metropolis
