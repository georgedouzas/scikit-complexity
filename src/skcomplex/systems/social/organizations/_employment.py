"""Employment systems: employers and workers on a checkerboard.

They follow each other's colours.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state

TAKEOVER = 3
KEEP = 2
NEIGHBORS = Neighborhood('lattice', {'offsets': ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))})


class WorkplaceElement(Element):
    """Cell of the employment takeover system.

    It is an employer, white 0 or black 1, or a worker, red 0 or blue 1. Employers and workers alternate like the
    squares of a checkerboard. Every step each worker first takes the colour of the employer to its right, at `x + 1`.
    Then each employer turns black when at least three of its four workers are blue, stays as it is when two are, and
    turns white otherwise. The two phases are local rule interactions of the lattice, which `EmploymentTakeoverSystem`
    adds, and the takeover holds which cells are employers.

    Args:
        label:
            The label of the cell or the lattice group.

        colour:
            The initial colour, 0 or 1.

        space:
            The space with one member per site, or `None` for one member.

    Examples:
        >>> from skcomplex.systems.social.organizations import WorkplaceElement
        >>> WorkplaceElement('cell', colour=1).colour
        1
    """

    def __init__(
        self,
        label: str,
        *,
        colour: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.colour = colour


class EmploymentTakeoverInteraction(Interaction):
    """Colours of workers and employers that follow each other on a checkerboard.

    Every step each worker first takes the colour of the employer to its right, and then each employer takes the colour
    of three or four of its four workers, keeping its own colour on a tie of two.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `colour` the rules update.

        employer:
            Whether every cell is an employer, 1, or a worker, 0, in the order of the sites of the lattice.

    Examples:
        >>> from skcomplex.systems.social.organizations import EmploymentTakeoverInteraction
        >>> EmploymentTakeoverInteraction('takeover', target='cells').target
        'cells'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'cells',
        employer: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.employer = employer

    @staticmethod
    def _follow_employer(*values: Array, **kwargs: object) -> Array:
        """Return the colours after every worker follows its employer.

        Every worker takes the colour of the employer at `x + 1`.
        """
        colours, employers = values[:5], values[5:]
        return np.where(employers[0] > 0, colours[0], colours[1])

    @staticmethod
    def _follow_workers(*values: Array, **kwargs: object) -> Array:
        """Return the colours after every employer follows its workers.

        Every employer counts its workers of colour 1 and follows a majority of three.
        """
        colours, employers = values[:5], values[5:]
        count = sum(colours[1:])
        following = np.where(count >= TAKEOVER, 1.0, np.where(count == KEEP, colours[0], 0.0))
        return np.where(employers[0] > 0, following, colours[0])

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the workers following their employers, then the employers following their workers, as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        colour = context.target.colour
        reads = (colour, context.employer)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(colour, self._follow_employer, neighborhood=NEIGHBORS, reads=reads, label='workers'),
            UpdateLaw(colour, self._follow_workers, neighborhood=NEIGHBORS, reads=reads, label='employers'),
        ]


class EmploymentTakeoverSystem(BaseSystem):
    """The employment takeover system on a periodic checkerboard.

    Half of each kind is coloured at random. The system has the colours `cells.colour`, and the takeover holds the
    employers `takeover.employer`.

    `simulate()` runs to time 50 in frames 1 apart by default.

    Args:
        shape:
            The numbers of rows and columns of the grid, both even.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Chesney 2021

    Examples:
        >>> from skcomplex.systems.social.organizations import EmploymentTakeoverSystem
        >>> EmploymentTakeoverSystem(shape=(4, 4), random_state=0).prepare().system_.elements[0].colour.size
        16
    """

    _horizon = np.arange(51.0)

    _topics = ('lattice', 'employment', 'takeover', 'deterministic')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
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
        self.shape = shape

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        rows, columns = np.indices(tuple(self.shape))
        employers = ((rows + columns) % 2 == 0).astype(float)
        colours = np.zeros(tuple(self.shape))
        for kind in (1.0, 0.0):
            cells = np.flatnonzero(employers.ravel() == kind)
            colours.ravel()[rng.choice(cells, len(cells) // 2, replace=False)] = 1.0
        cells = WorkplaceElement('cells', colour=colours, space=LatticeSpace(tuple(self.shape)))
        takeover = EmploymentTakeoverInteraction('takeover', target='cells', employer=employers.ravel())
        return System(self.label, elements=[cells], interactions=[takeover])
