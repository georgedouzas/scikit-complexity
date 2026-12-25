"""
# Employment takeover

On a checkerboard of employers and workers, every worker copies the colour of the employer to its right, and every
employer follows a majority of its four workers. From a random start the colours organize into two large regions
whose border creeps for a while, then freezes after about forty steps.
"""

# %%
# The example builds `EmploymentTakeoverSystem` on a periodic 32 by 32 checkerboard, with half of the employers and
# half of the workers coloured at random, and runs for 50 steps. Naming the colour field as primary puts its view first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state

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
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=colour,
                update=self._follow_employer,
                update_params={'neighborhood': NEIGHBORS, 'reads': reads},
                label='workers',
            ),
            DynamicLaw(
                target=colour,
                update=self._follow_workers,
                update_params={'neighborhood': NEIGHBORS, 'reads': reads},
                label='employers',
            ),
        ]


class EmploymentTakeoverSystem(BaseSystem):
    """The employment takeover system on a periodic checkerboard.

    Half of each kind is coloured at random. The system has the colours `cells.colour`, and the takeover holds the
    employers `takeover.employer`.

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
    """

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


SYSTEM = 'employment_takeover'

system = EmploymentTakeoverSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='cells/colour')
trajectory = system.prepare().simulate(horizon=np.arange(51), observers=[observer])

# %%
# A frozen state
# --------------
# The rules are deterministic, so the run should reach a fixed point or a short cycle: the number of cells that change
# colour should drop quickly and then reach zero, and the shares of coloured employers and workers should freeze.

colours = trajectory.get_lattice('cells.colour')
employers = np.reshape(trajectory.get_values('takeover.employer')[0], colours.shape[1:]) > 0
changes = np.sum(colours[1:] != colours[:-1], axis=(1, 2))
fig, (activity, shares) = plt.subplots(1, 2, figsize=(10, 4))
activity.plot(trajectory.times[1:], changes, 'o-', markersize=3)
activity.set_xlabel('step')
activity.set_ylabel('cells that change colour')
activity.set_title('The colours freeze')
shares.plot(trajectory.times, colours[:, employers].mean(axis=1), label='employers coloured 1')
shares.plot(trajectory.times, colours[:, ~employers].mean(axis=1), label='workers coloured 1')
shares.set_ylim(0, 1)
shares.set_xlabel('step')
shares.set_ylabel('share')
shares.set_title('Shares of the two colours')
shares.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, gives the same run twice, and ends in a fixed point or a
# short cycle.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


check_system(EmploymentTakeoverSystem(random_state=0))

first = _run(EmploymentTakeoverSystem(random_state=0), 60, dt=1).get_values('cells.colour')
second = _run(EmploymentTakeoverSystem(random_state=0), 60, dt=1).get_values('cells.colour')
assert np.array_equal(first, second)
assert any(np.array_equal(first[-1], first[-1 - period]) for period in (1, 2))
