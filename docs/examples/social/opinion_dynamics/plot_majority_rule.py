"""
# Majority rule

Every voter on a lattice takes the majority opinion of its Moore neighbourhood, itself included. Isolated dissenters
convert at once, so the random salt-and-pepper start coarsens within a few steps into smooth domains of agreement,
which then freeze, because a flat boundary has a majority on each side. Across the whole lattice the rule amplifies
whichever opinion starts in the majority.
"""

# %%
# On a 100 by 100 lattice the voters hold opinion 1 with probability one half. The blueprint shows the opinions after
# 20 synchronous steps, frozen into domains.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from skcomplex.analysis import domains
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, IntArray, Observable, Role, check_random_state

MAJORITY = 5
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev', 'center': True})


class MajorityVoterElement(Element):
    """Cell that takes the majority opinion of its Moore neighbourhood.

    The neighbourhood includes the cell itself. The majority rule is a `MajorityRuleInteraction` of the lattice, which
    `MajorityRuleSystem` adds.

    Args:
        label:
            The label of the cell or the lattice group.

        opinion:
            The initial opinion, 0 or 1.

        space:
            The space with one member per site, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.opinion = opinion


class MajorityRuleInteraction(Interaction):
    """Majority rule of voters on a lattice: every voter takes the opinion of most of its Moore neighbourhood.

    The neighbourhood holds the voter and its eight neighbours, so it has no ties, and a voter takes opinion 1 when at
    least five of the nine hold it.

    Args:
        label:
            The label of the interaction.

        target:
            The voters whose state `opinion` the rule updates.
    """

    def __init__(self, label: str, *, target: Role = 'voters') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _is_majority(total: IntArray) -> npt.NDArray[np.bool_]:
        """Return whether the opinions 1 of a Moore neighbourhood are a majority.

        The neighbourhood has nine cells.
        """
        return total >= MAJORITY

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the majority rule of the opinions as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        opinion = context.target.opinion
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=opinion,
                update=self._is_majority,
                update_params={'neighborhood': MOORE, 'rule': 'totalistic'},
                label=self.label,
            ),
        ]


class MajorityRuleSystem(BaseSystem):
    """Voters that take the majority opinion of their neighbourhood.

    The opinions coarsen into domains. Every step every voter takes the opinion of the majority of its eight Moore
    neighbours and keeps its own when they tie, the majority rule of Argun et al. (2021, section 4.3). The system has
    the opinions `voters.opinion`.

    Args:
        shape:
            The number of rows and columns.

        density:
            The probability that a voter starts with opinion 1.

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
        - Argun et al. 2021
        - Gärtner and Zehmakan 2017
    """

    _topics = ('lattice', 'opinion', 'voting')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        density: float = 0.5,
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
        self.density = density

    @staticmethod
    def _get_random_cells(
        shape: Sequence[int],
        density: float,
        random_state: int | np.random.Generator | None,
    ) -> Array:
        """Return cells that are 1 with a probability and 0 otherwise."""
        return (check_random_state(random_state).random(tuple(shape)) < density).astype(float)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        values = self._get_random_cells(self.shape, self.density, self.random_state)
        return System(
            self.label,
            elements=[
                MajorityVoterElement('voters', opinion=values, space=LatticeSpace(tuple(self.shape))),
            ],
            interactions=[
                MajorityRuleInteraction('majority', target='voters'),
            ],
        )


SYSTEM = 'majority_rule'
STEPS = 20

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = MajorityRuleSystem(density=0.5, random_state=0).prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Coarsening, freezing, and amplification
# ---------------------------------------
# The interface density, the share of neighbouring pairs that disagree, should fall from its random value of one half
# and stop within a few steps as the domains freeze. Repeated over initial densities, the final share of opinion 1
# should follow an S-shaped curve steeper than the diagonal: a majority of 55 percent grows to a larger one, and a
# minority shrinks.

grids = trajectory.get_lattice('voters.opinion')
densities = np.linspace(0.3, 0.7, 17)
finals = [
    MajorityRuleSystem(density=density, random_state=0)
    .prepare()
    .simulate(horizon=STEPS)
    .get_values('voters.opinion')[-1]
    .mean()
    for density in densities
]
fig, (interfaces, amplification) = plt.subplots(1, 2, figsize=(10, 4))
interface = domains(grids, kind='interface-density', times=trajectory.times)
interfaces.plot(interface.times, interface.density, 'o-', ms=3)
interfaces.set_xlabel('step')
interfaces.set_ylabel('interface density')
interfaces.set_title('Domains form and freeze')
amplification.plot(densities, finals, 'o-', label='after 20 steps')
amplification.plot([0.3, 0.7], [0.3, 0.7], 'k:', label='initial share')
amplification.set_xlabel('initial share of opinion 1')
amplification.set_ylabel('final share of opinion 1')
amplification.set_title('The majority is amplified')
amplification.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and synchronous majority voting settles into fixed or blinking
# domains.


def _discordant(trajectory, frame):
    """Return the share of the edges of a frame whose ends hold different opinions."""
    snapshot = trajectory.get_network(frame)
    opinions = trajectory.get_values('voters.opinion')[frame]
    return float(np.mean(opinions[snapshot.sources] != opinions[snapshot.targets]))


check_system(MajorityRuleSystem(density=0.5, random_state=0))

# Synchronous majority voting settles into domains that are fixed or blink with period two.
trajectory = MajorityRuleSystem(shape=(50, 50), random_state=0).prepare().simulate(horizon=np.arange(51.0))
opinions = trajectory.get_values('voters.opinion')
changes = np.abs(np.diff(opinions, axis=0)).sum(axis=1)
assert changes[0] > 100
assert changes[-1] < 25
assert np.array_equal(opinions[-1], opinions[-3])
