"""
# Phone adoption

Hamill and Gilbert model how British households took up fixed-line phones from 1951. A household buys a phone
once its income passes a threshold, but only if a neighbour already has one to call. Incomes grow every year, so the
phones spread outwards from the rich upper-class quarter in an S-shaped adoption curve, lagging behind the households
that could already afford one.
"""

# %%
# Nine hundred households live on a 30 by 30 torus, the upper and the lower class each in one quadrant and the middle
# class in the other two. Incomes grow by 2 percent a year, and a phone costs an income of 1.2. The blueprint shows
# the households in 1969, eighteen years in, when the phones (yellow) have filled the upper-class quarter and are
# spreading through the middle class.

import math
from collections import deque
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state

UPPER = 0
MIDDLE = 1
LOWER = 2
INCOME_SIGMA = 0.6
MOORE = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
OBSERVABLES = (Observable('share', group='households', variable='phone'),)


@runtime_checkable
class HouseholdView(AgentViewProtocol, Protocol):
    """Household as its rule sees it, with its `income` and its `phone`."""

    income: float
    phone: float


class HouseholdElement(Element):
    """Household whose income grows every year.

    It gets a phone when it can afford one and a neighbour has one, with the growth and the threshold that the adoption
    holds, beside the social class of every household.

    Args:
        label:
            The label of the agent or group.

        income:
            The initial income, relative to the mean income at the start.

        phone:
            1 for a household with a phone and 0 otherwise.

        n_members:
            The number of households, or `None` for one.

        space:
            The space the households live on, or `None` for none.

        values:
            More values by name, such as the cells `x` and `y` of the households on a lattice, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'phone', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        income: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        phone: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.income = income
        self.phone = phone


class AdoptionInteraction(Interaction):
    """Growth of the incomes of households and their adoption of a phone.

    Every year the income of every household grows by the rate `growth`, `income' = income (1 + growth)`. Then the
    households decide one after the other in a new random order, and a household gets a phone when its income reaches
    the `threshold` and one of its neighbours has a phone, so phones spread along chains of affording neighbours within
    a year.

    Args:
        label:
            The label of the interaction.

        target:
            The households, on the cells of a lattice.

        growth:
            The yearly growth rate of the incomes.

        threshold:
            The income from which a household can afford a phone.

        social_class:
            The class of every household, 0 for the upper, 1 for the middle, and 2 for the lower class, which scales
            its income at the start and groups the adoption by class.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'households',
        growth: float = 0.02,
        threshold: Annotated[float, RealSet.closed_open(0, oo)] = 1.2,
        social_class: Annotated[npt.ArrayLike, PerMember('target'), NN] = float(MIDDLE),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.growth = growth
        self.threshold = threshold
        self.social_class = social_class

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the incomes and the adoption of phones as the rules of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context, update=self._grow),
            DynamicLaw(target=context, update=self._adopt),
        ]

    def _grow(self, system: SystemView) -> None:
        """Grow the income of every household by a year."""
        growth = system.get_parameter('growth')
        for household in cast(list[HouseholdView], system.get_agents('target')):
            household.income *= 1 + growth

    def _adopt(self, system: SystemView) -> None:
        """Give a phone to every household that can afford it and has a neighbour with one, in a random order."""
        households = cast(list[HouseholdView], system.get_agents('target'))
        threshold = system.get_parameter('threshold')
        for index in system.random_state.permutation(len(households)):
            household = households[int(index)]
            if household.alive and not household.phone and household.income >= threshold:
                household.phone = float(
                    any(
                        isinstance(neighbor, HouseholdView) and neighbor.phone for neighbor in household.get_neighbors()
                    ),
                )


class PhoneAdoptionSystem(BaseSystem):
    """Hamill and Gilbert's adoption of fixed-line phones by British households.

    The adoption starts from 1951. One household lives in every cell of a torus. The upper class lives in the top left
    quadrant, the lower class in the bottom left, and the middle class elsewhere, so neighbours tend to be alike.
    Incomes are lognormal, scaled by class and normalised to a mean of 1, and grow every year. A household gets a phone
    once its income reaches the threshold and one of its eight neighbours has a phone. Households decide one after the
    other in a new random order every year, so phones spread along chains of affording neighbours within a year. The
    first owners are a cluster of affording households grown from the richest upper-class household.

    The system has the group `households` and the share of households with a phone `share`.

    Args:
        shape:
            The number of columns and rows.

        growth:
            The yearly growth rate of incomes.

        threshold:
            The income from which a household can afford a phone.

        initial_share:
            The share of households with a phone at the start.

        class_incomes:
            The income scale of the upper, middle, and lower classes.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Hamill and Gilbert 2016
    """

    _topics = ('diffusion', 'adoption', 'network effect', 'agents')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (30, 30),
        growth: float = 0.02,
        threshold: float = 1.2,
        initial_share: float = 0.1,
        class_incomes: Sequence[float] = (1.6, 1.0, 0.6),
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.growth = growth
        self.threshold = threshold
        self.initial_share = initial_share
        self.class_incomes = class_incomes

    @staticmethod
    def _get_social_classes(width: int, height: int) -> Array:
        """Return the class of every cell.

        It is upper in the top left quadrant, lower in the bottom left, else middle.
        """
        columns, rows = np.meshgrid(np.arange(width), np.arange(height), indexing='ij')
        left, top = columns < width // 2, rows >= height // 2
        return np.where(left & top, UPPER, np.where(left & ~top, LOWER, MIDDLE)).ravel().astype(float)

    @staticmethod
    def _seed_network(incomes: Array, classes: Array, shape: tuple[int, int], threshold: float, share: float) -> Array:
        """Return the initial owners.

        They are grown from the richest upper-class household over affording neighbours.
        """
        width, height = shape
        owners = np.zeros(len(incomes))
        seed = int(np.argmax(np.where(classes == UPPER, incomes, -np.inf)))
        queue, target = deque([seed]), round(share * len(incomes))
        while queue and owners.sum() < target:
            cell = queue.popleft()
            if owners[cell] or incomes[cell] < threshold:
                continue
            owners[cell] = 1.0
            column, row = divmod(cell, height)
            queue.extend(((column + dx) % width) * height + (row + dy) % height for dx, dy in MOORE)
        return owners

    def _build_system(self) -> System:
        """Return the system of the households on a torus and their adoption."""
        width, height = (int(side) for side in self.shape)
        rng = check_random_state(self.random_state)
        classes = self._get_social_classes(width, height)
        scales = np.asarray(self.class_incomes, dtype=float)[classes.astype(int)]
        incomes = scales * rng.lognormal(0.0, INCOME_SIGMA, len(classes))
        incomes /= incomes.mean()
        owners = self._seed_network(incomes, classes, (width, height), self.threshold, self.initial_share)
        columns, rows = np.divmod(np.arange(width * height), height)
        households = HouseholdElement(
            'households',
            income=incomes,
            phone=owners,
            n_members=width * height,
            space=LatticeSpace((width, height), boundary='periodic'),
            values={'x': columns, 'y': rows},
        )
        return System(
            self.label,
            elements=[households],
            interactions=[
                AdoptionInteraction(
                    'adoption',
                    target='households',
                    growth=self.growth,
                    threshold=self.threshold,
                    social_class=classes,
                ),
            ],
        )


SYSTEM = 'phone_adoption'
THRESHOLD, YEARS = 1.2, 50

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = PhoneAdoptionSystem(random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=18)

# %%
# Adoption against affordability
# ------------------------------
# Over fifty years, a household needs both the income and a neighbour with a phone, so in every class the share with
# a phone should rise along an S-curve below the share that can afford one, starting with the upper class, and the lag
# should be longest for the lower class, whose quarter the phones reach last.

system = PhoneAdoptionSystem(random_state=0)
trajectory = system.prepare().simulate(horizon=YEARS)
frames = range(len(trajectory.times))
households = [trajectory.get_agents('households', frame).values for frame in frames]
classes = system.system_.get_params()['adoption__social_class']
fig, (by_class, overall) = plt.subplots(1, 2, figsize=(10, 4))
for index, name in enumerate(np.unique(classes)):
    members = classes == name
    owners = [values['phone'][members].mean() for values in households]
    affording = [(values['income'][members] >= THRESHOLD).mean() for values in households]
    by_class.plot(1951 + trajectory.times, owners, color=f'C{index}', label=f'class {int(name)} with a phone')
    by_class.plot(1951 + trajectory.times, affording, '--', color=f'C{index}', lw=0.8)
by_class.set_xlabel('year')
by_class.set_ylabel('share of households')
by_class.set_title('Phones (solid) lag affordability (dashed)')
by_class.legend(fontsize=8)
overall.plot(1951 + trajectory.times, trajectory.get_values('share'), label='with a phone')
overall.plot(
    1951 + trajectory.times,
    [(values['income'] >= THRESHOLD).mean() for values in households],
    '--',
    label='can afford one',
)
overall.set_xlabel('year')
overall.set_ylabel('share of all households')
overall.set_title('An S-shaped adoption curve')
overall.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, adoption only spreads and reaches only households that can afford a phone,
# and the adoption holds the growth of the incomes and the social class of every household.

check_system(PhoneAdoptionSystem(random_state=0))


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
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


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


observables = PhoneAdoptionSystem(random_state=0).prepare().observables_
trajectory = _run(PhoneAdoptionSystem(shape=(20, 20), random_state=0).prepare().system_, 50, observables=observables)
share = trajectory.get_values('share')
assert np.all(np.diff(share) >= 0)
assert share[-1] > 2 * share[0]
households = _agents(trajectory, 'households', 50)
assert np.all(households['income'][households['phone'] == 1] >= 1.2)
stuck = _run(
    PhoneAdoptionSystem(shape=(20, 20), threshold=100.0, random_state=0).prepare().system_,
    20,
    observables=observables,
).get_values('share')
assert set(stuck.tolist()) == {0.0}

composite = PhoneAdoptionSystem(shape=(10, 10), random_state=0).prepare().system_
assert (composite.get_params()['adoption__growth'], composite.get_params()['adoption__threshold']) == (0.02, 1.2)
still = _run(composite.set_params(adoption__growth=0.0), 5)
assert np.array_equal(_agents(still, 'households', 5)['income'], _agents(still, 'households', 0)['income'])

classes = PhoneAdoptionSystem(shape=(4, 4), random_state=0).prepare().system_.get_params()['adoption__social_class']
assert sorted(set(np.asarray(classes).tolist())) == [0.0, 1.0, 2.0]
