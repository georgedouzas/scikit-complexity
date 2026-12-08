"""Kinetic theory of active particles for tumour and immune cells.

The theory describes the competition between tumour and immune cells.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from ....core.components.laws.utils import moment
from ....core.components.spaces import LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.kinetics import EncounterInteraction
from ..common.populations import PopulationDensityElement


def activity_grid(classes: int) -> npt.NDArray[np.float64]:
    """Return the activity of every class, evenly spaced from 0 to 1.

    Args:
        classes:
            The number of activity classes.

    Returns:
        activities:
            The activity of every class.

    Examples:
        >>> from skcomplex.systems.biology.oncology import activity_grid
        >>> activity_grid(5).tolist()
        [0.0, 0.25, 0.5, 0.75, 1.0]
    """
    return np.linspace(0.0, 1.0, classes)


def step_table(classes: int, step: int, fields: int = 1) -> npt.NDArray[np.float64]:
    """Return the transition table that moves a candidate one class up or down.

    The candidate stays at the end classes.

    Args:
        classes:
            The number of activity classes of the candidate.

        step:
            `1` to move up and `-1` to move down.

        fields:
            The number of activity classes of the field.

    Returns:
        table:
            The transition table `A[h, k, i]`.

    Examples:
        >>> from skcomplex.systems.biology.oncology import step_table
        >>> step_table(3, -1)[:, 0].tolist()
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    """
    table = np.zeros((classes, fields, classes))
    for candidate in range(classes):
        table[candidate, :, min(max(candidate + step, 0), classes - 1)] = 1.0
    return table


def cell_density(s: SimpleNamespace, activities: npt.NDArray[np.float64]) -> Expression:
    """Return the density of a population of cells.

    It is the order-0 moment of its distribution.

    Args:
        s:
            The namespace of one member of the distribution.

        activities:
            The activity of every class.

    Returns:
        density:
            The order-0 moment.
    """
    return moment(s.x, 0, activities)


def mean_activity(s: SimpleNamespace, activities: npt.NDArray[np.float64]) -> Expression:
    """Return the mean activity of a population of cells.

    Args:
        s:
            The namespace of one member of the distribution.

        activities:
            The activity of every class.

    Returns:
        mean:
            The normalized first moment.
    """
    return moment(s.x, 1, activities, normalized=True)


def immune_observables(classes: int) -> list[Observable]:
    """Return the tumour density, mean progression, and mean immune activation.

    The progression is the mean tumour progression of the system.

    Args:
        classes:
            The number of activity classes.

    Returns:
        observables:
            The observables, each reading the moments of a distribution.

    Examples:
        >>> from skcomplex.systems.biology.oncology import immune_observables
        >>> [item.label for item in immune_observables(5)]
        ['tumour_density', 'tumour_progression', 'immune_activation']
    """
    activities = activity_grid(classes)
    return [
        Observable('tumour_density', partial(cell_density, activities=activities), group='tumour'),
        Observable('tumour_progression', partial(mean_activity, activities=activities), group='tumour'),
        Observable('immune_activation', partial(mean_activity, activities=activities), group='immune'),
    ]


class ImmuneCompetitionSystem(BaseSystem):
    """The kinetic system of the competition between tumour cells and immune cells.

    Tumour cells and immune cells are distributions over activity classes, the progression of tumour cells and the
    activation of immune cells, held by site groups on a lattice of the classes. Tumour cells proliferate in the host
    and progress, active immune cells destroy them, and tumour cells inhibit the activation of immune cells. The tumour
    starts in the lowest progression class and the immune cells in the class nearest `activation`. While `kill
    activation immune` exceeds `growth`, the immune response wins and the tumour density decays. Below that threshold
    the tumour grows, inhibits the immune cells further, and escapes. The system has the distributions `tumour` and
    `immune`, the host `host`, and the interactions `growth` and `competition`. Its standard observables are the tumour
    density, the mean tumour progression, and the mean immune activation.

    `simulate()` runs to time 40 in frames 0.5 apart by default.

    Args:
        classes:
            The number of activity classes of both distributions.

        activation:
            The initial activation of the immune cells, between 0 and 1.

        tumour:
            The initial density of tumour cells.

        immune:
            The density of immune cells.

        growth:
            The proliferation rate of tumour cells.

        progression:
            The rate at which tumour cells progress one class.

        kill:
            The rate at which fully active immune cells destroy tumour cells.

        inhibition:
            The rate at which the most progressed tumour cells inhibit immune cells.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Bellomo et al. 2017
        - Bellomo and Delitala 2008
        - Bellomo, Bellouquid, and Delitala 2004

    Examples:
        >>> from skcomplex.systems.biology.oncology import ImmuneCompetitionSystem
        >>> [item.label for item in ImmuneCompetitionSystem().prepare().system_.elements]
        ['tumour', 'immune', 'host']
    """

    _horizon = np.arange(81) * 0.5

    _topics = ('tumour', 'immune', 'kinetic', 'distribution')

    @staticmethod
    def _get_classes_of(system: System) -> int:
        """Return the number of activity classes of a system.

        It is the size of its tumour distribution.
        """
        return int(np.size(next(item.x for item in system.elements if item.label == 'tumour')))

    def __init__(
        self,
        *,
        classes: int = 5,
        activation: float = 0.75,
        tumour: float = 0.05,
        immune: float = 1.0,
        growth: float = 0.3,
        progression: float = 0.05,
        kill: float = 1.0,
        inhibition: float = 0.2,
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
        self.classes = classes
        self.activation = activation
        self.tumour = tumour
        self.immune = immune
        self.growth = growth
        self.progression = progression
        self.kill = kill
        self.inhibition = inhibition

    def _build_system(self) -> System:
        """Return the system of the competition between tumour cells and immune cells."""
        activities = activity_grid(self.classes)
        activation_rates = np.tile(activities, (self.classes, 1))
        tumour_density = np.zeros(self.classes)
        tumour_density[0] = self.tumour
        immune_density = np.zeros(self.classes)
        immune_density[int(np.argmin(np.abs(activities - self.activation)))] = self.immune
        system = System(
            self.label,
            elements=[
                PopulationDensityElement(
                    'tumour',
                    x=tumour_density,
                    space=LatticeSpace(self.classes, boundary='fixed'),
                ),
                PopulationDensityElement(
                    'immune',
                    x=immune_density,
                    space=LatticeSpace(self.classes, boundary='fixed'),
                ),
                PopulationDensityElement('host', x=[1.0], n_members=1),
            ],
            interactions=[
                EncounterInteraction(
                    'proliferation',
                    candidate='tumour',
                    field='host',
                    rate=lambda _: self.growth,
                    outcome='proliferative',
                ),
                EncounterInteraction(
                    'progression',
                    candidate='tumour',
                    field='host',
                    rate=lambda _: self.progression,
                    kernel=lambda _: step_table(self.classes, 1),
                ),
                EncounterInteraction(
                    'destruction',
                    candidate='tumour',
                    field='immune',
                    rate=lambda _: activation_rates * self.kill,
                    outcome='destructive',
                ),
                EncounterInteraction(
                    'inhibition',
                    candidate='immune',
                    field='tumour',
                    rate=lambda _: activation_rates * self.inhibition,
                    kernel=lambda _: step_table(self.classes, -1, self.classes),
                ),
            ],
            space=LatticeSpace(self.classes, boundary='fixed'),
        )
        return system.set_params(observables=tuple(immune_observables(ImmuneCompetitionSystem._get_classes_of(system))))
