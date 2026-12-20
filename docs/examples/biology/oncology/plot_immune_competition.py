"""
# Immune competition

Tumour cells and immune cells are distributions over activity classes, the progression of the tumour cells and the
activation of the immune cells. Tumour cells proliferate, active immune cells destroy them, and tumour cells inhibit
the immune cells. When the immune activation is above its threshold the tumour density decays to zero, and below it
the tumour escapes and grows.
"""

# %%
# The immune cells start at an activation of 0.75, above the threshold `growth / (kill immune) = 0.3`. The blueprint
# shows the tumour density, which decays to zero within a few time units.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression

from shared.biology.populations import PopulationDensityElement
from shared.checks import check_system
from shared.general.kinetics import EncounterInteraction
from skcomplex.core.components.laws.utils import moment
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, KineticSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


def activity_grid(classes: int) -> npt.NDArray[np.float64]:
    """Return the activity of every class, evenly spaced from 0 to 1.

    Args:
        classes:
            The number of activity classes.

    Returns:
        activities:
            The activity of every class.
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
    """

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


SYSTEM = 'immune_competition'

# The distributions have no spatial view that shows the outcome, so the primary view is the tumour density over the run.
whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/tumour_density', name='tumour density', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = ImmuneCompetitionSystem().prepare().simulate(observers=[observer], horizon=np.arange(101) * 0.1)

# %%
# The activation threshold
# ------------------------
# While `kill activation immune` exceeds `growth`, the immune cells destroy tumour cells faster than they divide. The
# tumour density after 20 time units should fall below its initial value above the activation 0.3, and rise above it
# below, where the growing tumour inhibits the immune cells further.


def final_density(activation):
    """Return the tumour density after 20 time units for an initial immune activation."""
    run = ImmuneCompetitionSystem(activation=activation).prepare().simulate(horizon=np.arange(2) * 20.0)
    return run.get_values('tumour_density')[-1]


activations = np.linspace(0.0, 1.0, 5)
densities = [final_density(activation) for activation in activations]
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(activations, np.maximum(densities, 1e-12), marker='o', label='tumour density at t = 20')
ax.axhline(0.05, color='grey', linestyle=':', label='initial tumour density')
ax.axvline(0.3, color='black', linestyle='--', label='threshold growth / (kill immune)')
ax.set_xlabel('initial immune activation')
ax.set_ylabel('tumour density')
ax.set_title('The immune response clears the tumour above the threshold')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the tumour density decays above the immune activation
# threshold and grows below it.

check_system(ImmuneCompetitionSystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


for activation, decays in ((0.75, True), (1.0, True), (0.0, False), (0.25, False)):
    density = ImmuneCompetitionSystem(activation=activation).prepare().simulate(horizon=_frames(20, 5))
    density = density.get_values('tumour_density')
    assert bool(density[-1] < density[0]) is decays
    assert bool(density[-1] > density[0]) is not decays

# The system of encounters alone validates and starts with the particle solver.
assert ImmuneCompetitionSystem(solver=KineticSolver()).prepare().simulate(horizon=0).times.tolist() == [0.0]
