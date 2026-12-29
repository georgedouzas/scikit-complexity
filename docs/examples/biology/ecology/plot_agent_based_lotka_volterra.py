"""
# Agent-based Lotka-Volterra

Prey and predators walk on a grid: prey breed where they are not crowded, predators eat the prey they meet and breed
after a meal. Their numbers cycle out of phase like the Lotka-Volterra equations, but demographic noise makes the
cycles irregular.
"""

# %%
# The example builds `AgentBasedLotkaVolterraSystem` with 300 prey and 60 predators on a 30 by 30 grid. The observer
# saves every step with the default blueprint, whose primary view shows the animals on the grid.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import BirthDeathInteraction, MovementInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, check_random_state


@runtime_checkable
class PredatorView(AgentViewProtocol, Protocol):
    """View of a predator, with its state and constants as attributes.

    The rules of `PredatorElement` read them with checked types.
    """

    meals: float


class PredatorElement(Element):
    """Predator that walks at random, eats prey, breeds after a meal, and dies.

    In its own activation a predator walks to a random neighbouring cell, eats and removes one random prey of the new
    cell, counted in `meals`, breeds with the probability `conversion` of its breeding after a meal, dies with the
    `probability` of its death, and digests its meals, by member interactions.

    Args:
        label:
            The label of the agent or group.

        meals:
            The prey the predator ate in the current step.

        constants:
            Further values by name, such as the cells `x` and `y` of the predators, or `None`.

        n_members:
            The number of predators, or `None` for one.

        space:
            The grid the predators walk on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {'radius': 0.4})

    def __init__(
        self,
        label: str,
        *,
        meals: Annotated[float | Array, NN] = 0.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
        self.meals = meals


class PreyElement(Element):
    """Prey that walks at random and gives birth when alone in its cell.

    In its own activation a prey walks to a random neighbouring cell and then gives birth with the `probability` of
    its birth when no other prey shares the new cell, by member interactions.

    Args:
        label:
            The label of the agent or group.

        constants:
            Further values by name, such as the cells `x` and `y` of the prey, or `None`.

        n_members:
            The number of prey, or `None` for one.

        space:
            The grid the prey walk on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {'radius': 0.3})

    def __init__(
        self,
        label: str,
        *,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members


class AgentBasedLotkaVolterraSystem(BaseSystem):
    """Prey and predators that walk on a grid, whose numbers cycle.

    Their numbers cycle like the Lotka-Volterra equations.

    Prey give birth only in cells they do not share with other prey, which limits their density, and predators eat prey
    they meet and breed after a meal. Demographic noise makes the cycles irregular and can end them by extinction. The
    system has the groups `prey` and `predators`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        prey:
            The initial number of prey.

        predators:
            The initial number of predators.

        birth:
            The probability that a prey gives birth at every step.

        conversion:
            The probability that a predator breeds after eating a prey.

        death:
            The probability that a predator dies at every step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells.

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
        - Lotka 1925
        - Volterra 1926
    """

    _topics = ('predator-prey', 'agents', 'grid', 'oscillation')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (30, 30),
        prey: int = 300,
        predators: int = 60,
        birth: Annotated[float, RealSet.closed(0, 1)] = 0.2,
        conversion: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        death: Annotated[float, RealSet.closed(0, 1)] = 0.1,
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
        self.prey = prey
        self.predators = predators
        self.birth = birth
        self.conversion = conversion
        self.death = death

    @staticmethod
    def _get_birth(prey: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the `probability` of its birth that a prey gives birth.

        It is zero when other prey share its cell.
        """
        if prey.get_agents_here(prey.group):
            return 0.0
        return system.get_constant('probability')

    @staticmethod
    def _get_conversion(predator: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `conversion` that a predator breeds in this step.

        It is the probability of breeding after a meal, and zero without one.
        """
        has_eaten = isinstance(predator, PredatorView) and predator.meals > 0
        return system.get_constant('conversion') if has_eaten else 0.0

    @staticmethod
    def _get_death(predator: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the `probability` of its death that a predator dies in a step."""
        return system.get_constant('probability') if isinstance(predator, PredatorView) else 0.0

    @staticmethod
    def _clear_meals(predator: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Clear the meals of a predator, which starts its next step hungry."""
        del system
        if isinstance(predator, PredatorView):
            predator.meals = 0.0

    @staticmethod
    def _feed(predator: AgentViewProtocol, system: SystemViewProtocol, *, prey: str) -> None:
        """Let a predator eat one prey of its cell, drawn at random among several, which dies."""
        groups = set(system.get_groups(prey))
        found = [other for other in predator.get_agents_here() if other.group in groups]
        if len(found) > 1:
            found = [found[int(index)] for index in system.random_state.permutation(len(found))[:1]]
        for item in found:
            if predator.alive and item.alive:
                if isinstance(predator, PredatorView):
                    predator.meals += 1.0
                item.remove()

    def _get_prey(self, group: str) -> list[MovementInteraction | BirthDeathInteraction]:
        """Return the member interactions of a prey.

        A prey walks, then gives birth when alone in the new cell.
        """
        return [
            MovementInteraction(f'{group}_walk', target=group, schedule='member'),
            BirthDeathInteraction(
                f'{group}_birth',
                target=group,
                birth=self._get_birth,
                schedule='member',
                constants={'probability': self.birth},
            ),
        ]

    def _get_predators(
        self,
        group: str,
        prey: str,
    ) -> list[MovementInteraction | Interaction | BirthDeathInteraction]:
        """Return the member interactions of a predator.

        A predator walks, eats a prey of its cell, breeds after it, dies, and digests.
        """
        eat = partial(self._feed, prey=prey)
        return [
            MovementInteraction(f'{group}_walk', target=group, schedule='member'),
            Interaction(
                f'{group}_eating',
                roles={'target': group},
                laws=lambda s: [DynamicLaw(target=s.get_value(group), update=eat)],
            ),
            BirthDeathInteraction(
                f'{group}_breeding',
                target=group,
                birth=self._get_conversion,
                schedule='member',
                constants={'conversion': self.conversion},
            ),
            BirthDeathInteraction(
                f'{group}_death',
                target=group,
                death=self._get_death,
                schedule='member',
                constants={'probability': self.death},
            ),
            Interaction(
                f'{group}_digestion',
                roles={'target': group},
                laws=lambda s: [DynamicLaw(target=s.get_value(group), update=self._clear_meals)],
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of prey and predators that walk on a grid."""
        rng = check_random_state(self.random_state)
        cells = rng.integers(0, list(self.shape), size=(self.prey + self.predators, 2))
        space = LatticeSpace(self.shape, boundary='periodic')
        prey, predators = cells[: self.prey], cells[self.prey :]
        return System(
            self.label,
            components=[
                PreyElement(
                    'prey',
                    constants={'x': prey[:, 0], 'y': prey[:, 1]},
                    n_members=self.prey,
                    space=space,
                ),
                PredatorElement(
                    'predators',
                    constants={'x': predators[:, 0], 'y': predators[:, 1]},
                    n_members=self.predators,
                    space=space,
                ),
                *self._get_prey('prey'),
                *self._get_predators('predators', 'prey'),
            ],
            space=space,
        )


SYSTEM = 'agent_based_lotka_volterra'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    AgentBasedLotkaVolterraSystem(prey=300, predators=60, random_state=0)
    .prepare()
    .simulate(horizon=200, observers=[observer])
)

# %%
# Cycles out of phase
# -------------------
# The predators should peak after the prey, so the cross-correlation of the two counts should be largest at a
# positive lag of the predators, and the orbit in the phase plane should circle counterclockwise.

prey, predators = trajectory.get_values('prey.n_members'), trajectory.get_values('predators.n_members')
lags = np.arange(0, 40)
correlation = [np.corrcoef(prey[: len(prey) - lag], predators[lag:])[0, 1] for lag in lags]
fig, (orbit, cross) = plt.subplots(1, 2, figsize=(11, 4))
orbit.plot(prey, predators, linewidth=0.8)
orbit.plot(prey[0], predators[0], 'o', color='black', label='start')
orbit.set_xlabel('prey')
orbit.set_ylabel('predators')
orbit.set_title('Noisy predator-prey cycles')
orbit.legend()
cross.plot(lags, correlation, 'o-')
cross.set_xlabel('lag of the predators (steps)')
cross.set_ylabel('correlation with the prey')
cross.set_title(f'Predators lag the prey by {lags[np.argmax(correlation)]} steps')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its agent-based prey and predators persist and cycle.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


check_system(AgentBasedLotkaVolterraSystem(prey=300, predators=60, random_state=0))

# Check that agent-based prey and predators persist and cycle.
trajectory = _run_until(AgentBasedLotkaVolterraSystem(random_state=0), 100, random_state=0)
prey = trajectory.get_values('prey.n_members')
assert trajectory.get_values('predators.n_members').min() > 0
assert prey.max() > 2 * prey[30:].min()
assert '\nReferences:\n' in str(AgentBasedLotkaVolterraSystem.__doc__)
