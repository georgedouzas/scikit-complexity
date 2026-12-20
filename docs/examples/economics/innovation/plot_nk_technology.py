"""
# NK technology

McNerney, Farmer, Redner, and Trancik's system of technological improvement: a technology is a set of components
whose costs depend on each other through a design structure matrix. Every unit of production is a chance to redesign
one component, which also changes the components that depend on it, and a redesign is kept only when it lowers the
total cost. The cost falls as a power of the cumulative production, Wright's law, and more slowly for designs whose
components are more interdependent.
"""

# %%
# Twenty components, each of whose redesigns also changes one other component (`d = 2`), are improved over 250 units
# of production. The blueprint shows the total cost, which falls in ever rarer steps as improvements get harder to
# find.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

OBSERVABLES = (Observable('total_cost', group='components', kind='sum', variable='cost'),)


class PartView(AgentViewProtocol, Protocol):
    """Part of a technology as the redesign sees it: its unit `cost`."""

    cost: float


class PartElement(Element):
    """PartElement of a technology, described by its unit cost.

    Args:
        label:
            The label of the agent or group.

        cost:
            The initial unit cost.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        cost: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.cost = cost


class RedesignInteraction(Interaction):
    """Attempt to cut the cost of a technology by redesigning its components.

    It redesigns a random component and the components that depend on it. The redesigned components get new costs drawn
    uniformly from `[0, 1]`, and the redesign is kept only if the total cost falls. `dependencies[i][j]` is 1 when a
    change of component `j` requires a change of component `i`.

    Args:
        label:
            The label of the interaction.

        components:
            The path of the group of components.

        dependencies:
            The design structure matrix.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        components: Role,
        dependencies: Sequence[Sequence[float]] = (),
    ) -> None:
        super().__init__(label)
        self.components = components
        self.dependencies = dependencies

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._redesign)]

    def _redesign(self, system: SystemView) -> None:
        """Propose new costs for a random component and its dependents.

        They are kept if the total cost falls.

        Args:
            system:
                The system.
        """
        components = sorted(cast(list[PartView], system.get_agents('components')), key=lambda component: component.id)
        cost = np.array([component.cost for component in components])
        proposal, changed = RedesignInteraction._get_components(
            cost,
            np.asarray(self.dependencies, dtype=float),
            system.random_state,
        )
        if proposal.sum() >= cost.sum():
            return
        for index in changed:
            components[index].cost = float(proposal[index])

    @staticmethod
    def _get_components(
        cost: Array,
        dependencies: Array,
        rng: np.random.Generator,
    ) -> tuple[Array, npt.NDArray[np.intp]]:
        """Return the proposed costs of a redesign of a random component.

        They include the components that depend on it.
        """
        changed = np.flatnonzero(dependencies[:, int(rng.integers(len(cost)))])
        proposal = cost.copy()
        proposal[changed] = rng.random(len(changed))
        return proposal, changed


class NkTechnologySystem(BaseSystem):
    """McNerney's system of technological improvement.

    Its cost falls as a power of the cumulative production. Every step is one unit of production and one attempt to
    redesign a random component together with the components that depend on it. Redesigns are kept only when they cut
    the total cost, which falls like Wright's law, more slowly for designs whose components depend on more others. The
    system has the group `components` and the total cost `total_cost`.

    Args:
        n_components:
            The number of components.

        d:
            The number of components that a redesign of one component changes, itself included.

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
        - Thurner et al. 2018
        - McNerney et al. 2011
    """

    _topics = ('innovation', 'technology', 'learning curve', 'agents')

    def __init__(
        self,
        *,
        n_components: int = 10,
        d: int = 2,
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
        self.n_components = n_components
        self.d = d

    @staticmethod
    def _get_design_structure(n_components: int, d: int, rng: np.random.Generator) -> Array:
        """Return a design structure matrix.

        A change of a component changes it and `d - 1` other ones.
        """
        matrix = np.eye(n_components)
        for column in range(n_components):
            others = rng.choice([row for row in range(n_components) if row != column], d - 1, replace=False)
            matrix[others, column] = 1.0
        return matrix

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        dependencies = self._get_design_structure(self.n_components, self.d, rng)
        components = PartElement('components', cost=rng.random(self.n_components), n_members=self.n_components)
        return System(
            self.label,
            elements=[components],
            interactions=[
                RedesignInteraction(
                    'redesign',
                    components='components',
                    dependencies=tuple(map(tuple, dependencies.tolist())),
                ),
            ],
        )


SYSTEM = 'nk_technology'
N_COMPONENTS, STEPS, SEEDS = 20, 3000, 8

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
system = NkTechnologySystem(n_components=N_COMPONENTS, d=2, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=250)

# %%
# Wright's law
# ------------
# With component costs redrawn uniformly, McNerney and co-authors predict the total cost to fall as `t^-alpha` with
# `alpha = 1 / d` when every redesign changes `d` components. Averaged over eight designs, the cost should fall along
# a straight line on log-log axes, exactly at the slope `-1` for independent components, and with slopes that become
# shallower as `d` grows, approaching `-1 / d` only slowly.

fig, (curves, exponents) = plt.subplots(1, 2, figsize=(10, 4))
measured = []
for index, d in enumerate((1, 2, 3)):
    costs = np.mean(
        [
            NkTechnologySystem(n_components=N_COMPONENTS, d=d, random_state=seed)
            .prepare()
            .simulate(horizon=STEPS)
            .get_values('total_cost')
            for seed in range(SEEDS)
        ],
        axis=0,
    )
    steps = np.arange(1, len(costs) + 1)
    curves.loglog(steps, costs, color=f'C{index}', label=f'd = {d}')
    curves.loglog(steps[100:], costs[100] * (steps[100:] / 100) ** (-1 / d), 'k:', lw=0.8)
    measured.append(-np.polyfit(np.log(steps[300:]), np.log(costs[300:]), 1)[0])
curves.set_xlabel('cumulative production t')
curves.set_ylabel('mean total cost')
curves.set_title('Power-law cost decline, t^(-1/d) dotted')
curves.legend()
exponents.plot([1, 2, 3], measured, 'o', label='fitted over t > 300')
exponents.plot([1, 2, 3], [1, 1 / 2, 1 / 3], 'k--', lw=0.8, label='1 / d')
exponents.set_xticks([1, 2, 3])
exponents.set_xlabel('components changed per redesign d')
exponents.set_ylabel('Wright exponent alpha')
exponents.set_title('Interdependence slows learning')
exponents.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and the total cost never rises and falls further for modular designs, whose
# redesigns change fewer components.

check_system(NkTechnologySystem(n_components=N_COMPONENTS, d=2, random_state=0))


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


observables = NkTechnologySystem(random_state=0).prepare().observables_
modular = _run(
    NkTechnologySystem(n_components=10, d=1, random_state=0).prepare().system_,
    2000,
    observables=observables,
).get_values('total_cost')
coupled = _run(
    NkTechnologySystem(n_components=10, d=4, random_state=0).prepare().system_,
    2000,
    observables=observables,
).get_values('total_cost')
for costs in (modular, coupled):
    assert np.all(np.diff(costs) <= 1e-12)
assert modular[-1] < coupled[-1]
