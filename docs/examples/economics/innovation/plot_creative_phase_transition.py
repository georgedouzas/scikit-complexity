"""
# Creative phase transition

Hanel, Kauffman, and Thurner's system of combinatorial innovation: existing goods combine in pairs to produce new
ones, and every new good opens new combinations, the adjacent possible. Below a critical density of productive rules
the economy stays sparse, while above it a creative explosion fills almost the whole space of possible goods. The
final diversity jumps discontinuously as the rule density crosses the critical line.
"""

# %%
# The economy starts with 10 percent of the possible goods and the rule density `r = 5`, above the critical density.
# The blueprint shows the diversity `x` and the newly produced share `d`, which stays small for a few steps and then
# bursts as the diversity takes off to fill the space.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class AdjacentPossibleElement(Element):
    """Combinatorial system of entities.

    It holds the share that exists and the share its new pairs can produce.

    Args:
        label:
            The label of the system.

        x:
            The share of existing entities, the diversity.

        d:
            The share of new entities, the adjacent possible.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.d = d


class CombinationInteraction(Interaction):
    """Growth of the diversity of a combinatorial system by the new entities its pairs produce.

    The share of existing entities grows by the adjacent possible, `x' = x + d`, and the new pairs of existing entities
    produce the next adjacent possible, `d' = r (1 - x') (x'^2 - x^2)`, at most the share `1 - x'` that does not exist
    yet. The rule density `r` is the number of productive pairs per entity.

    Args:
        label:
            The label of the interaction.

        target:
            The combinatorial system, with the diversity `x` and the adjacent possible `d`.

        r:
            The rule density, the number of productive pairs per entity.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'system', r: float = 5.0) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the diversity and the next adjacent possible as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, d, r = context.target.x, context.target.d, context.r
        current = x + d
        produced = r * (1 - current) * (current**2 - x**2)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, x + d, increment=True),
            UpdateLaw(d, where(produced < 1 - current, produced, 1 - current)),
        ]


class CreativePhaseTransitionSystem(BaseSystem):
    """The diversity of a combinatorial system.

    It jumps from sparse to full above a critical rule density. The share of existing entities `x` grows by the share
    `d` of new entities that pairs of existing entities can produce, `x_{t+1} = x_t + d_t` and
    `d_{t+1} = r (1 - x_{t+1}) (x_{t+1}^2 - x_t^2)`, with the rule density `r`. The first step produces
    `d_0 = r x_0^2 (1 - x_0)`, and no step produces more than the entities that do not exist yet. The final diversity
    changes discontinuously with `r` and `x_0`. The system has the diversity `system.x` and the adjacent possible
    `system.d`.

    Args:
        x:
            The initial share of existing entities.

        r:
            The rule density, the number of productive pairs per entity.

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
        - Hanel et al. 2005
    """

    _topics = ('innovation', 'combinatorial evolution', 'phase transition', 'discrete map')

    def __init__(
        self,
        *,
        x: float = 0.1,
        r: float = 5.0,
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
        self.x = x
        self.r = r

    def _build_system(self) -> System:
        """Return the system of the combinatorial system and its combinations."""
        return System(
            self.label,
            elements=[AdjacentPossibleElement('system', x=self.x, d=self.r * self.x**2 * (1 - self.x))],
            interactions=[CombinationInteraction('combination', target='system', r=self.r)],
        )


SYSTEM = 'creative_phase_transition'
UNTIL = 50

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = CreativePhaseTransitionSystem(x=0.1, r=5.0).prepare().simulate(observers=[observer], horizon=20)

# %%
# Phase diagram
# -------------
# Iterating `x' = x + d`, `d' = r (1 - x') (x'^2 - x^2)` from `d_0 = r x_0^2 (1 - x_0)`, with no step producing more
# than the goods that are missing, gives the final diversity on a fine grid of rule densities. The simulated final
# diversity should lie on these curves, which jump from a sparse to an almost full economy at a critical density that
# falls as the initial diversity grows.


def final_diversity(x, r, steps=UNTIL):
    """Return the final diversity of the map iterated directly."""
    d = r * x**2 * (1 - x)
    for _ in range(steps):
        new = min(x + d, 1.0)
        d, x = min(r * (1 - new) * (new**2 - x**2), 1.0 - new), new
    return x


densities = np.linspace(0.5, 12.0, 400)
coarse = np.linspace(1.0, 12.0, 12)
fig, (series, diagram) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('system.x'), 'o-', ms=3, label='diversity x')
series.plot(trajectory.times, trajectory.get_values('system.d'), 's-', ms=3, label='new share d')
series.set_xlabel('step')
series.set_ylabel('share of possible goods')
series.set_title('Creative explosion for r = 5')
series.legend()
for index, start in enumerate((0.05, 0.1, 0.2)):
    diagram.plot(densities, [final_diversity(start, r) for r in densities], color=f'C{index}', label=f'x0 = {start}')
    finals = [
        CreativePhaseTransitionSystem(x=start, r=r).prepare().simulate(horizon=UNTIL).get_values('system.x')[-1]
        for r in coarse
    ]
    diagram.plot(coarse, finals, 'o', color=f'C{index}')
diagram.set_xlabel('rule density r')
diagram.set_ylabel('final diversity')
diagram.set_title('Map (lines) and simulation (dots)')
diagram.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, the diversity stays low below the critical rule density and jumps to almost
# full above it, and the combination holds the rule density `r`.

check_system(CreativePhaseTransitionSystem(x=0.1, r=5.0))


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


for r, low in ((2.0, True), (3.0, False)):
    diversity = _run(CreativePhaseTransitionSystem(x=0.1, r=r), 100, dt=1).get_values('system.x')[-1]
    assert (diversity < 0.2) if low else (diversity > 0.9)

composite = CreativePhaseTransitionSystem(x=0.1, r=2.0).prepare().system_
assert composite.get_params()['combination__r'] == 2.0
assert _run(composite.set_params(combination__r=5.0), 100, dt=1).get_values('system.x')[-1] > 0.9
