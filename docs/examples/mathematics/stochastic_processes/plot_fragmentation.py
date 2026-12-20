"""
# Random fragmentation

An object of a million units breaks at a uniformly random point, and so do the pieces, each with probability 1/2 per
step. The number of fragments grows geometrically while the total size stays fixed, and the logarithms of the sizes
spread into a bell, as a sum of many independent random factors.
"""

# %%
# The object has size `10^6` and breaks for 14 steps, before many fragments reach the smallest size 1. After the run,
# the fragments of every step are logged as one row of an image, sorted from the largest to the smallest and laid
# end to end in alternating colours, the first step at the top, and the blueprint puts it first, as the primary view.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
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
from skcomplex.core.types import Observable, Role


class FragmentView(AgentViewProtocol, Protocol):
    """View of a fragment, with its values as attributes."""

    length: float


class FragmentElement(Element):
    """Fragments of integer sizes, each with its size `length`.

    Args:
        label:
            The label of the fragments.

        length:
            The initial size, one per fragment or shared.

        n_members:
            The number of fragments, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'length'})

    def __init__(
        self,
        label: str,
        *,
        length: Annotated[object, RealSet.open(0, oo)] = 1000.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.length = length


class BreakingInteraction(Interaction):
    """Breaking of every fragment larger than 1 with the probability `rate` at a uniformly random whole point.

    The fragment keeps the size left of the cut, and a new fragment takes the rest, so the total size stays the same.

    Args:
        label:
            The label of the interaction.

        target:
            The fragments that break.

        rate:
            The probability that a fragment larger than 1 breaks in a step.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'fragments', rate: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the breaking of every fragment as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._split)]

    def _split(self, agent: FragmentView, system: SystemView) -> None:
        """Cut a fragment in two with the probability `rate`, unless it has size 1."""
        length = round(agent.length)
        if length > 1 and system.random_state.random() < self.rate:
            kept = int(system.random_state.integers(1, length))
            agent.length = float(kept)
            agent.create(length=float(length - kept))


class FragmentationSystem(BaseSystem):
    """The random fragmentation of an object of integer size.

    The fragments keep breaking into smaller ones.

    The total size is conserved, and every fragment ends at size 1. The system has the group `fragments` of state
    `length`.

    Args:
        size:
            The size of the initial object.

        rate:
            The probability that a fragment larger than 1 breaks in a step.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
    """

    _topics = ('fragmentation', 'agents', 'sample space reduction')

    def __init__(
        self,
        *,
        size: int = 1000,
        rate: float = 0.5,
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
        self.size = size
        self.rate = rate

    def _build_system(self) -> System:
        """Return the system of the initial object and its breaking."""
        return System(
            self.label,
            elements=[FragmentElement('fragments', length=float(self.size), n_members=1)],
            interactions=[BreakingInteraction('breaking', target='fragments', rate=self.rate)],
        )


SYSTEM = 'fragmentation'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(
        origin='/sizes',
        name='fragments by step, sorted by size',
        visual_bounds=rrb.VisualBounds2D(x_range=[0, 800], y_range=[0, 225]),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    FragmentationSystem(size=10**6, random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(15.0))
)
lengths = [trajectory.get_agents('fragments', frame).values['length'] for frame in range(len(trajectory.times))]
rows = np.zeros((15 * len(lengths), 800, 3), dtype=np.uint8)
for step, row in enumerate(lengths):
    edges = np.round(800 * np.concatenate([[0], np.cumsum(np.sort(row)[::-1])]) / 10**6).astype(int)
    for index, (left, right) in enumerate(itertools.pairwise(edges)):
        color = [255, 170, 40] if index % 2 == 0 else [90, 170, 255]
        rows[15 * step + 2 : 15 * step + 13, left:right] = color
observer.recording_.log('sizes', rr.Image(rows), static=True)
observer.recording_.flush()

# %%
# Geometric growth and log-normal sizes
# -------------------------------------
# Every fragment breaks with probability 1/2 per step, so the number of fragments should grow by the factor 1.5 per
# step once there are many of them. A uniform cut multiplies a size by `U` with `E[ln U] = -1` and `Var[ln U] = 1`,
# so the mean of `ln L` should fall by 0.5 per step, its variance should grow by about 0.75 per step, and the total
# size should stay `10^6`.

steps = trajectory.times
logs = [np.log(row) for row in lengths]
fig, (number, spread) = plt.subplots(1, 2, figsize=(11, 4))
number.semilogy(steps, [len(row) for row in lengths], 'o', label='fragments')
number.semilogy(steps, len(lengths[-1]) * 1.5 ** (steps - steps[-1]), 'k--', label='slope of $1.5^t$')
number.set_xlabel('step')
number.set_ylabel('number of fragments')
number.set_title(f'Geometric growth; total size {lengths[-1].sum():.0f}')
number.legend()
spread.plot(steps, [row.mean() for row in logs], 'o', label='mean of ln L')
spread.plot(steps, np.log(1e6) - 0.5 * steps, 'k--', label='ln 10^6 - 0.5 t')
spread.plot(steps, [row.var() for row in logs], 's', label='variance of ln L')
spread.plot(steps, 0.75 * steps, 'k:', label='0.75 t')
spread.set_xlabel('step')
spread.set_ylabel('log size statistics')
spread.set_title('Log sizes drift and spread linearly')
spread.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and fragments keep breaking while their total size stays
# constant.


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


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(FragmentationSystem(size=10**6, random_state=0))

# Check that fragments keep breaking while their total size stays that of the initial object.
trajectory = _run(FragmentationSystem(size=500), 20)
lengths = trajectory.get_agents('fragments', 20).values['length']
assert lengths.sum() == 500
assert trajectory.get_values('fragments.count')[-1] > trajectory.get_values('fragments.count')[5] > 1
