"""
# Bouchaud trap

Each point is a walker in a trap, placed at random in the plane and colored by its depth. Below the glass temperature
the walkers find ever deeper traps, so the points darken less and less often and the escapes slow down as the system
ages.
"""

# %%
# The example builds `TrapSystem` with 500 walkers at the temperature `T = 0.5`, with trap depths of density `exp(-E)`
# and escape times of mean `exp(E / T)`, and simulates it to time 10000. Every walker renews on its own clock, with no
# time grid. The observer saves every frame with the default blueprint, whose primary view shows the walkers in their
# traps.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import JumpLaw
from skcomplex.core.components.laws.utils import draw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class TrapWalkerElement(Element):
    """Walker in a trap of depth `E` at the place `x`.

    A `TrapEscapeInteraction` makes the walker escape after an exponential time of mean `tau0 exp(E / temperature)`.

    Args:
        label:
            The label of the walker or the group.

        x:
            The place of the trap.

        E:
            The depth of the trap.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The square of the traps, or `None` for none.
    """

    _visual = ('points', {'position': 'x', 'color_by': 'E', 'color_range': (0.0, 5.0)})

    def __init__(
        self,
        label: str,
        *,
        x: npt.ArrayLike = 0.5,
        E: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.E = E


class TrapEscapeInteraction(Interaction):
    """Escape of walkers from their traps after activated waiting times.

    A walker in a trap of depth `E` escapes after an exponential time of mean `tau0 exp(E / temperature)` and falls into
    a new trap of the fully connected landscape, at a uniformly random place in the unit square, whose depth is drawn
    from the density `exp(-E)`. It is a carrier hopping between the defects of a glass, or a protein between its folds.

    Args:
        label:
            The label of the interaction, which names the count of escapes.

        target:
            The path of the walkers.

        temperature:
            The temperature, in units of the mean depth.

        tau0:
            The escape time from a trap of zero depth.
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        temperature: Annotated[float, RealSet.open(0, oo)] = 0.5,
        tau0: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.temperature = temperature
        self.tau0 = tau0

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the escapes of the walkers.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        reset = {item: draw(f'place{index}', 'uniform') for index, item in enumerate(s.x)}
        waiting = draw('escape', 'expon', scale=context.tau0 * exp(s.E / context.temperature))
        self.laws_ = [JumpLaw(waiting=waiting, reset={**reset, s.E: draw('depth', 'expon')}, label=self.label)]


class TrapSystem(BaseSystem):
    """The Bouchaud trap system.

    Walkers escape from traps of exponentially distributed depths.

    The escape times `tau0 exp(E / T)` of depths with the density `exp(-E)` at the temperature `T` have the tail
    `tau^(-1 - T)`. Below the glass temperature `T = 1` their mean diverges, so the walkers fall into ever deeper traps,
    the number of escapes grows as `t^T` instead of linearly, and the system ages without reaching equilibrium. The
    system has the places `walkers.x`, the depths `walkers.E`, and the escape count `escapes.renewals`.

    Args:
        n_walkers:
            The number of independent walkers.

        temperature:
            The temperature, in units of the mean depth.

        tau0:
            The escape time from a trap of zero depth.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the first traps.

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
        - Bouchaud 1992
        - Monthus and Bouchaud 1996
        - Bertin 2021
    """

    _topics = ('trap system', 'renewal process', 'aging', 'glass')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        temperature: float = 0.5,
        tau0: float = 1.0,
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
        self.n_walkers = n_walkers
        self.temperature = temperature
        self.tau0 = tau0

    def _build_system(self) -> System:
        """Return the walkers in traps of random depths and places."""
        rng = check_random_state(self.random_state)
        square = ContinuousSpace(n_dim=2)
        walkers = TrapWalkerElement(
            'walkers',
            x=rng.random((self.n_walkers, 2)),
            E=rng.exponential(1.0, self.n_walkers),
            n_members=self.n_walkers,
            space=square,
        )
        escapes = TrapEscapeInteraction('escapes', target='walkers', temperature=self.temperature, tau0=self.tau0)
        return System(self.label, elements=[walkers], interactions=[escapes], space=square)


SYSTEM = 'trap'

system = TrapSystem(n_walkers=500, temperature=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 50, observers=[observer])

# %%
# Aging below the glass temperature
# ---------------------------------
# The escape times have the tail `tau^(-1 - T)`, whose mean diverges for `T < 1`. The number of escapes per walker
# should then grow as `t^T`, along the dashed line of slope 0.5, instead of linearly, and the mean depth of the occupied
# traps should keep growing as `T ln t` instead of settling at the mean depth 1 of the landscape.

times = trajectory.times[1:]
escapes = trajectory.get_values('escapes.renewals')[1:] / 500
depth = np.mean(trajectory.get_values('walkers.E')[1:], axis=1)
late = times > 500
slope = np.polyfit(np.log(times[late]), np.log(escapes[late]), 1)[0]
fig, (counts, aging) = plt.subplots(1, 2, figsize=(10, 4))
counts.loglog(times, escapes, label=f'trajectory, slope {slope:.2f} after t = 500')
counts.loglog(times, escapes[-1] * (times / times[-1]) ** 0.5, '--', color='black', label='slope T = 0.5')
counts.set_xlabel('time t')
counts.set_ylabel('escapes per walker')
counts.set_title('Escapes grow as t^T')
counts.legend()
aging.semilogx(times, depth, label='mean depth of the occupied traps')
aging.axhline(1.0, color='gray', linestyle=':', label='mean depth of the landscape')
aging.set_xlabel('time t')
aging.set_ylabel('depth E')
aging.set_title('The walkers age in ever deeper traps')
aging.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and below the glass temperature the escapes per walker grow
# as `t^T`.

check_system(TrapSystem(n_walkers=500, temperature=0.5, random_state=0))
run = TrapSystem(n_walkers=5000, temperature=0.5, random_state=0).prepare().simulate(horizon=np.arange(1001) * 100)
late = run.times > 1000
escapes = run.get_values('escapes.renewals')[late] / 5000
slope = np.polyfit(np.log(run.times[late]), np.log(escapes), 1)[0]
assert abs(slope - 0.5) <= 0.05
