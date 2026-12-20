"""
# Pomeau-Manneville intermittency map

The orbit creeps away from the marginal fixed point at 0 in long laminar phases, where `x` stays small for hundreds of
steps, interrupted by short chaotic bursts that reinject it near 0 at random. The laminar phases have no typical
length: their durations follow a power law.
"""

# %%
# The map runs with the tangency exponent `z = 2` for 2900 steps from `x = 0.01`. The default blueprint shows `x` as a
# time series, with the laminar plateaus near 0 and the bursts between them.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.core.analysis import distribution, events
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import mod
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class IntermittencyMapInteraction(Interaction):
    """The laws of the Pomeau-Manneville map `x' = x + x^z (mod 1)`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` the map moves.

        z:
            The exponent of the tangency at 0, above 1.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'map',
        z: float = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.z = z

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        z = context.z
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, mod(x + x**z, 1)),
        ]


class IntermittencyMapSystem(BaseSystem):
    """The Pomeau-Manneville map `x' = x + x^z (mod 1)`.

    Its long laminar phases near 0 end in chaotic bursts.

    The system has the state `map.x`.

    Args:
        x:
            The initial value, between 0 and 1.

        z:
            The exponent of the tangency at 0, above 1.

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
        - Pomeau and Manneville 1980
        - Dilão 2023
        - Jensen 2023
    """

    _topics = ('chaos', 'discrete map', 'intermittency')

    def __init__(
        self,
        *,
        x: float = 0.01,
        z: float = 2.0,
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
        self.z = z

    def _build_system(self) -> System:
        """Return the system of the map and its laws."""
        return System(
            self.label,
            elements=[Element('map', values={'x': self.x})],
            interactions=[IntermittencyMapInteraction('intermittency', target='map', z=self.z)],
        )


SYSTEM = 'intermittency_map'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
trajectory = IntermittencyMapSystem().prepare().simulate(observers=[observer], horizon=2900)

# %%
# Durations of the laminar phases
# -------------------------------
# Near 0 the map is `x' ≈ x + x^z`, so an orbit reinjected uniformly at `x0` takes about `x0^(1 - z) / (z - 1)` steps to
# leave. The share of laminar phases, `x < 0.1`, that last at least `τ` steps should then fall as `τ^(-1 / (z - 1))`
# over 200000 steps: as `1 / τ` for `z = 2` and as `1 / τ²` for `z = 1.5`.

fig, (series, tails) = plt.subplots(1, 2, figsize=(11, 4))
series.plot(trajectory.times, trajectory.get_values('map.x'), linewidth=0.6)
series.set_xlabel('step')
series.set_ylabel('x')
series.set_title('Laminar phases and bursts, z = 2')
for z in (1.5, 2.0):
    values = IntermittencyMapSystem(z=z).prepare().simulate(horizon=200_000).get_values('map.x')
    laminar = events(values, kind='laminar-durations', kind_params={'threshold': 0.1})
    ccdf = distribution(laminar.durations, kind='ccdf')
    durations, share = ccdf.support, ccdf.survival
    (line,) = tails.loglog(durations, share, label=f'z = {z}')
    reference = durations[(durations > 20) & (durations < 2000)]
    anchor = share[np.searchsorted(durations, reference[0])]
    tails.loglog(
        reference,
        anchor * (reference / reference[0]) ** (-1 / (z - 1)),
        '--',
        color=line.get_color(),
        label=f'slope {-1 / (z - 1):.0f}',
    )
tails.set_xlabel(r'laminar duration $\tau$')
tails.set_ylabel(r'share of phases $\geq \tau$')
tails.set_title('Power-law laminar phases')
tails.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Pomeau-Manneville map lingers near 0 for about `1 /
# x0` steps.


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


check_system(IntermittencyMapSystem())

# Check that the Pomeau-Manneville map lingers near 0 for about `1 / x0` steps.
x = _run(IntermittencyMapSystem(x=0.01, z=2.0), 300).get_values('map.x')
assert 60 < np.argmax(x > 0.1) < 120
