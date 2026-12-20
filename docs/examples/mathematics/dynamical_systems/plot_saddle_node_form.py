"""
# Saddle-node normal form

Shortly past the saddle-node bifurcation, `mu` slightly below 0, the two equilibria have vanished, yet the state still
lingers for a long time near `x = 0`, where they collided: the ghost of the saddle-node, a bottleneck whose passage
time diverges as `π / √|mu|`.
"""

# %%
# The run starts at `x = 1` with `mu = -0.004`. The state slides down to the bottleneck in a few time units, crawls
# through it for about 40 time units, and then escapes towards negative values. The default blueprint shows `x` as a
# time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class SaddleNodeFormInteraction(Interaction):
    """The laws of the saddle-node normal form `x' = μ - x²`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` the flow moves.

        mu:
            The bifurcation parameter.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        mu: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        mu = context.mu
        self.laws_: list[BaseLaw] = [
            RateLaw(x, mu - x**2),
        ]


class SaddleNodeFormSystem(BaseSystem):
    """The saddle-node normal form `x' = μ - x²`.

    Its two equilibria `±√μ` meet and vanish at μ = 0.

    The system has the state `form.x`.

    Args:
        x:
            The initial value.

        mu:
            The bifurcation parameter.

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
        - Gros 2015
        - Dilão 2023
    """

    _topics = ('bifurcation', 'normal form', 'ode')

    def __init__(
        self,
        *,
        x: float = 0.0,
        mu: float = 1.0,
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
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x})],
            interactions=[SaddleNodeFormInteraction('saddle_node_form', target='form', mu=self.mu)],
        )


SYSTEM = 'saddle_node_form'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    SaddleNodeFormSystem(x=1.0, mu=-0.004).prepare().simulate(observers=[observer], horizon=np.arange(481) * 0.1)
)

# %%
# Passage time through the bottleneck
# -----------------------------------
# The time to go from `x = 1` to `x = -1` should be dominated by the bottleneck and approach `π / √|mu|` as `mu`
# approaches 0 from below. Above 0 the same start should settle on the stable equilibrium `√mu`.

distances = np.geomspace(1e-4, 1e-1, 10)
passages = []
for distance in distances:
    width = np.sqrt(distance)
    until = 2 * np.arctan(1 / width) / width + 0.5
    trajectory = (
        SaddleNodeFormSystem(x=1.0, mu=-distance).prepare().simulate(horizon=np.arange(0.0, until + 0.01 / 2, 0.01))
    )
    passages.append(trajectory.times[np.argmax(trajectory.get_values('form.x') < -1)])
fig, (series, passage) = plt.subplots(1, 2, figsize=(11, 4))
series.plot(trajectory.times, trajectory.get_values('form.x'), label='mu = -0.004')
for mu in (0.01, 0.1):
    settled = SaddleNodeFormSystem(x=1.0, mu=mu).prepare().simulate(horizon=np.arange(481) * 0.1)
    series.plot(settled.times, settled.get_values('form.x'), label=f'mu = {mu}')
series.set_ylim(-2, 1.05)
series.set_xlabel('time')
series.set_ylabel('x')
series.set_title('The ghost holds the state near 0')
series.legend()
passage.loglog(distances, passages, 'o', label='simulated')
passage.loglog(distances, np.pi / np.sqrt(distances), color='black', label=r'$\pi / \sqrt{|\mu|}$')
passage.set_xlabel(r'distance past the bifurcation $|\mu|$')
passage.set_ylabel('passage time from 1 to -1')
passage.set_title('Passage time diverges at the bifurcation')
passage.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the saddle-node form settles on its stable node.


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


check_system(SaddleNodeFormSystem(x=1.0, mu=-0.004))

# Check the stable node of the saddle-node form.
np.testing.assert_allclose(
    _run(SaddleNodeFormSystem(x=0.0, mu=1.0), 20, dt=0.1).get_values('form.x')[-1],
    1.0,
    rtol=0.0,
    atol=0.0001,
)
