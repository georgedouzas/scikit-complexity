"""
# Fisher-KPP

A population that grows and diffuses invades the empty part of a line as a travelling front: behind it the density
is at capacity, ahead of it the line is empty, and the front keeps its shape while it moves at the constant speed
`2 sqrt(r D)`.
"""

# %%
# The example builds `FisherKPPSystem` with the left 5% of a line of 200 units occupied. The blueprint shows the
# space-time history of the density, where the front is a straight diagonal edge.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.general.dynamics import ReactionDiffusionSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable


class FisherKPPSystem(ReactionDiffusionSystem):
    """The Fisher-KPP equation, whose step invades the empty line as a front.

    The front has the speed `2 sqrt(r D)`.

    The system has the density `line.u`.

    Args:
        length:
            The number of sites of the line.

        D:
            The diffusion coefficient.

        r:
            The growth rate.

        spacing:
            The distance between sites.

        front:
            The fraction of the line that starts occupied, on its left.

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
        - Fisher 1937
        - Kolmogorov, Petrovsky, and Piskunov 1937
    """

    _topics = ('field', 'fronts', 'reaction-diffusion', 'pde')

    def __init__(
        self,
        *,
        length: int = 800,
        D: float = 1.0,
        r: float = 1.0,
        spacing: float = 0.25,
        front: float = 0.05,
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
            element='line',
            label=label,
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
        self.length = length
        self.D = D
        self.r = r
        self.spacing = spacing
        self.front = front

    def _get_space(self) -> LatticeSpace:
        """Return the line of the sites, with the zero-flux boundary of the density."""
        return LatticeSpace(self.length, spacing=self.spacing, boundary=self._get_boundaries())

    def _get_boundaries(self) -> dict[str, object]:
        """Return the zero-flux boundary of the density."""
        return {'u': 'zero-flux'}

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        u = (np.arange(self.length) < self.front * self.length).astype(float)
        return {
            'u': u,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'D': self.D,
            'r': self.r,
        }

    def _get_equations(self) -> Equations:
        """Return the logistic growth of the density."""
        return {'u': lambda s: s.get_value('r') * s.get_value('line.u') * (1 - s.get_value('line.u'))}

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the diffusion coefficient of the density."""
        return {'u': lambda s: s.get_value('D')}


SYSTEM = 'fisher_kpp'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    FisherKPPSystem(length=800, D=1.0, r=1.0, spacing=0.25, front=0.05)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(81.0))
)

# %%
# Speed of the front
# ------------------
# Tracking the position where the density crosses one half, the front should move along a straight line whose slope
# approaches `2 sqrt(r D) = 2` once its shape has settled.

density = trajectory.get_values('line.u')
positions = np.arange(density.shape[1]) * 0.25
front = np.array([positions[np.argmax(row < 0.5)] for row in density])
moving = (trajectory.times > 20) & (front < positions[-1] - 10)
speed = np.polyfit(trajectory.times[moving], front[moving], 1)[0]
fig, (profiles, position) = plt.subplots(1, 2, figsize=(11, 4))
for frame in range(0, len(trajectory.times), 10):
    profiles.plot(positions, density[frame], color=plt.cm.viridis(frame / len(trajectory.times)))
profiles.set_xlabel('position')
profiles.set_ylabel('density u')
profiles.set_title('The front keeps its shape as it moves')
position.plot(trajectory.times, front, label='simulated front')
position.plot(
    trajectory.times,
    front[moving][0] + 2 * (trajectory.times - trajectory.times[moving][0]),
    '--',
    color='black',
    label='speed 2 sqrt(r D)',
)
position.set_xlabel('time')
position.set_ylabel('position of u = 1/2')
position.set_title(f'Fitted speed {speed:.2f}, predicted 2')
position.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the front travels at the speed `2 sqrt(r D)`.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(FisherKPPSystem(length=800, D=1.0, r=1.0, spacing=0.25, front=0.05))

# Check that the Fisher-KPP front moves at a speed within 5% of 2 sqrt(r D).
for r, diffusion in [(1.0, 1.0), (0.5, 2.0)]:
    trajectory = FisherKPPSystem(D=diffusion, r=r).prepare().simulate(horizon=_horizon(80, 2))
    positions = np.arange(800) * 0.25
    fronts = np.asarray([positions[np.argmax(values < 0.5)] for values in trajectory.get_values('line.u')])
    late = trajectory.times >= 40
    speed = np.polyfit(trajectory.times[late], fronts[late], 1)[0]
    np.testing.assert_allclose(speed, 2 * np.sqrt(r * diffusion), rtol=0.05, atol=0.0)
