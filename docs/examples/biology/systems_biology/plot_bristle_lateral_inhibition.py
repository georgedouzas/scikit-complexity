"""
# Bristle lateral inhibition

A ring of epithelial cells that inhibit the neural fate of their neighbours starts uniform and almost epidermal. The
cells rise together until small differences break the symmetry: the leading cells turn neural and silence their
neighbours, leaving sparse sensory bristles several cell diameters apart.
"""

# %%
# The example builds `BristleLateralInhibitionSystem` with forty cells, and the observer saves every frame with the
# default blueprint, whose primary view is the time series of the neural states.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state


class ProneuralCellElement(Element):
    """Cell of an epithelium that may adopt the neural fate.

    It adopts the neural fate when the inhibition from its neighbours is weak.

    The state `a` runs from 0, the epidermal fate, to 1, the neural fate of a sensory bristle. The sigmoids of the
    lateral inhibition share the width `width` of the inhibition.

    Args:
        label:
            The label of the cell or of the group of cells.

        a:
            The initial neural state.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[float | Array, RealSet.closed(0, 1)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.a = a


class LateralInhibitionInteraction(Interaction):
    """Lateral inhibition of the neural fate of cells by their neighbours.

    It acts through a kernel of the distance.

    Following Eq. (2) of Rand et al. (2021), `da_i/dt = sigma(a_i - h_i) - a_i` with the inhibition `h_i = sum_{j != i}
    K_ij d(a_j)`, where `sigma(u) = 1 / (1 + exp(-u / width))` and `d(a) = sigma(a - 1 / 2)`. A cell under an
    inhibition below 0.37 can only turn neural, above 0.63 only epidermal, and in between it is bistable.

    Args:
        label:
            The label of the interaction.

        cells:
            The path of the group of cells.

        kernel:
            The inhibition `K_ij` of every cell by every other, with a zero diagonal.

        width:
            The width of the sigmoids.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        cells: Role,
        kernel: Sequence[Sequence[float]] = ((0.0,),),
        width: Annotated[float, RealSet.open(0, oo)] = 0.127,
    ) -> None:
        super().__init__(label)
        self.cells = cells
        self.kernel = kernel
        self.width = width

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation of every cell towards the fate its inhibition allows.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        s = context
        cell = s.cells
        inhibition = reduction(
            self._get_sigmoid(cell.a - 1 / 2, context.width),
            weights=np.asarray(self.kernel, dtype=float),
        )
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=cell.a, rate=self._get_sigmoid(cell.a - inhibition, context.width) - cell.a),
        ]

    def _get_sigmoid(self, u: Expression, width: Expression) -> Expression:
        """Return the logistic sigmoid `1 / (1 + exp(-u / width))`."""
        return 1 / (1 + exp(-u / width))


class BristleLateralInhibitionSystem(BaseSystem):
    """A ring of cells that inhibit the neural fate of their neighbours.

    The inhibition leaves sparse, evenly spaced bristles.

    Following Eq. (2) of Rand et al. (2021), every cell relaxes to `sigma(a_i - h_i)` under the inhibition `h_i = sum_j
    K_ij d(a_j)`, with the Gaussian kernel `K_ij = strength exp(-d_ij^2 / (2 length^2))` of the distance `d_ij` along
    the ring. All cells start near the epidermal state and rise together, until small differences break the symmetry at
    a saddle on the diagonal: the leading cells turn neural and silence their neighbours, so the neural cells end
    several cell diameters apart. The system has the neural states `cells.a`.

    Args:
        cells:
            The number of cells on the ring.

        strength:
            The inhibition between neighbouring cells at zero distance.

        length:
            The range of the inhibition, in cell diameters.

        width:
            The width of the sigmoids.

        noise:
            The largest initial neural state, drawn uniformly from zero.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial states.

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
        - Corson et al. 2017
        - Rand et al. 2021
    """

    _topics = ('lateral inhibition', 'pattern formation', 'bristles', 'notch-delta', 'ode')

    def __init__(
        self,
        *,
        cells: int = 40,
        strength: float = 1.0,
        length: float = 2.5,
        width: float = 0.127,
        noise: float = 0.05,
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
        self.cells = cells
        self.strength = strength
        self.length = length
        self.width = width
        self.noise = noise

    def _build_system(self) -> System:
        """Return the system of a ring of cells that inhibit the neural fate of neighbours."""
        index = np.arange(self.cells)
        distance = np.abs(index[:, None] - index[None, :])
        distance = np.minimum(distance, self.cells - distance)
        kernel = self.strength * np.exp(-(distance**2) / (2 * self.length**2))
        np.fill_diagonal(kernel, 0.0)
        states = check_random_state(self.random_state).uniform(0, self.noise, self.cells)
        group = ProneuralCellElement('cells', a=states, n_members=self.cells)
        inhibition = LateralInhibitionInteraction(
            'inhibition',
            cells='cells',
            kernel=tuple(map(tuple, kernel.tolist())),
            width=self.width,
        )
        return System(self.label, elements=[group], interactions=[inhibition])


SYSTEM = 'bristle_lateral_inhibition'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    BristleLateralInhibitionSystem(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(121) * 0.5, observers=[observer])
)

# %%
# Spacing of the bristles
# -----------------------
# The trajectories should peel off a common envelope near the saddle on the diagonal, and the neural cells should end
# at least four cells apart.

states = trajectory.get_values('cells.a')
neural = np.flatnonzero(states[-1] > 0.5)
gaps = np.diff(np.r_[neural, neural[0] + states.shape[1]])
fig, (series, ring) = plt.subplots(1, 2, figsize=(11, 4.5))
series.plot(trajectory.times, states, lw=0.7)
series.set_xlabel('time')
series.set_ylabel('neural state a')
series.set_title('Trajectories peel off a common envelope')
ring.bar(np.arange(states.shape[1]), states[-1])
ring.set_xlabel('cell on the ring')
ring.set_ylabel('final neural state')
ring.set_title(f'Gaps between bristles: {gaps.tolist()}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and lateral inhibition leaves spaced neural cells.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, random_state).prepare().simulate(_horizon(until, dt))


check_system(BristleLateralInhibitionSystem(random_state=0))

# The ring ends with binary fates and neural cells at least four cell diameters apart.
for seed in range(3):
    states = _run_until(BristleLateralInhibitionSystem(random_state=seed), 60, dt=1.0).get_values('cells.a')[-1]
    assert np.all((states < 0.05) | (states > 0.95))
    neural = np.flatnonzero(states > 0.5)
    assert np.diff(np.r_[neural, neural[0] + states.size]).min() >= 4
