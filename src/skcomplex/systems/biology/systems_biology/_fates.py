"""Cell fate decisions as landscapes and as lateral inhibition between cells."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state


class FateLandscapeElement(Element):
    """Cells with a state `(x, y)` on a landscape of three fates.

    Args:
        label:
            The label of the cell or of the group of cells.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import FateLandscapeElement
        >>> FateLandscapeElement('cell', x=0.1).x
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = 0.0,
        y: float | Array = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.y = y


class EllipticUmbilicInteraction(Interaction):
    """Gradient descent of cells on the compactified elliptic umbilic, a landscape of three fates.

    It is the minimal landscape of a decision among three fates.
    The state `(x, y)` descends the potential `f = x^4 + y^4 + x^3 - 2 x y^2 + a (x^2 + y^2) + theta1 x + theta2 y` of
    Rand et al. (2021, figure 5D), `dx/dt = -df/dx` and `dy/dt = -df/dy`. The signals `theta1` and `theta2` change
    in time at the rates `v1` and `v2`, and the sign of `a` makes the central rest point an attractor or a repellor.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells, whose values are `x` and `y`.

        a:
            The curvature of the potential at the centre.

        theta1:
            The first signal at the start.

        theta2:
            The second signal at the start.

        v1:
            The rate of change of the first signal.

        v2:
            The rate of change of the second signal.

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import EllipticUmbilicInteraction
        >>> EllipticUmbilicInteraction('descent', target='cells', a=-0.2).a
        -0.2
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = -0.2,
        theta1: float = 0.0,
        theta2: float = 0.0,
        v1: float = 0.0,
        v2: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.theta1 = theta1
        self.theta2 = theta2
        self.v1 = v1
        self.v2 = v2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the gradient descent of the potential under the drifting signals.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, p = context.target, context
        theta1, theta2 = p.theta1 + p.v1 * context.t, p.theta2 + p.v2 * context.t
        self.laws_ = [
            RateLaw(s.x, -(4 * s.x**3 + 3 * s.x**2 - 2 * s.y**2 + 2 * p.a * s.x + theta1)),
            RateLaw(s.y, -(4 * s.y**3 - 4 * s.x * s.y + 2 * p.a * s.y + theta2)),
        ]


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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import ProneuralCellElement
        >>> ProneuralCellElement('cell', a=0.1).a
        0.1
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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import LateralInhibitionInteraction
        >>> LateralInhibitionInteraction('inhibition', cells='cells', kernel=((0.0, 1.0), (1.0, 0.0))).kernel
        ((0.0, 1.0), (1.0, 0.0))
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
        self.laws_: list[BaseLaw] = [RateLaw(cell.a, self._get_sigmoid(cell.a - inhibition, context.width) - cell.a)]

    def _get_sigmoid(self, u: Expression, width: Expression) -> Expression:
        """Return the logistic sigmoid `1 / (1 + exp(-u / width))`."""
        return 1 / (1 + exp(-u / width))


class ThreeWayFateDecisionSystem(BaseSystem):
    """Cells that choose among three fates on a compactified elliptic umbilic.

    The landscape is the one of Rand et al.

    Every cell descends the potential `x^4 + y^4 + x^3 - 2 x y^2 + a (x^2 + y^2) + theta1 x + theta2 y`. With `a < 0`
    and no signal the centre is a repellor and three attractors, the fates, lie around it, separated by three saddles,
    so cells that start near the centre split among the three fates. Signals that drift at the rates `v1` and `v2` move
    the system across the fold curves of its parameter space, where a fate disappears and its cells switch to another.
    The system has the states `cells.x` and `cells.y`.

    `simulate()` runs to time 40 in frames 0.2 apart by default.

    Args:
        cells:
            The number of cells.

        a:
            The curvature of the potential at the centre.

        theta1:
            The first signal at the start.

        theta2:
            The second signal at the start.

        v1:
            The rate of change of the first signal.

        v2:
            The rate of change of the second signal.

        spread:
            The half-width of the uniform initial states around the centre.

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
        - Rand et al. 2021

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import ThreeWayFateDecisionSystem
        >>> ThreeWayFateDecisionSystem(cells=5, random_state=0).prepare().system_.elements[0].n_members
        5
    """

    _horizon = np.arange(201) * 0.2

    _topics = ('cell fate', 'morse-smale', 'elliptic umbilic', 'landscape', 'ode')

    def __init__(
        self,
        *,
        cells: int = 30,
        a: float = -0.2,
        theta1: float = 0.0,
        theta2: float = 0.0,
        v1: float = 0.0,
        v2: float = 0.0,
        spread: float = 0.6,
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
        self.a = a
        self.theta1 = theta1
        self.theta2 = theta2
        self.v1 = v1
        self.v2 = v2
        self.spread = spread

    def _build_system(self) -> System:
        """Return cells that choose among three fates on a compactified elliptic umbilic."""
        rng = check_random_state(self.random_state)
        start = rng.uniform(-self.spread, self.spread, (2, self.cells))
        return System(
            self.label,
            elements=[
                FateLandscapeElement(
                    'cells',
                    x=start[0],
                    y=start[1],
                    n_members=self.cells,
                ),
            ],
            interactions=[
                EllipticUmbilicInteraction(
                    'descent',
                    target='cells',
                    a=self.a,
                    theta1=self.theta1,
                    theta2=self.theta2,
                    v1=self.v1,
                    v2=self.v2,
                ),
            ],
        )


class BristleLateralInhibitionSystem(BaseSystem):
    """A ring of cells that inhibit the neural fate of their neighbours.

    The inhibition leaves sparse, evenly spaced bristles.

    Following Eq. (2) of Rand et al. (2021), every cell relaxes to `sigma(a_i - h_i)` under the inhibition `h_i = sum_j
    K_ij d(a_j)`, with the Gaussian kernel `K_ij = strength exp(-d_ij^2 / (2 length^2))` of the distance `d_ij` along
    the ring. All cells start near the epidermal state and rise together, until small differences break the symmetry at
    a saddle on the diagonal: the leading cells turn neural and silence their neighbours, so the neural cells end
    several cell diameters apart. The system has the neural states `cells.a`.

    `simulate()` runs to time 60 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import BristleLateralInhibitionSystem
        >>> BristleLateralInhibitionSystem(cells=10, random_state=0).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(121) * 0.5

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
