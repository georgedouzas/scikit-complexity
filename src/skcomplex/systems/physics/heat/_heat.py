"""Heat transfer systems.

The module covers diffusion of heat on lattices and meshes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import skfem

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, CellComplexSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SplitSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable
from ..common.fields import DiffusivityInteraction

HEAT_L_SHAPE_SOLVER = SplitSolver(dt=0.05)


class HeatElement(Element):
    """Sites of a plate with the temperature `u`.

    The conduction of the system holds the heat diffusion coefficient.

    Args:
        label:
            The label of the plate.

        u:
            The initial temperature, one value per site or one for all.

        space:
            The lattice or the mesh of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.heat import HeatElement
        >>> HeatElement('site', u=0.5).u
        0.5
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class HeatDiffusionSystem(BaseSystem):
    """Heat diffusing on a plate from a hot square in its middle.

    The temperature follows `du/dt = D laplacian(u)`.

    The system has the temperature `plate.u`.

    `simulate()` runs to time 50 in frames 1 apart by default.

    Args:
        shape:
            The number of sites along every dimension.

        D:
            The diffusion coefficient.

        spacing:
            The distance between sites.

        boundary:
            `'periodic'`, `'zero-flux'` for an insulated plate, or `'fixed'` for edges held at zero.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Fourier 1822
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.physics.heat import HeatDiffusionSystem
        >>> HeatDiffusionSystem(shape=(10, 10), boundary='fixed').prepare().system_.elements[0].space.boundary
        {'u': ('fixed', 0.0)}
    """

    _horizon = np.arange(51.0)

    _topics = ('field', 'diffusion', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        D: float = 1.0,
        spacing: float = 1.0,
        boundary: str = 'zero-flux',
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
        self.D = D
        self.spacing = spacing
        self.boundary = boundary

    def _build_system(self) -> System:
        """Return the system of heat diffusing on a plate from a hot square in its middle."""
        shape = tuple(self.shape)
        u = np.zeros(shape)
        middle = tuple(slice(size // 2 - max(size // 8, 1), size // 2 + max(size // 8, 1)) for size in shape)
        u[middle] = 1.0
        condition = ('fixed', 0.0) if self.boundary == 'fixed' else self.boundary
        space = LatticeSpace(shape, spacing=self.spacing, boundary={'u': condition})
        plate = HeatElement('plate', u=u.ravel(), space=space)
        conduction = DiffusivityInteraction('conduction', target='plate', state='u', coefficient=self.D)
        return System(self.label, elements=[plate], interactions=[conduction])


def harmonic(x: Array, y: Array) -> Array:
    """Return the harmonic function `exp(x) sin(y)`.

    It is a steady temperature known in closed form.

    Args:
        x:
            The first coordinates.

        y:
            The second coordinates.

    Returns:
        values:
            The temperatures.

    Examples:
        >>> from skcomplex.systems.physics.heat import harmonic
        >>> float(harmonic(0.0, 0.0))
        0.0
    """
    return np.exp(x) * np.sin(y)


class HeatLShapeSystem(BaseSystem):
    """Heat on the L-shaped domain with fixed boundary temperatures.

    The domain is discretised by linear finite elements.

    The plate starts cold inside, and its temperature relaxes to the solution of Laplace's equation with the boundary
    temperatures. The default boundary temperature is harmonic, so the steady state is known. The system has the
    temperature `plate.u` at the nodes of the mesh.

    `simulate()` runs to time 2 in frames 0.1 apart by default.

    Args:
        refine:
            The number of uniform refinements of the mesh.

        D:
            The diffusion coefficient.

        temperature:
            The boundary temperature, a number or a function of the coordinates.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for implicit Euler steps of 0.05, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Strang and Fix 1973
        - Gustafsson and McBain 2020

    Examples:
        >>> from skcomplex.systems.physics.heat import HeatLShapeSystem
        >>> HeatLShapeSystem(refine=1).prepare().simulate(horizon=0).get_values('plate.u').shape[1]
        21
    """

    _horizon = np.arange(21) * 0.1

    _topics = ('field', 'diffusion', 'finite element', 'mesh', 'pde')

    def __init__(
        self,
        *,
        refine: int = 3,
        D: float = 1.0,
        temperature: Callable[[Array, Array], Array] | float = harmonic,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = HEAT_L_SHAPE_SOLVER,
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
        self.refine = refine
        self.D = D
        self.temperature = temperature

    def _build_system(self) -> System:
        """Return the system of heat on the L-shaped mesh with fixed boundary temperatures."""
        grid = skfem.MeshTri.init_lshaped().refined(self.refine)
        mesh = CellComplexSpace(points=grid.p, cells=grid.t, boundary={'u': ('fixed', self.temperature)})
        plate = HeatElement('plate', space=mesh)
        conduction = DiffusivityInteraction('conduction', target='plate', state='u', coefficient=self.D)
        return System(self.label, elements=[plate], interactions=[conduction])
