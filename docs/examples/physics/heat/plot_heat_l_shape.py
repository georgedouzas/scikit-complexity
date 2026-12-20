"""
# Heat on an L-shaped plate

The cold plate warms from its boundary, where the temperature is fixed, until it reaches the steady state of Laplace's
equation: a smooth harmonic surface drawn with the temperature as its height and colour.
"""

# %%
# The temperature lives on the nodes of a finite element mesh. The 3D view looks at the surface from above one corner.

from collections.abc import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.fields import DiffusivityInteraction
from shared.physics.heat import HeatElement
from skcomplex.core.components.spaces import CellComplexSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.extras import load_extra
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable

HEAT_L_SHAPE_SOLVER = SplitSolver(dt=0.05)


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
    """
    return np.exp(x) * np.sin(y)


class HeatLShapeSystem(BaseSystem):
    """Heat on the L-shaped domain with fixed boundary temperatures.

    The domain is discretised by linear finite elements, with scikit-fem of the extra `finite-elements`.

    The plate starts cold inside, and its temperature relaxes to the solution of Laplace's equation with the boundary
    temperatures. The default boundary temperature is harmonic, so the steady state is known. The system has the
    temperature `plate.u` at the nodes of the mesh.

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
    """

    _topics = ('field', 'diffusion', 'finite element', 'mesh', 'pde')
    _extras = ('finite-elements',)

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
        grid = (
            load_extra('skfem', 'finite-elements', 'The system HeatLShapeSystem')
            .MeshTri.init_lshaped()
            .refined(self.refine)
        )
        mesh = CellComplexSpace(points=grid.p, cells=grid.t, boundary={'u': ('fixed', self.temperature)})
        plate = HeatElement('plate', space=mesh)
        conduction = DiffusivityInteraction('conduction', target='plate', state='u', coefficient=self.D)
        return System(self.label, elements=[plate], interactions=[conduction])


SYSTEM = 'heat_l_shape'

camera = rrb.EyeControls3D(position=(2.6, -2.2, 1.4), look_target=(0.0, 0.0, 0.2), eye_up=(0.0, 0.0, 1.0))
blueprint = rrb.Blueprint(
    rrb.Spatial3DView(origin='/plate/u', name='u', eye_controls=camera, line_grid=False),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
system = HeatLShapeSystem()
trajectory = system.prepare().simulate(horizon=np.arange(21) * 0.1, observers=[observer])

# %%
# Approach to the steady state
# ----------------------------
# The boundary temperature is the harmonic function `exp(x) sin(y)`, so the steady state is that function on the
# whole plate. The largest difference between the simulated temperature and it should decay exponentially until it
# reaches the discretization error of the mesh, and at the last frame the temperature at every node should lie on the
# line of the exact solution.

nodes = system.prepare().system_.elements[0].space.prepare().positions_
exact = HeatLShapeSystem().temperature(nodes[:, 0], nodes[:, 1])
temperature = trajectory.get_values('plate.u')
fig, (agreement, decay) = plt.subplots(1, 2, figsize=(10, 4))
agreement.plot(exact, temperature[-1], '.', markersize=4)
agreement.plot([exact.min(), exact.max()], [exact.min(), exact.max()], color='black', linewidth=1)
agreement.set_xlabel('exact steady temperature')
agreement.set_ylabel('simulated temperature at the end')
agreement.set_title('Nodes lie on the exact solution')
decay.semilogy(trajectory.times, np.abs(temperature - exact).max(axis=1))
decay.set_xlabel('time')
decay.set_ylabel('largest error')
decay.set_title('Exponential approach to the steady state')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and on a twice refined mesh the temperature comes within 0.05
# of the harmonic temperature of its edges by time 4.

check_system(HeatLShapeSystem())
refined = HeatLShapeSystem(refine=2).prepare()
run = refined.simulate(horizon=np.array([0.0, 4.0]))
nodes = refined.system_.elements[0].space.prepare().positions_
assert np.abs(run.get_values('plate.u')[-1] - harmonic(nodes[:, 0], nodes[:, 1])).max() < 0.05
