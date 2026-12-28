"""
# Hyperbolic chemotaxis

Cells and the chemical they secrete move with finite speed and turn at random, the hyperbolic limit of a kinetic model
of velocity jumps. Two bumps of cells spread out, conserving their mass, while the chemical accumulates where the cells
are and draws them together.
"""

# %%
# The example builds `HyperbolicChemotaxisSystem` with the test of Bellomo et al. (2017, section 6.6.2), and integrated
# with the implicit BDF method, since the turning rates are large. The observer saves every frame with the default
# blueprint, whose primary view is the image of the cell density.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, gradient
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role

HYPERBOLIC_CHEMOTAXIS_SOLVER = ScipyODESolver(method='BDF')


class ChemotacticTissueElement(Element):
    """Sites of a tissue, with the densities and fluxes of cells and a chemical that move with finite speeds.

    Args:
        label:
            The label of the tissue.

        n:
            The initial cell density.

        qx:
            The initial flux of cells along the first axis.

        qy:
            The initial flux of cells along the second axis.

        c:
            The initial chemical density.

        jx:
            The initial flux of the chemical along the first axis.

        jy:
            The initial flux of the chemical along the second axis.

        space:
            The space whose sites hold one member each, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        n: float | Array = 0.0,
        qx: float | Array = 0.0,
        qy: float | Array = 0.0,
        c: float | Array = 0.0,
        jx: float | Array = 0.0,
        jy: float | Array = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n = n
        self.qx = qx
        self.qy = qy
        self.c = c
        self.jx = jx
        self.jy = jy


class HyperbolicChemotaxisInteraction(Interaction):
    """Balance laws of cells and a chemical that move with finite speeds and turn.

    They are the hyperbolic limit of velocity jumps.

    The cell density `n` and its flux `q`, and the chemical density `c` and its flux `j`, follow Eq. (6.50) of Bellomo
    et al. (2017) in two dimensions with the cells as the only source of the chemical, `dn/dt = -div q`, `dq/dt = -(s^2
    / 2) grad n - mu1 q + mu2 alpha n grad c`, `tau dc/dt = -div j + n`, and `tau dj/dt = -(s^2 / 2) grad c - sigma
    j`. Cells and chemical move at the speed `s` and turn at the rates `mu1` and `sigma`, and the cells turn towards
    the gradient of the chemical with the sensitivity `alpha`. In the limit of fast turning it is the Keller-Segel model
    with the diffusions `s^2 / (2 mu1)` and `s^2 / (2 sigma)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the tissue, whose values are `n`, `qx`, `qy`, `c`, `jx`, `jy`, `s`, `mu1`, `mu2`, `sigma`,
            `tau`, and `alpha`.

        s:
            The speed of the cells and of the chemical.

        mu1:
            The turning rate of the cells.

        mu2:
            The rate of turning of the cells towards the chemical.

        sigma:
            The turning rate of the chemical.

        tau:
            The time scale of the chemical.

        alpha:
            The chemotactic sensitivity of the cells.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s: Annotated[float | Array, RealSet.open(0, oo)] = 100.0,
        mu1: Annotated[float | Array, RealSet.closed_open(0, oo)] = 5000.0,
        mu2: Annotated[float | Array, RealSet.closed_open(0, oo)] = 5000.0,
        sigma: Annotated[float | Array, RealSet.closed_open(0, oo)] = 5.0e6,
        tau: Annotated[float | Array, RealSet.open(0, oo)] = 1.0,
        alpha: float | Array = 0.33,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s = s
        self.mu1 = mu1
        self.mu2 = mu2
        self.sigma = sigma
        self.tau = tau
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the balance laws of the cells and the chemical.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context.get_value(self.target)
        pressure = context.get_value('s') ** 2 / 2
        cells, chemical = gradient(s.n), gradient(s.c)
        self.laws_ = [
            DynamicLaw(target=s.n, rate=-divergence([s.qx, s.qy])),
            DynamicLaw(
                target=s.qx,
                rate=-pressure * cells[0]
                - context.get_value('mu1') * s.qx
                + context.get_value('mu2') * context.get_value('alpha') * s.n * chemical[0],
            ),
            DynamicLaw(
                target=s.qy,
                rate=-pressure * cells[1]
                - context.get_value('mu1') * s.qy
                + context.get_value('mu2') * context.get_value('alpha') * s.n * chemical[1],
            ),
            DynamicLaw(target=s.c, rate=(-divergence([s.jx, s.jy]) + s.n) / context.get_value('tau')),
            DynamicLaw(
                target=s.jx,
                rate=(-pressure * chemical[0] - context.get_value('sigma') * s.jx) / context.get_value('tau'),
            ),
            DynamicLaw(
                target=s.jy,
                rate=(-pressure * chemical[1] - context.get_value('sigma') * s.jy) / context.get_value('tau'),
            ),
        ]


class HyperbolicChemotaxisSystem(BaseSystem):
    """Cells and a chemical moving with finite speed.

    Two bumps of cells spread and attract each other.

    The model is the hyperbolic limit of a kinetic model of cells and a chemical that change velocity at random, with
    the speed `s` and turning rates set by the diffusions `D_n = s^2 / (2 mu1)` and `D_c = s^2 / (2 sigma)` of its
    parabolic limit, Keller-Segel, and `mu2 = mu1`. Following the test of Bellomo et al. (2017, section 6.6.2), the
    cells start as two Gaussian bumps of mass `n0` and width `width` at `(3 width, 3 width)` and `(-3 width, -3 width)`
    in the square `[-0.4, 0.4]^2`, here with periodic edges, the cells secrete the chemical, and all fluxes start at
    rest. The fluxes relax fast, so the bumps spread out at a finite speed while the cell mass `2 n0` is conserved and
    the chemical accumulates where the cells are. The system has the cell density `tissue.n`, the chemical `tissue.c`,
    and their fluxes.

    Args:
        sites:
            The number of sites along each side of the square.

        s:
            The speed of the cells and of the chemical.

        D_n:
            The diffusion of the cells in the parabolic limit.

        D_c:
            The diffusion of the chemical in the parabolic limit.

        alpha:
            The chemotactic sensitivity of the cells.

        tau:
            The time scale of the chemical.

        n0:
            The mass of each bump of cells.

        width:
            The width of each bump of cells.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bellomo et al. 2017
    """

    _topics = ('chemotaxis', 'hyperbolic', 'kinetic theory', 'field', 'pde')

    def __init__(
        self,
        *,
        sites: int = 40,
        s: float = 100.0,
        D_n: float = 1.0,
        D_c: float = 0.001,
        alpha: float = 0.33,
        tau: float = 1.0,
        n0: float = 0.25,
        width: float = 0.03,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = HYPERBOLIC_CHEMOTAXIS_SOLVER,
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
        self.sites = sites
        self.s = s
        self.D_n = D_n
        self.D_c = D_c
        self.alpha = alpha
        self.tau = tau
        self.n0 = n0
        self.width = width

    def _build_system(self) -> System:
        """Return the system of cells and a chemical moving with finite speed."""
        spacing = 0.8 / self.sites
        axis = -0.4 + spacing * (np.arange(self.sites) + 0.5)
        x, y = np.meshgrid(axis, axis, indexing='ij')
        offset = 3 * self.width
        bumps = np.exp(-((x - offset) ** 2 + (y - offset) ** 2) / (2 * self.width**2))
        bumps += np.exp(-((x + offset) ** 2 + (y + offset) ** 2) / (2 * self.width**2))
        turning = self.s**2 / (2 * self.D_n)
        space = LatticeSpace((self.sites, self.sites), boundary='periodic', spacing=spacing)
        return System(
            self.label,
            components=[
                ChemotacticTissueElement(
                    'tissue',
                    n=self.n0 / (2 * np.pi * self.width**2) * bumps,
                    space=space,
                ),
                HyperbolicChemotaxisInteraction(
                    'balance',
                    target='tissue',
                    s=self.s,
                    mu1=turning,
                    mu2=turning,
                    sigma=self.s**2 / (2 * self.D_c),
                    tau=self.tau,
                    alpha=self.alpha,
                ),
            ],
        )


SYSTEM = 'hyperbolic_chemotaxis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = ScipyODESolver(method='BDF')
trajectory = (
    HyperbolicChemotaxisSystem(solver=solver).prepare().simulate(horizon=np.arange(31) * 0.0005, observers=[observer])
)

# %%
# Spreading with a conserved mass
# -------------------------------
# The total cell mass should stay at `2 n0 = 0.5` while the peak density falls, and the chemical should grow where the
# cells are.

cells, chemical = trajectory.get_lattice('tissue.n'), trajectory.get_lattice('tissue.c')
area = (0.8 / 40) ** 2
fig, (start, end, mass) = plt.subplots(1, 3, figsize=(14, 4.2))
extent = (-0.4, 0.4, -0.4, 0.4)
start.imshow(cells[0].T, origin='lower', extent=extent, cmap='viridis')
start.set_title('Cells at t = 0')
end.imshow(cells[-1].T, origin='lower', extent=extent, cmap='viridis')
end.contour(chemical[-1].T, origin='lower', extent=extent, colors='white', linewidths=0.8)
end.set_title('Cells and chemical (contours) at t = 0.015')
mass.plot(trajectory.times, cells.sum(axis=(1, 2)) * area, label='cell mass')
mass.plot(trajectory.times, chemical.sum(axis=(1, 2)) * area, label='chemical mass')
mass.set_xlabel('time')
mass.set_ylabel('mass')
mass.set_title('The cell mass is conserved')
mass.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the cell mass is conserved while the bumps spread, and the
# chemical grows where the cells are.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(HyperbolicChemotaxisSystem(solver=ScipyODESolver(method='BDF')))

run = (
    HyperbolicChemotaxisSystem(sites=30, solver=ScipyODESolver(method='BDF')).prepare().simulate(_frames(0.006, 0.002))
)
density, signal = run.get_values('tissue.n'), run.get_values('tissue.c')
np.testing.assert_allclose(density.sum(axis=1) * (0.8 / 30) ** 2, 0.5, rtol=1e-6)
assert np.all(np.diff(density.max(axis=1)) < 0)
assert np.all(np.diff(signal.sum(axis=1)) > 0)
assert np.corrcoef(density[-1], signal[-1])[0, 1] > 0.5
