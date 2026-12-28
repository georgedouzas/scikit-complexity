"""
# Keller-Segel chemotaxis

Cells that secrete a chemical and climb its gradient attract each other. When the chemotactic pull beats the diffusion
of the cells, a uniform colony is unstable: small excesses of cells make more chemical, attract more cells, and grow
into dense aggregates that sharpen towards a collapse. The image shows the cell density near the end of the run: a
dark uniform background with a few bright, compact aggregates.
"""

# %%
# The example builds `KellerSegelSystem` on a periodic square of side 32 with 32 sites per side, with the
# chemotactic sensitivity `chi = 5`, five times the threshold, and the cells at density 1 with 1% noise. In two
# dimensions the aggregates collapse in finite time, so the run stops at `t = 10.5`, shortly before the density blows
# up. The default blueprint shows the cell density as an image.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, gradient, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SolverError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state


class ChemotaxisElement(Element):
    """Sites with the density `rho` of cells and the concentration `c` of a chemical.

    Args:
        label:
            The label of the sites.

        rho:
            The initial density of cells, one per site or shared.

        c:
            The initial concentration of the chemical, one per site or shared.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, rho: object = 1.0, c: object = 1.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.rho = rho
        self.c = c


class ChemotaxisInteraction(Interaction):
    """Keller-Segel chemotaxis of cells that climb the gradient of a chemical they secrete.

    The cells diffuse and drift up the chemical, `rho_t = D laplacian(rho) - chi div(rho grad c)`, and the chemical
    diffuses, is secreted by the cells, and decays, `c_t = Dc laplacian(c) + rho - k c`. Above a critical mass the cells
    aggregate and the density blows up in finite time. It is a colony of slime mould amoebae or of bacteria that
    gather.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, with the density `rho` and the chemical `c`.

        D:
            The diffusion coefficient of the cells.

        chi:
            The chemotactic sensitivity.

        Dc:
            The diffusion coefficient of the chemical.

        k:
            The decay rate of the chemical.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D: Annotated[float, RealSet.open(0, oo)] = 1.0,
        chi: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        Dc: Annotated[float, RealSet.open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D
        self.chi = chi
        self.Dc = Dc
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift and diffusion of the cells and the balance of the chemical of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        rho, c = s.get_value(f'{self.target}.rho'), s.get_value(f'{self.target}.c')
        self.laws_ = [
            DynamicLaw(
                target=rho.diff(t),
                rate=s.get_value('D') * laplacian(rho) - s.get_value('chi') * divergence(rho * gradient(c)),
            ),
            DynamicLaw(target=c.diff(t), rate=s.get_value('Dc') * laplacian(c) + rho - s.get_value('k') * c),
        ]


class KellerSegelSystem(BaseSystem):
    """The Keller-Segel system of diffusing cells that climb a chemical gradient.

    The cells secrete the chemical.

    The cell density follows `rho_t = D laplacian(rho) - chi div(rho grad(c))` and the chemical `c_t = Dc laplacian(c) +
    rho - k c`, on a periodic square. The total number of cells is conserved. The uniform state of density `rho_0` is
    unstable when the chemotactic drive `chi rho_0` exceeds `D (k + Dc q^2)` for the longest wave `q = 2 pi / length`.
    The cells then aggregate into dense spots, which in two dimensions collapse in finite time, so a run above the
    threshold ends before the density blows up. The system has the cell density `colony.rho` and the chemical
    `colony.c`.

    Args:
        shape:
            The number of sites along both axes of the periodic lattice.

        length:
            The side of the square.

        D:
            The diffusivity of the cells.

        chi:
            The chemotactic sensitivity.

        Dc:
            The diffusivity of the chemical.

        k:
            The decay rate of the chemical.

        density:
            The mean cell density `rho_0`, perturbed by 1% noise, with the chemical at its uniform value `rho_0 / k`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the noise.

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
        - te Vrugt and Wittkowski 2024
        - Keller and Segel 1970
        - Horstmann 2003
    """

    _topics = ('field', 'chemotaxis', 'aggregation', 'collapse', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
        length: float = 32.0,
        D: float = 1.0,
        chi: float = 5.0,
        Dc: float = 1.0,
        k: float = 1.0,
        density: float = 1.0,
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
        self.length = length
        self.D = D
        self.chi = chi
        self.Dc = Dc
        self.k = k
        self.density = density

    def _build_system(self) -> System:
        """Return the Keller-Segel system of diffusing cells that climb a chemical gradient."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        colony = ChemotaxisElement(
            'colony',
            rho=(self.density * (1 + 0.01 * rng.uniform(-1.0, 1.0, shape))).ravel(),
            c=np.full(shape, self.density / self.k).ravel(),
            space=LatticeSpace(shape, spacing=self.length / shape[0]),
        )
        chemotaxis = ChemotaxisInteraction('chemotaxis', target='colony', D=self.D, chi=self.chi, Dc=self.Dc, k=self.k)
        return System(self.label, components=[colony, chemotaxis])


SYSTEM = 'keller_segel'

system = KellerSegelSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(43) * 0.25, observers=[observer])

# %%
# Linear instability and conservation
# ------------------------------------
# Around the uniform state, a mode grows at the largest eigenvalue of `[[D L, chi rho_0 G], [1, Dc L - k]]`, the
# linearised laws, where `L` is the eigenvalue of the Laplacian, `-q^2` in the continuum, and `G` that of the
# chemotactic term, `q^2` in the continuum. On the lattice of unit spacing, the finite differences give
# `L = -sum(2 - 2 cos q_i)` and, for the central gradient inside the central divergence, `G = sum(sin^2 q_i)`. The
# fluctuations of the density should rise towards the largest of these rates over the modes of the lattice, and then
# grow faster than exponentially as the aggregates collapse. The total number of cells should stay constant.

rho = trajectory.get_lattice('colony.rho')
times = trajectory.times
axis = 2 * np.pi * np.fft.fftfreq(32)
qx, qy = np.meshgrid(axis, axis)
discrete_laplacian = -(2 - 2 * np.cos(qx)) - (2 - 2 * np.cos(qy))
chemotaxis = np.sin(qx) ** 2 + np.sin(qy) ** 2
fastest = max(
    np.linalg.eigvals([[lap, 5.0 * drive], [1.0, lap - 1.0]]).real.max()
    for lap, drive in zip(discrete_laplacian.ravel(), chemotaxis.ravel(), strict=True)
)
spread = rho.std(axis=(1, 2))

fig, (growth, mass) = plt.subplots(1, 2, figsize=(10, 4))
growth.semilogy(times, spread, label='standard deviation of the density')
growth.semilogy(times, spread[4] * np.exp(fastest * (times - times[4])), 'k--', label=f'linear rate {fastest:.2f}')
growth.set_xlabel('time')
growth.set_ylabel('density fluctuations')
growth.set_title('Linear growth, then collapse')
growth.legend()
mass.plot(times, rho.sum(axis=(1, 2)) / rho[0].sum() - 1)
mass.set_xlabel('time')
mass.set_ylabel('relative change of the number of cells')
mass.set_title('The number of cells is conserved')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Below the chemotactic threshold the cells spread out and
# conserve their number, and above it they collapse in finite time, which the solver reports.

check_system(KellerSegelSystem(random_state=0))
run = (
    KellerSegelSystem(shape=(32, 32), length=32.0, chi=0.5, random_state=0)
    .prepare()
    .simulate(np.arange(0.0, 21.0, 5.0))
)
rho = run.get_lattice('colony.rho')
np.testing.assert_allclose(rho.sum(axis=(1, 2)), rho[0].sum())
assert np.ptp(rho[-1]) < 0.1 * np.ptp(rho[0])
with expect_error(SolverError, 'blows up'):
    KellerSegelSystem(shape=(32, 32), length=32.0, chi=5.0, random_state=0).prepare().simulate(
        np.arange(0.0, 21.0, 5.0),
    )
