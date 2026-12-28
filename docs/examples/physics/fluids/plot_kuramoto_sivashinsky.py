"""
# Kuramoto-Sivashinsky equation

The Kuramoto-Sivashinsky equation `u_t = -u u_x - u_xx - u_xxxx` describes flame fronts and thin falling films. The
second derivative pumps energy into long waves, the fourth derivative damps short ones, and the nonlinear term
carries energy between scales, so a smooth start breaks up into cells of a typical size that split, merge, and drift
without ever settling. The space-time image shows the field on a periodic line of length `32 pi`, one row per saved
step with the earliest at the top, a chaotic pattern of ridges that split, merge, and drift.
"""

# %%
# The example builds `KuramotoSivashinskySystem` with 128 Fourier modes, started from Kassam and Trefethen's
# `cos(x / 16) (1 + sin(x / 16))`. The catalog registers the fourth-order exponential time differencing stepper for
# this stiff equation, so it is passed explicitly with steps of 0.25. The observer saves every frame of 0.5 with the
# default blueprint, whose primary view is the space-time image of the field.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SplitSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

KURAMOTO_SIVASHINSKY_SOLVER = SplitSolver(method='etdrk4', dt=0.25)


class KuramotoSivashinskyElement(Element):
    """Sites of a flame front or a thin film.

    The field follows `du/dt = -d(u^2 / 2)/dx - laplacian(u) - laplacian(laplacian(u))`.

    The conservation of the flux `u^2 / 2` and the rate of the linear operator are interactions of the system.

    Args:
        label:
            The label of the front.

        u:
            The initial height of the front, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class KuramotoSivashinskySystem(BaseSystem):
    """The Kuramoto-Sivashinsky equation `u_t = -u u_x - u_xx - u_xxxx`.

    The equation is spatiotemporally chaotic.

    The field is spectral on a periodic line, started from `cos(x / 16) (1 + sin(x / 16))` as in Kassam and Trefethen,
    and the stiff fourth derivative suits exponential time differencing.

    The derivative of the nonlinear term `u²/2` is dealiased by the two-thirds rule: it keeps only the wavenumbers below
    a third of `2 π n_modes / length`, 2.67 for the defaults, so the spectrum drops to round-off from `q = 2.69` on. The
    cut costs little, since the modes there decay at the rate `q⁴ - q²` above 45, and with the defaults the power at the
    last kept mode is five decades below the peak near `q = 0.6`. More modes on the same length move the cut up in
    proportion. The system has the field `line.u`.

    Args:
        n_modes:
            The number of sites, and of Fourier modes.

        length:
            The length of the line.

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
            The solver of the problem: `'auto'` for exponential steps of 0.25, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Kuramoto 1978
        - Sivashinsky 1977
        - Kassam and Trefethen 2005
    """

    _topics = ('field', 'chaos', 'spectral', 'stiff', 'pde')

    def __init__(
        self,
        *,
        n_modes: int = 128,
        length: float = 32 * math.pi,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KURAMOTO_SIVASHINSKY_SOLVER,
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
        self.n_modes = n_modes
        self.length = length

    def _build_system(self) -> System:
        """Return the system of the Kuramoto-Sivashinsky equation from the start of Kassam and Trefethen."""
        spacing = self.length / self.n_modes
        positions = np.arange(1, self.n_modes + 1) * spacing
        u = np.cos(positions / 16) * (1 + np.sin(positions / 16))
        space = LatticeSpace(self.n_modes, spacing=spacing, discretization='spectral')
        transport = Interaction(
            'transport',
            roles={'target': 'line'},
            laws=lambda s: [
                DynamicLaw(target=s.get_value('line.u'), rate=-divergence([s.get_value('line.u') ** 2 / 2])),
            ],
        )
        linear = Interaction(
            'linear',
            roles={'target': 'line'},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('line.u').diff(s.get_value('time')),
                    rate=-laplacian(s.get_value('line.u')) - laplacian(laplacian(s.get_value('line.u'))),
                ),
            ],
        )
        return System(
            self.label,
            components=[KuramotoSivashinskyElement('line', u=u, space=space), transport, linear],
        )


SYSTEM = 'kuramoto_sivashinsky'

system = KuramotoSivashinskySystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(300) * 0.5)

# %%
# The cell size set by the linear instability
# -------------------------------------------
# A Fourier mode `exp(i q x)` grows at the linear rate `q^2 - q^4`, positive for `q < 1` and largest at
# `q = 1 / sqrt 2`. In the chaotic state the time-averaged power spectrum of a long run should peak near this
# wavenumber, set the cell size near `2 pi sqrt 2 = 8.9`, and fall off exponentially above `q = 1`, where the modes
# decay.

run = KuramotoSivashinskySystem().prepare().simulate(horizon=1000)
field = run.get_values('line.u')[200:]
length = 32 * np.pi
wavenumbers = 2 * np.pi * np.fft.rfftfreq(field.shape[1], d=length / field.shape[1])
power = np.mean(np.abs(np.fft.rfft(field, axis=1)) ** 2, axis=0)
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(wavenumbers[1:], power[1:], 'o-', markersize=3, label='time-averaged power spectrum')
ax.axvline(1 / np.sqrt(2), color='black', linestyle='--', label='fastest growing q = 1 / sqrt 2')
ax.axvline(1.0, color='gray', linestyle=':', label='stable above q = 1')
ax.set_xlim(0, 2.6)
ax.set_xlabel('wavenumber q')
ax.set_ylabel('power')
ax.set_title('Chaos selects the scale of the linear instability')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(KuramotoSivashinskySystem())
