"""
# Schnakenberg patterns

Noise of one percent around the uniform steady state grows into a regular pattern of spots of the activator `u`, a
Turing pattern that forms because the inhibitor `v` diffuses forty times faster than `u`.
"""

# %%
# The example builds `SchnakenbergSystem` on a 64 by 64 grid with `a = 0.1`, `b = 0.9`, `Du = 1`, and `Dv = 40`,
# and integrates it with RK4. Naming the `u` field as primary puts its view first, so it becomes the thumbnail.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.chemistry.kinetics import (
    CubicAutocatalysisInteraction,
    get_small_noise,
    get_u_diffusivity,
    get_v_diffusivity,
)
from shared.general.dynamics import ReactionDiffusionSystem
from shared.general.reactions import ReactionInteraction
from skcomplex.core.analysis import spectrum
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable

SCHNAKENBERG_SOLVER = RungeKuttaSolver(dt=0.005)


class SchnakenbergSystem(ReactionDiffusionSystem):
    """The Schnakenberg reaction-diffusion system.

    It forms Turing patterns from noise when `Dv >> Du`.

    The steady state `u = a + b`, `v = b / (a + b)^2` is stable without diffusion and unstable to perturbations of a
    band of wavelengths with it. The concentrations are `cells.u` and `cells.v`.

    Args:
        shape:
            The number of sites along every dimension of the periodic lattice.

        a:
            The production of `u`.

        b:
            The production of `v`.

        Du:
            The diffusion of the activator `u`.

        Dv:
            The diffusion of the inhibitor `v`.

        spacing:
            The distance between sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Schnakenberg 1979
        - Turing 1952
        - Murray 2003
    """

    _topics = ('field', 'reaction-diffusion', 'Turing', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        a: float = 0.1,
        b: float = 0.9,
        Du: float = 1.0,
        Dv: float = 40.0,
        spacing: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SCHNAKENBERG_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='cells',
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
        self.shape: Sequence[int] = shape
        self.a = a
        self.b = b
        self.Du = Du
        self.Dv = Dv
        self.spacing = spacing

    def _get_reactions(self) -> list[ReactionInteraction]:
        """Return the reactions of the Schnakenberg system at every site of `cells`, at the productions `a` and `b`."""
        return [
            ReactionInteraction('production_u', target='cells', products={'u': 1}, k=self.a),
            ReactionInteraction('decay', target='cells', reactants={'u': 1}),
            CubicAutocatalysisInteraction('autocatalysis', target='cells', substrate='v', autocatalyst='u'),
            ReactionInteraction('production_v', target='cells', products={'v': 1}, k=self.b),
        ]

    def _get_space(self) -> LatticeSpace:
        """Return the periodic lattice of the shape."""
        return LatticeSpace(tuple(self.shape))

    def _get_states(self) -> dict[str, object]:
        """Return the fields near their steady state."""
        shape = tuple(self.shape)
        steady_u, steady_v = self.a + self.b, self.b / (self.a + self.b) ** 2
        return {
            'u': steady_u * (1 + get_small_noise(shape, 0.01, self.random_state)),
            'v': np.full(shape, steady_v),
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the diffusivities."""
        return {'Du': self.Du, 'Dv': self.Dv}

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the diffusivities `Du` and `Dv` of the sites."""
        return {'u': get_u_diffusivity, 'v': get_v_diffusivity}

    def _get_equation_interactions(self) -> list[ReactionInteraction]:
        """Return the reactions at every site."""
        return self._get_reactions()


SYSTEM = 'schnakenberg'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='cells/u')
trajectory = SchnakenbergSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 2.0, observers=[observer])

# %%
# Pattern wavelength against the linear instability
# -------------------------------------------------
# At the steady state `u = a + b`, `v = b / (a + b)^2` a mode of wavenumber `q` grows at the largest eigenvalue of
# `[[2 u v - 1 - Du q^2, u^2], [-2 u v, -u^2 - Dv q^2]]`, positive only in a band of wavenumbers. The structure factor
# of the final `u` should peak inside that band, near the fastest growing mode.

a, b, Du, Dv = 0.1, 0.9, 1.0, 40.0
u0, v0 = a + b, b / (a + b) ** 2
u = trajectory.get_lattice('cells.u')[-1]
factor = spectrum(u, kind='structure-factor')
q = np.linspace(0.01, 1.5, 300)
growth = np.array(
    [
        np.linalg.eigvals([[2 * u0 * v0 - 1 - Du * k**2, u0**2], [-2 * u0 * v0, -(u0**2) - Dv * k**2]]).real.max()
        for k in q
    ],
)
fig, (field, spectrum_axes) = plt.subplots(1, 2, figsize=(10, 4))
field.imshow(u, cmap='viridis')
field.set_title('u at the last frame')
field.set_axis_off()
spectrum_axes.plot(factor.wavenumbers, factor.power / factor.power.max(), label='structure factor of u')
spectrum_axes.plot(q, growth / growth.max(), color='black', label='linear growth rate')
spectrum_axes.axhline(0.0, color='gray', linewidth=0.8)
spectrum_axes.axvline(q[np.argmax(growth)], color='black', linestyle='--', linewidth=0.8)
spectrum_axes.set_xlim(0, 1.5)
spectrum_axes.set_ylim(-0.5, 1.1)
spectrum_axes.set_xlabel('wavenumber q')
spectrum_axes.set_ylabel('normalized value')
spectrum_axes.set_title('The pattern grows from the unstable band')
spectrum_axes.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, forms a stationary pattern with the wavelength of the
# linear prediction, and holds its productions on the reactions.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _turing_wavelength(a, b, du, dv):
    """Return the wavelength of the fastest growing mode of the Schnakenberg system."""
    u, v = a + b, b / (a + b) ** 2
    jacobian = np.array([[-1 + 2 * u * v, u**2], [-2 * u * v, -(u**2)]])
    wavenumbers = np.linspace(0.01, 2, 4000)
    growth = [np.linalg.eigvals(jacobian - np.diag([du, dv]) * q**2).real.max() for q in wavenumbers]
    return 2 * np.pi / wavenumbers[np.argmax(growth)]


check_system(SchnakenbergSystem(random_state=0))

values = (
    SchnakenbergSystem(shape=(256,), random_state=0, solver=RungeKuttaSolver(dt=0.01))
    .prepare()
    .simulate(horizon=_horizon(600, 50))
    .get_values('cells.u')
)
wavelengths = [256 / np.argmax(np.abs(np.fft.rfft(row - row.mean()))) for row in values[-5:]]
changes = np.abs(np.diff(values[-5:], axis=0)).max(axis=1)
assert len(set(wavelengths)) == 1
assert abs(wavelengths[0] / _turing_wavelength(0.1, 0.9, 1.0, 40.0) - 1) <= 0.1
assert np.all(np.diff(changes) < 0)
assert changes[-1] < 0.05 * np.ptp(values[-1])

schnakenberg = SchnakenbergSystem(shape=(8, 8), a=0.2, b=0.8, random_state=0).prepare().system_.get_params()
assert (schnakenberg['production_u__k'], schnakenberg['production_v__k']) == (0.2, 0.8)
assert 'cells__a' not in schnakenberg
