"""
# Gray-Scott

A square seed at the centre breaks into spots of the activator `v`, which divide and push outwards until they fill the
domain with a pattern of separate spots, while the substrate `u` is used up where the spots sit.
"""

# %%
# The default blueprint has one 2D view per field state. Naming the `v` field as primary puts its view first, so it
# becomes the thumbnail, with the `u` field beside it.

import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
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
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.problems import Frame
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import Interaction
from skcomplex.types import Observable

GRAY_SCOTT_SOLVER = RungeKuttaSolver(dt=1.0)


class GrayScottSystem(ReactionDiffusionSystem):
    """The Gray-Scott reaction-diffusion system, seeded in its middle.

    It grows spots that replicate.

    Every site of a periodic lattice runs the kinetics of `CubicAutocatalysisSystem`, the cubic autocatalysis of the
    activator on the substrate, the feed `F` of the substrate, and the removal `F + k` of the activator, and both
    diffuse. The substrate is `cells.u` and the activator `cells.v`. The interaction `flow` holds the feed rate `F`,
    since the feed and the washouts of both species run at it, and the decay holds the kill rate `k`.

    Args:
        shape:
            The number of rows and columns of the periodic lattice.

        Du:
            The diffusion of the substrate `u`.

        Dv:
            The diffusion of the activator `v`.

        F:
            The feed rate.

        k:
            The kill rate.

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
        - Gray and Scott 1984
        - Pearson 1993
    """

    _topics = ('field', 'reaction-diffusion', 'self-replication', 'pde')

    @staticmethod
    def _get_flow(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the feed of the substrate and the washouts of both species at the feed rate `F`."""
        return [
            DynamicLaw(target=s.get_value('cells.u'), rate=s.get_value('F') * (1 - s.get_value('cells.u'))),
            DynamicLaw(target=s.get_value('cells.v'), rate=-s.get_value('F') * s.get_value('cells.v')),
        ]

    def __init__(
        self,
        *,
        shape: Sequence[int] = (128, 128),
        Du: float = 0.16,
        Dv: float = 0.08,
        F: float = 0.035,
        k: float = 0.065,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = GRAY_SCOTT_SOLVER,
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
        self.Du = Du
        self.Dv = Dv
        self.F = F
        self.k = k

    def _get_reactions(self) -> list[Interaction]:
        """Return the reactions and the flow of the Gray-Scott system at every site of `cells`.

        The flow runs at the feed rate `F` and the decay at the kill rate `k`.
        """
        return [
            CubicAutocatalysisInteraction('autocatalysis', target='cells', substrate='u', autocatalyst='v'),
            Interaction('flow', constants={'F': self.F}, laws=GrayScottSystem._get_flow),
            ReactionInteraction('decay', target='cells', reactants={'v': 1}, k=self.k),
        ]

    def _get_space(self) -> LatticeSpace:
        """Return the periodic lattice of the shape."""
        return LatticeSpace(tuple(self.shape))

    def _get_states(self) -> dict[str, object]:
        """Return the fields seeded in their middle."""
        shape = tuple(self.shape)
        u, v = np.ones(shape), np.zeros(shape)
        middle = tuple(slice(size // 2 - size // 10, size // 2 + size // 10) for size in shape)
        u[middle], v[middle] = 0.5, 0.25
        noise = get_small_noise(shape, 0.01, self.random_state)
        return {'u': u + noise, 'v': v + np.abs(noise)}

    def _get_constants(self) -> dict[str, object]:
        """Return the diffusivities."""
        return {'Du': self.Du, 'Dv': self.Dv}

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the diffusivities `Du` and `Dv` of the sites."""
        return {'u': get_u_diffusivity, 'v': get_v_diffusivity}

    def _get_equation_interactions(self) -> list[Interaction]:
        """Return the reactions and the flow at every site."""
        return self._get_reactions()


SYSTEM = 'gray_scott'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='cells/v', interval=2)
trajectory = GrayScottSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(501) * 20)

# %%
# Final pattern and its radial power spectrum
# -------------------------------------------
# A pattern of spots at a typical spacing gives a ring in the two-dimensional power spectrum of `v`, so its radial
# average should show a peak at the wavenumber of the spot spacing, beyond the low wavenumbers of the round outline
# of the patterned region.

v = trajectory.get_lattice('cells.v')[-1]
power = np.abs(np.fft.fftshift(np.fft.fft2(v - v.mean()))) ** 2
size = v.shape[0]
radius = np.hypot(*np.indices(v.shape) - size // 2).astype(int)
radial = np.bincount(radius.ravel(), power.ravel()) / np.bincount(radius.ravel())
wavenumbers = np.arange(len(radial))[1 : size // 2]
patterned = wavenumbers >= 4
peak = wavenumbers[patterned][radial[1 : size // 2][patterned].argmax()]
fig, (field, spectrum) = plt.subplots(1, 2, figsize=(10, 4))
field.imshow(v, cmap='viridis')
field.set_title('v at the last frame')
field.set_axis_off()
spectrum.semilogy(wavenumbers, radial[1 : size // 2])
spectrum.axvline(peak, color='black', linestyle='--', label=f'peak: spacing {size / peak:.1f} cells')
spectrum.set_xlabel('wavenumber (cycles per domain)')
spectrum.set_ylabel('radial power')
spectrum.set_title('Radial power spectrum of v')
spectrum.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, holds its feed rate on the flow and its kill rate on the
# decay, and logs both fields as images every frame.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


class Images:
    """Recording stand-in that keeps the images logged to it."""

    def __init__(self):
        self.images = []

    def log(self, path, archetype):
        """Keep a logged image with its path."""
        self.images.append((path, type(archetype).__name__))


check_system(GrayScottSystem(random_state=0))

built = GrayScottSystem(shape=(8, 8), F=0.04, k=0.06, random_state=0).prepare().system_
params = built.get_params()
assert (params['flow__F'], params['decay__k']) == (0.04, 0.06)
washed = built.set_params(flow__F=1.0).prepare().simulate(horizon=_horizon(20, 20)).get_values('cells.u')
assert np.abs(washed[-1] - 1).max() < 1e-3
activator = built.set_params(decay__k=1.0).prepare().simulate(horizon=_horizon(20, 20)).get_values('cells.v')
assert np.abs(activator[-1]).max() < np.abs(activator[0]).max()

streamed = (
    GrayScottSystem(shape=(32, 32), solver=RungeKuttaSolver(dt=1.0), random_state=0)
    .prepare()
    .simulate(horizon=_horizon(40, 20))
)
problem, recording = streamed.problem, Images()
visual = RerunObserver().prepare(problem).visuals_[0].set_params(recording=recording).prepare(problem)
for step in range(len(streamed.times)):
    visual.apply(Frame(step, 0.0, streamed.states[step], streamed.constants[-1], problem))
assert recording.images == [('cells/u', 'Image'), ('cells/v', 'Image')] * 3


def _check_saved_frames():
    """Check that a run saved to a file logs every frame."""
    with tempfile.TemporaryDirectory() as folder:
        saved = RerunObserver('gray-scott', save_path=Path(folder) / 'gray-scott.rrd')
        GrayScottSystem(shape=(32, 32), random_state=0).prepare().simulate(_horizon(40, 20), observers=[saved])
        assert saved.logged_frames_ == 3


_check_saved_frames()
