"""
# Diffusion in a speckle field

Colloids diffuse through the random light pattern of a speckle field, whose bright hotspots pull them in by optical
gradient forces. In a strong field a particle is caught by a hotspot, rattles there for a long time, and only
occasionally escapes to the next one, so its diffusion becomes anomalous and slower. The view shows 300 particles
gathered in clumps at the hotspots of the field.
"""

# %%
# The example builds `DiffusionInASpeckleFieldSystem` with 50 hotspots in a square of side 100 and the field strength
# 30. The Euler-Maruyama stepper takes steps of 0.01 and the observer saves every frame of 0.25, drawing the particles
# as points at their positions. The blueprint shows them over the square of the hotspots, large enough to read in the
# gallery thumbnail.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import SR, exp, oo, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import FrictionNoiseInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

SDE_SOLVER = SDESolver(dt=0.01)


class SpeckleFieldInteraction(Interaction):
    """Random optical speckle field of Gaussian hotspots.

    The field drags particles up its gradient at `u grad(I)`.

    The potential is `-u I(x)`, with the intensity `I(x) = sum_i I_i exp(-|x - c_i|^2 / d_i^2)` of hotspots whose
    centers, intensities relative to `strength`, and decay lengths are fixed when the field is created.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        strength:
            The product `u I0` of the polarizability constant and the reference intensity.

        centers:
            The centers of the hotspots.

        intensities:
            The intensities of the hotspots in units of the reference intensity.

        lengths:
            The decay lengths of the hotspots.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        strength: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        centers: tuple[tuple[float, float], ...] = (),
        intensities: tuple[float, ...] = (),
        lengths: tuple[float, ...] = (),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.strength = strength
        self.centers = centers
        self.intensities = intensities
        self.lengths = lengths

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target up the gradient of the intensity.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        gradient = vector(SR, [0] * len(x))
        for center, height, length in zip(self.centers, self.intensities, self.lengths, strict=True):
            offset = x - vector(SR, center)
            gradient += -2 * height * exp(-offset.dot_product(offset) / length**2) * offset / length**2
        self.laws_ = [RateLaw(x, context.strength * gradient)]


class DiffusionInASpeckleFieldSystem(BaseSystem):
    """Brownian particles in a random speckle field.

    The particles are trapped at hotspots for longer as the field grows stronger.

    The hotspots sit at random places in a square, with intensities `r^(-1/2)` and decay lengths `length r^(-1/2)` for
    independent uniform numbers `r`. The particles start at random places in the middle half of the square.

    The default strength 30 draws the particles into the hotspots over the first ten time units and lets them escape now
    and then, so from time 10 to 60 their mean squared displacement grows as `t^0.36`, a tenth of free diffusion. A
    strength of 100 or more traps every particle within the first frames and leaves only the rattling inside one
    hotspot, with a flat mean squared displacement. The system has the positions `beads.x`.

    Args:
        n_particles:
            The number of independent particles.

        n_hotspots:
            The number of hotspots.

        size:
            The side of the square of the hotspots.

        strength:
            The product `u I0` of the polarizability constant and the reference intensity.

        length:
            The reference decay length of the hotspots.

        D:
            The diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the hotspots and the initial positions.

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
        - Argun et al. 2021
        - Volpe, Volpe, and Gigan 2014
    """

    _topics = ('anomalous diffusion', 'sde', 'optical forces', 'disorder')

    def __init__(
        self,
        *,
        n_particles: int = 100,
        n_hotspots: int = 50,
        size: float = 100.0,
        strength: float = 30.0,
        length: float = 10.0,
        D: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.n_hotspots = n_hotspots
        self.size = size
        self.strength = strength
        self.length = length
        self.D = D

    def _build_system(self) -> System:
        """Return the system of Brownian particles in a random speckle field."""
        rng = check_random_state(self.random_state)
        centers = rng.uniform(0.0, self.size, (self.n_hotspots, 2))
        intensities = (1 - rng.random(self.n_hotspots)) ** -0.5
        lengths = self.length * (1 - rng.random(self.n_hotspots)) ** -0.5
        speckle = SpeckleFieldInteraction(
            'speckle',
            target='beads',
            strength=self.strength,
            centers=tuple((float(x), float(y)) for x, y in centers),
            intensities=tuple(float(item) for item in intensities),
            lengths=tuple(float(item) for item in lengths),
        )
        positions = rng.uniform(self.size / 4, 3 * self.size / 4, (self.n_particles, 2))
        beads = Element('beads', values={'x': positions}, n_members=self.n_particles)
        return System(
            self.label,
            elements=[beads],
            interactions=[speckle, FrictionNoiseInteraction('bath', target='beads', temperature=self.D)],
            space=ContinuousSpace(n_dim=2),
        )


SYSTEM = 'diffusion_in_a_speckle_field'

system = DiffusionInASpeckleFieldSystem(n_particles=300, strength=30.0, random_state=0)
view = rrb.Spatial2DView(
    origin='/beads',
    name='beads',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0, 100), y_range=(-100, 0)),
    overrides={'beads': rr.Points2D.from_fields(radii=0.8).visualizer()},
)
blueprint = rrb.Blueprint(
    view,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
visuals = {'beads': ('points', {'position': 'x', 'radius': 0.8})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, visuals=visuals, interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(241) * 0.25, observers=[observer])

# %%
# Trapping slows diffusion
# ------------------------
# Without a field the mean squared displacement in the plane is `4 D t`. Measured from time 10, once the particles
# have fallen into the hotspots, the mean squared displacement should fall further below the free line as the field
# grows stronger and the hotspots hold the particles for longer: a plateau broken by rare escapes in the field of
# strength 30, and a flat plateau, the rattling inside one hotspot, in the field of strength 100.

fig, ax = plt.subplots(figsize=(7, 4))
for strength in (0.0, 30.0, 100.0):
    field = DiffusionInASpeckleFieldSystem(n_particles=300, strength=strength, solver=solver, random_state=1).prepare()
    run = field.simulate(horizon=np.arange(281) * 0.25)
    positions = run.get_values('beads.x')[40:]
    times = run.times[41:] - 10
    squared = np.mean(np.sum((positions[1:] - positions[0]) ** 2, axis=-1), axis=1)
    ax.loglog(times, squared, label=f'strength {strength:.0f}')
ax.loglog(times, 4 * times, '--', color='black', label='free diffusion, 4 D t')
ax.set_xlabel('time t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Hotspots trap the particles and slow their spreading')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a strong field traps particles that diffuse freely without it,
# and the default field gives anomalous diffusion.

check_system(DiffusionInASpeckleFieldSystem(n_particles=300, strength=30.0, random_state=0))

# Check that particles diffuse freely without the speckle field and are trapped by a strong one.
coefficients = {}
for strength in (0.0, 1000.0):
    system = DiffusionInASpeckleFieldSystem(
        n_particles=200,
        strength=strength,
        solver=SDESolver(dt=0.01),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(51.0))
    positions = trajectory.get_values('beads.x')
    coefficients[strength] = ((positions[-1] - positions[20]) ** 2).sum(axis=-1).mean() / (4 * 30)
np.testing.assert_allclose(coefficients[0.0], 1.0, rtol=0.15)
assert coefficients[1000.0] < 0.1

# Check that the default field draws the particles in over several frames and lets them escape slowly.
system = DiffusionInASpeckleFieldSystem(solver=SDESolver(dt=0.01), random_state=0)
trajectory = system.prepare().simulate(horizon=np.arange(121) * 0.5)
positions = np.asarray(trajectory.get_values('beads.x'))
times = trajectory.times[21:] - trajectory.times[20]
squared = ((positions[21:] - positions[20]) ** 2).sum(axis=-1).mean(axis=-1)
exponent = np.polyfit(np.log(times), np.log(squared), 1)[0]
assert np.linalg.norm(positions[1] - positions[0], axis=-1).mean() < 5
assert 0.0 < exponent < 0.8
