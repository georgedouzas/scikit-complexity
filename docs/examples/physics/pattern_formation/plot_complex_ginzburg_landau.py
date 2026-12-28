"""
# Complex Ginzburg-Landau

The complex Ginzburg-Landau equation `A_t = A + (1 + i b) laplacian(A) - (1 + i c) |A|^2 A` is the generic equation
of a medium near the onset of oscillations. With `1 + b c < 0` the uniform oscillation is unstable, and the field
breaks into defect turbulence: spiral cores where the amplitude vanishes are born and annihilated in pairs, and the
phase winds by a full turn around each of them.
"""

# %%
# A 64 x 64 periodic square of side 64 starts from small noise with `b = 1` and `c = -1.5`, and the run uses the
# fourth-order exponential time differencing solver of the system with a step of 0.1. The default blueprint shows the
# real part of the amplitude, whose bands curl around the defects.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SplitSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state

COMPLEX_GINZBURG_LANDAU_SOLVER = SplitSolver(method='etdrk4', dt=0.1)


class GinzburgLandauElement(Element):
    """Sites of a complex amplitude `A = u + i v`, held as its real part `u` and its imaginary part `v`.

    Args:
        label:
            The label of the field.

        u:
            The initial real part of the amplitude, one value per site or one for all.

        v:
            The initial imaginary part of the amplitude, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, v: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.v = v


class GinzburgLandauInteraction(Interaction):
    """The complex Ginzburg-Landau dynamics `A_t = A + (1 + i b) laplacian(A) - (1 - i c) |A|^2 A` of an amplitude.

    The amplitude `A = u + i v` of the target is held as its real and imaginary parts. Without the Laplacian every site
    is a Stuart-Landau oscillator, and the dispersion `b` and the nonlinear frequency shift `c` set whether plane waves
    are stable or break into spiral defect chaos.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the field, with the real part `u` and the imaginary part `v`.

        b:
            The linear dispersion.

        c:
            The nonlinear frequency shift.
    """

    def __init__(self, label: str, *, target: Role, b: float = 1.0, c: float = -1.5) -> None:
        super().__init__(label)
        self.target = target
        self.b = b
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the real and imaginary parts of the amplitude of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        u, v = s.get_value(f'{self.target}.u'), s.get_value(f'{self.target}.v')
        square = u**2 + v**2
        self.laws_ = [
            DynamicLaw(
                target=u.diff(t),
                rate=u + laplacian(u) - s.get_value('b') * laplacian(v) - square * (u - s.get_value('c') * v),
            ),
            DynamicLaw(
                target=v.diff(t),
                rate=v + s.get_value('b') * laplacian(u) + laplacian(v) - square * (s.get_value('c') * u + v),
            ),
        ]


class ComplexGinzburgLandauSystem(BaseSystem):
    """The complex Ginzburg-Landau equation.

    The equation is `A_t = A + (1 + i b) laplacian(A) - (1 + i c) |A|^2 A`.

    The amplitude `A = u + i v` is held as its real and imaginary parts, and the linear part couples them per Fourier
    mode. With `1 + b c < 0` the uniform oscillation is unstable and spiral defects turn into turbulence. The system has
    the real part `medium.u` and the imaginary part `medium.v`.

    Args:
        shape:
            The number of sites along both axes of the periodic lattice.

        length:
            The side of the square.

        b:
            The linear dispersion.

        c:
            The nonlinear dispersion.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the small random initial amplitude.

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
            The solver of the problem: `'auto'` for exponential steps of 0.1, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Aranson and Kramer 2002
        - Gros 2015
    """

    _topics = ('field', 'chaos', 'spirals', 'spectral', 'pde')

    @staticmethod
    def _get_noise(shape: tuple[int, ...], scale: float, random_state: int | np.random.Generator | None) -> Array:
        """Return small uniform noise of a shape."""
        return scale * check_random_state(random_state).uniform(-1.0, 1.0, size=shape)

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        length: float = 64.0,
        b: float = 1.0,
        c: float = -1.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = COMPLEX_GINZBURG_LANDAU_SOLVER,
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
        self.b = b
        self.c = c

    def _build_system(self) -> System:
        """Return the system of the complex Ginzburg-Landau equation from a small random amplitude."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        u = ComplexGinzburgLandauSystem._get_noise(shape, 0.01, rng)
        v = ComplexGinzburgLandauSystem._get_noise(shape, 0.01, rng)
        space = LatticeSpace(shape, spacing=self.length / shape[0], discretization='spectral')
        medium = GinzburgLandauElement('medium', u=u.ravel(), v=v.ravel(), space=space)
        dynamics = GinzburgLandauInteraction('dynamics', target='medium', b=self.b, c=self.c)
        return System(
            self.label,
            components=[medium, dynamics],
        )


SYSTEM = 'complex_ginzburg_landau'


def wrap_angle(angles):
    """Return angles in `(-pi, pi]`."""
    return np.angle(np.exp(1j * np.asarray(angles)))


system = ComplexGinzburgLandauSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(151.0))

# %%
# Defects and amplitude
# ---------------------
# A defect is a plaquette around which the phase of `A` winds by a full turn. After the noise grows into the limit
# cycle, the number of defects should settle to fluctuate around a steady value, the signature of defect turbulence,
# while the mean amplitude `|A|` stays a little below 1, held down by the defects and the phase gradients.

real = np.asarray(trajectory.get_lattice('medium.u'))
imaginary = np.asarray(trajectory.get_lattice('medium.v'))
phase = np.angle(real + 1j * imaginary)
right, down = np.roll(phase, -1, axis=-1), np.roll(phase, -1, axis=-2)
corner = np.roll(right, -1, axis=-2)
winding = wrap_angle(right - phase) + wrap_angle(corner - right) + wrap_angle(down - corner) + wrap_angle(phase - down)
defects = (np.abs(winding) > np.pi).sum(axis=(1, 2))
amplitude = np.abs(real + 1j * imaginary).mean(axis=(1, 2))
fig, (count, size) = plt.subplots(1, 2, figsize=(11, 4))
count.plot(trajectory.times, defects)
count.set_xlabel('time')
count.set_ylabel('defects')
count.set_title('Defects are born and annihilated in pairs')
size.plot(trajectory.times, amplitude)
size.set_xlabel('time')
size.set_ylabel('mean |A|')
size.set_title('The amplitude saturates below 1')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the random state fixes both parts of the initial amplitude, and
# a uniform amplitude of modulus 1 keeps its modulus and turns at the frequency `-c`.

check_system(ComplexGinzburgLandauSystem(random_state=0))
first, second, other = (
    ComplexGinzburgLandauSystem(shape=(8, 8), random_state=seed).prepare().system_ for seed in (1, 1, 2)
)
for part in ('u', 'v'):
    values = [
        np.asarray(getattr(built, part)) for built in (first.components[0], second.components[0], other.components[0])
    ]
    np.testing.assert_array_equal(values[0], values[1])
    assert not np.array_equal(values[0], values[2])
uniform_space = LatticeSpace((4, 4), discretization='spectral')
medium = GinzburgLandauElement('medium', u=np.ones(16), v=np.zeros(16), space=uniform_space)
dynamics = GinzburgLandauInteraction('dynamics', target='medium', c=-1.5)
cycle = System(components=[medium, dynamics], solver=SplitSolver(method='etdrk4', dt=0.01))
run = cycle.prepare().simulate(horizon=np.arange(2.0))
u, v = run.get_values('medium.u')[-1], run.get_values('medium.v')[-1]
np.testing.assert_allclose(u**2 + v**2, 1.0, atol=1e-8)
np.testing.assert_allclose(np.arctan2(v, u), 1.5, atol=1e-6)
