"""
# Lenia

Lenia generalises the Game of Life to continuous states, space, and time: every site holds a value in `[0, 1]`, a
smooth ring kernel replaces the eight neighbours, and a smooth growth map replaces the birth and survival rules. Its
rules grow solitons, localized patterns that keep their shape and move like organisms, such as Orbium unicaudatus.
"""

# %%
# The torus has 64 by 64 sites and holds Orbium, with the kernel radius `R = 13`, `T = 10` steps per unit time, and
# the growth map centred at `mu = 0.15` with width `sigma = 0.015`. The run lasts 200 steps and the image shows the
# first channel.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, exp, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import both, clip, convolve, displacement, where
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ParameterError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, Array, Observable, Role

ORBIUM = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0.05, 0.02, 0, 0, 0, 0, 0, 0, 0.24, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0.14, 0.21, 0.21, 0.08, 0.07, 0.1, 0.1, 0.07, 0, 0.25, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0.09, 0.27, 0.36, 0.38, 0.34, 0.19, 0.18, 0.17, 0.18, 0.18, 0.11, 0.35, 0, 0, 0],
        [0, 0, 0, 0, 0.01, 0.07, 0.35, 0.45, 0.47, 0.38, 0.13, 0.08, 0.05, 0.06, 0.12, 0.22, 0.71, 0, 0, 0],
        [0, 0, 0, 0.04, 0.13, 0.18, 0.34, 0.4, 0.38, 0.28, 0.13, 0, 0, 0, 0, 0.05, 0.4, 0.33, 0, 0],
        [0, 0, 0.02, 0.14, 0.17, 0.13, 0.11, 0.25, 0.27, 0.26, 0.21, 0, 0, 0, 0, 0, 0.02, 0.86, 0, 0],
        [0.24, 0, 0.1, 0.17, 0.08, 0, 0, 0.2, 0.31, 0.37, 0.37, 0.24, 0, 0, 0, 0, 0, 0.45, 0.16, 0],
        [0, 0.12, 0.18, 0.11, 0, 0, 0, 0.27, 0.43, 0.51, 0.54, 0.51, 0, 0, 0, 0, 0, 0, 0.52, 0],
        [0, 0.59, 0.22, 0.03, 0, 0, 0, 0.19, 0.53, 0.64, 0.68, 0.68, 0.42, 0, 0, 0, 0, 0, 0.43, 0],
        [0, 0.55, 0.24, 0, 0, 0, 0, 0.03, 0.62, 0.76, 0.84, 0.85, 0.81, 0.11, 0, 0, 0, 0, 0.28, 0.1],
        [0, 0, 0.6, 0, 0, 0, 0, 0, 0.67, 0.87, 0.96, 0.99, 0.97, 0.56, 0, 0, 0, 0, 0.22, 0.14],
        [0, 0, 0.84, 0, 0, 0, 0, 0, 0.51, 0.97, 1, 1, 1, 0.91, 0.28, 0, 0, 0.02, 0.22, 0.13],
        [0, 0, 0.55, 0.07, 0, 0, 0, 0, 0.33, 1, 1, 0.98, 1, 0.97, 0.56, 0.16, 0.05, 0.12, 0.24, 0.09],
        [0, 0, 0.03, 0.45, 0, 0, 0, 0, 0.18, 0.85, 1, 0.89, 0.86, 0.87, 0.65, 0.33, 0.2, 0.22, 0.23, 0.04],
        [0, 0, 0, 0.42, 0.11, 0, 0, 0, 0.11, 0.62, 0.88, 0.82, 0.78, 0.74, 0.61, 0.41, 0.29, 0.27, 0.16, 0],
        [0, 0, 0, 0.08, 0.33, 0.07, 0, 0, 0.12, 0.42, 0.67, 0.72, 0.68, 0.63, 0.53, 0.4, 0.31, 0.22, 0.06, 0],
        [0, 0, 0, 0, 0.16, 0.26, 0.15, 0.12, 0.17, 0.34, 0.5, 0.56, 0.55, 0.5, 0.43, 0.34, 0.24, 0.12, 0, 0],
        [0, 0, 0, 0, 0, 0.15, 0.23, 0.24, 0.26, 0.32, 0.39, 0.42, 0.41, 0.36, 0.31, 0.23, 0.13, 0.02, 0, 0],
        [0, 0, 0, 0, 0, 0, 0.07, 0.17, 0.23, 0.25, 0.27, 0.28, 0.26, 0.23, 0.16, 0.09, 0.02, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0.06, 0.1, 0.13, 0.13, 0.12, 0.08, 0.04, 0, 0, 0, 0, 0],
    ],
)
MIN_AXES = 2
CHANNELS = ('A', 'B', 'C')


class LeniaSiteElement(Element):
    """Site of a Lenia world, with a value in `[0, 1]` for each of its channels.

    A world has up to three channels. The updates of the world change the channels, and a world of one channel leaves
    `B` and `C` at 0. With `space`, the element holds one site on every site of the space.

    Args:
        label:
            The label of the sites.

        A:
            The initial value of the first channel, or one value per site.

        B:
            The initial value of the second channel, or one value per site.

        C:
            The initial value of the third channel, or one value per site.

        space:
            The space of the world, such as a torus of sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        A: Annotated[float | Array, RealSet.closed(0, 1)] = 0.0,
        B: Annotated[float | Array, RealSet.closed(0, 1)] = 0.0,
        C: Annotated[float | Array, RealSet.closed(0, 1)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.A = A
        self.B = B
        self.C = C


type RingKernel = tuple[str, float, float, Sequence[float], float, float]


class LeniaUpdateInteraction(Interaction):
    """Update of a channel of a Lenia world by the growth maps of convolutions.

    The convolutions are of channels with ring kernels.

    Every kernel `(source, radius, h, beta, mu, sigma)` reads the state of its source channel, and its concentric
    rings peak at `beta`. At the distance `q` in units of its radius, with `B` rings, it is `beta_i K_C(B q - i)` on
    the ring `i = floor(B q)`, with the bump `K_C(x) = exp(4 - 1 / (x (1 - x)))`, normalised to a sum of 1 over the
    sites. Its growth map is `G(u) = 2 exp(-(u - mu)^2 / (2 sigma^2)) - 1`, and one step adds the growths weighted by
    `h` over the sum of the weights and clips the channel, `A <- [A + sum_k (h_k / h) G_k(K_k * A_k) / T]` in
    `[0, 1]`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the world.

        channel:
            The name of the state of the channel that the update changes.

        kernels:
            The kernels `(source, radius, h, beta, mu, sigma)`, with the name of the state of the source channel and
            the radius in sites.

        T:
            The number of steps per unit time.

        n_dim:
            The number of dimensions of the world.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'world',
        channel: str = 'A',
        kernels: Sequence[RingKernel] = (('A', 13.0, 1.0, (1.0,), 0.15, 0.015),),
        T: float = 10.0,
        n_dim: int = 2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.channel = channel
        self.kernels = kernels
        self.T = T
        self.n_dim = n_dim

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the channel by the growths of the kernels as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        distance = sqrt(sum(displacement(axis) ** 2 for axis in range(self.n_dim)))
        total = sum(kernel[2] for kernel in self.kernels)
        growth: Expression = 0
        for source, radius, weight, peaks, mu, sigma in self.kernels:
            kernel = self._get_shell(distance / radius, peaks) / self._get_norm(radius, peaks)
            potential = convolve(getattr(context.target, source), kernel, math.ceil(radius))
            growth += weight / total * (2 * exp(-((potential - mu) ** 2) / (2 * sigma**2)) - 1)
        value = getattr(context.target, self.channel)
        self.laws_: list[BaseLaw] = [UpdateLaw(value, clip(value + growth / self.T, 0, 1))]

    @staticmethod
    def _get_shell(q: Expression, peaks: Sequence[float]) -> Expression:
        """Return the rings of a kernel at the distance `q` in units of its radius.

        They are zero outside the unit ball.
        """
        rings = len(peaks)
        shell: Expression = 0
        for index, peak in enumerate(peaks):
            x = rings * q - index
            inside = both(x > 0, x < 1)
            shell += where(inside, peak * exp(4 - 1 / where(inside, x * (1 - x), 1)), 0)
        return shell

    def _get_norm(self, radius: float, peaks: Sequence[float]) -> float:
        """Return the sum of the rings of a kernel over the sites within its radius."""
        steps = np.arange(-math.ceil(radius), math.ceil(radius) + 1)
        grid = np.meshgrid(*[steps] * self.n_dim, indexing='ij')
        q: Array = np.sqrt(sum(axis**2 for axis in grid)) / radius
        rings = len(peaks)
        values = np.zeros_like(q)
        for index, peak in enumerate(peaks):
            x = rings * q - index
            inside = (x > 0) & (x < 1)
            values += np.where(inside, peak * np.exp(4 - 1 / np.where(inside, x * (1 - x), 1)), 0)
        return float(values.sum())


type Kernel = tuple[int, int, float, float, Sequence[float], float, float]


def _get_mass(values: AnyArray) -> float:
    """Return the total mass of a channel, the sum of the values of its sites."""
    return float(np.sum(np.asarray(values, dtype=float)))


class LeniaSystem(BaseSystem):
    """Lenia, a continuous automaton whose ring-kernel convolutions grow solitons.

    The solitons are gliding and lifelike. The world is a torus of sites with values in `[0, 1]`, and one step of
    `1 / T` adds the growth map of the convolution of the world with a ring kernel and clips the result,
    `A <- [A + G(K * A) / T]` in `[0, 1]`, with `G(u) = 2 exp(-(u - mu)^2 / (2 sigma^2)) - 1` and the kernel of radius
    `R`, whose concentric rings peak at `beta`. The expanded universe of Chan (2020) has several channels and several
    kernels `(source, destination, r, h, beta, mu, sigma)`, each of radius `r R` with its own growth map, which reads
    its source channel and grows its destination with the weight `h` over the sum of the weights into that destination,
    `A_j <- [A_j + sum_k (h_k / h_j) G_k(K_k * A_i) / T]`, on worlds of three or more dimensions. By default the world
    holds Orbium unicaudatus, which glides across the torus at a steady speed while its mass stays near 71. Every step
    of the system is one update, so a unit of Lenia's time takes `T` steps. The system has the values `world.A`,
    `world.B`, and `world.C` of the three channels of the sites, the last two at 0 for a world of one channel. Its
    standard observables `mass_A`, `mass_B`, and `mass_C` are the totals of the values of every channel.

    Args:
        shape:
            The number of sites along every axis of the torus, two or more axes.

        initial:
            The initial values, an array of the shape shared by every channel, or one per channel, or `None` for
            Orbium in the middle of a two-dimensional world.

        R:
            The radius of the kernels in sites.

        T:
            The number of steps per unit time, the inverse of the increment of the update.

        mu:
            The centre of the growth map of the single kernel.

        sigma:
            The width of the growth map of the single kernel.

        beta:
            The peaks of the concentric rings of the single kernel.

        channels:
            The number of channels of the world, from one to three.

        kernels:
            The kernels `(source, destination, r, h, beta, mu, sigma)` of the expanded universe, with the channels as
            indices, or `None` for the single kernel of `mu`, `sigma`, and `beta` on the first channel.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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

    Raises:
        ParameterError:
            The world has fewer than two axes or not one to three channels, Orbium does not fit a default world, the
            initial values do not have the shape, or a kernel names a channel the world does not have.

    References:
        - Chan 2019
        - Chan 2020
    """

    _topics = ('lattice', 'continuous automaton', 'convolution', 'soliton', 'artificial life', 'field')
    _observables = (
        Observable('mass_A', group='world', variable='A', kind=_get_mass),
        Observable('mass_B', group='world', variable='B', kind=_get_mass),
        Observable('mass_C', group='world', variable='C', kind=_get_mass),
    )

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        initial: npt.ArrayLike | None = None,
        R: float = 13.0,
        T: float = 10.0,
        mu: float = 0.15,
        sigma: float = 0.015,
        beta: Sequence[float] = (1.0,),
        channels: int = 1,
        kernels: Sequence[Kernel] | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.initial = initial
        self.R = R
        self.T = T
        self.mu = mu
        self.sigma = sigma
        self.beta = beta
        self.channels = channels
        self.kernels = kernels

    @staticmethod
    def _get_initial_values(shape: tuple[int, ...], channels: int, initial: npt.ArrayLike | None) -> AnyArray:
        """Return the initial values of every channel, one array of the shape per channel."""
        if initial is None:
            if len(shape) != MIN_AXES or min(shape) < ORBIUM.shape[0]:
                error_msg = f'Orbium needs a two-dimensional world of at least {ORBIUM.shape[0]} sites a side.'
                raise ParameterError(error_msg)
            values = np.zeros(shape)
            top, left = (shape[0] - ORBIUM.shape[0]) // 2, (shape[1] - ORBIUM.shape[1]) // 2
            values[top : top + ORBIUM.shape[0], left : left + ORBIUM.shape[1]] = ORBIUM
        else:
            values = np.asarray(initial, dtype=float)
        if values.shape == shape:
            return np.broadcast_to(values, (channels, *shape)).copy()
        if values.shape != (channels, *shape):
            error_msg = f'The initial values have the shape {values.shape}, but the world has {channels} of {shape}.'
            raise ParameterError(error_msg)
        return values

    def _build_system(self) -> System:
        """Return the system of the world and the updates of its channels."""
        shape = tuple(self.shape)
        if len(shape) < MIN_AXES or not 1 <= self.channels <= len(CHANNELS):
            error_msg = (
                f'Lenia needs two or more axes and one to three channels, but got {shape!r} and {self.channels!r}.'
            )
            raise ParameterError(error_msg)
        values = self._get_initial_values(shape, self.channels, self.initial)
        rings = (
            ((0, 0, 1.0, 1.0, tuple(self.beta), self.mu, self.sigma),) if self.kernels is None else tuple(self.kernels)
        )
        if any(not 0 <= index < self.channels for kernel in rings for index in kernel[:2]):
            error_msg = f'Every kernel needs a source and a destination among the {self.channels} channels.'
            raise ParameterError(error_msg)
        channels = {CHANNELS[index]: values[index].ravel() for index in range(self.channels)}
        world = LeniaSiteElement('world', **channels, space=LatticeSpace(shape))
        updates = [
            LeniaUpdateInteraction(
                f'update_{CHANNELS[index]}',
                target='world',
                channel=CHANNELS[index],
                kernels=[
                    (CHANNELS[source], radius * self.R, weight, tuple(peaks), centre, width)
                    for source, destination, radius, weight, peaks, centre, width in rings
                    if destination == index
                ],
                T=self.T,
                n_dim=len(shape),
            )
            for index in range(self.channels)
            if any(kernel[1] == index for kernel in rings)
        ]
        return System(self.label, elements=[world], interactions=updates)


SYSTEM = 'lenia'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = LeniaSystem().set_params(random_state=0).prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# A gliding soliton
# -----------------
# Orbium should keep its shape and its mass near 71 while it glides across the torus, wrapping around its edges.

world = np.asarray(trajectory.get_lattice('world.A'))
fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
for ax, step in zip(axes[:3], (0, 100, 200), strict=True):
    ax.imshow(world[step], cmap='viridis', vmin=0, vmax=1)
    ax.set_title(f'step {step}')
    ax.set_axis_off()
axes[3].plot(trajectory.times, world.sum(axis=(1, 2)))
axes[3].set_xlabel('step')
axes[3].set_ylabel('mass')
plt.show()

# %%
# The expanded universe
# ---------------------
# Several kernels and channels turn Lenia into a recurrent convolutional network. Two channels that feed each other
# through three kernels, from a random patch, should grow and decay into structures of their own.

rng = np.random.default_rng(0)
initial = np.zeros((2, 64, 64))
initial[:, 22:42, 22:42] = rng.random((2, 20, 20))
kernels = [
    (0, 0, 1.0, 1.0, (1.0,), 0.15, 0.015),
    (1, 0, 0.5, 1.0, (1.0,), 0.2, 0.03),
    (0, 1, 1.0, 1.0, (0.5, 1.0), 0.15, 0.03),
]
expanded = (
    LeniaSystem(initial=initial, channels=2, kernels=kernels).set_params(random_state=0).prepare().simulate(horizon=50)
)
fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
for ax, channel in zip(axes, 'AB', strict=True):
    ax.imshow(np.asarray(expanded.get_lattice(f'world.{channel}'))[-1], cmap='viridis', vmin=0, vmax=1)
    ax.set_title(f'channel {channel} at step 50')
    ax.set_axis_off()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. One step adds the growth map of the ring-kernel convolution
# over `T` and clips to `[0, 1]` (equation 1), Orbium glides with a steady mass near 71, two channels follow the
# weighted growths of equation 2, a world of three axes stays in `[0, 1]`, and a kernel of a missing channel is
# rejected.


def _bump(q):
    """Return the exponential bump of Lenia's kernels, zero outside the open unit interval."""
    inside = (q > 0) & (q < 1)
    return np.where(inside, np.exp(4 - 1 / np.where(inside, q * (1 - q), 1)), 0)


def _growth(world, radius, mu, sigma):
    """Return the growth map of the convolution of a world with a single-ring kernel, by fast Fourier transforms."""
    rows, columns = world.shape
    y, x = np.meshgrid(np.fft.fftfreq(rows) * rows, np.fft.fftfreq(columns) * columns, indexing='ij')
    kernel = _bump(np.hypot(x, y) / radius)
    kernel /= kernel.sum()
    potential = np.real(np.fft.ifft2(np.fft.fft2(kernel) * np.fft.fft2(world)))
    return 2 * np.exp(-((potential - mu) ** 2) / (2 * sigma**2)) - 1


def _centre(world):
    """Return the mass and the centre of mass of a world."""
    mass = world.sum()
    rows, columns = np.indices(world.shape)
    return mass, np.array([(rows * world).sum(), (columns * world).sum()]) / mass


check_system(LeniaSystem().set_params(random_state=0))

world = LeniaSystem().set_params(random_state=0).prepare().simulate(horizon=1).get_lattice('world.A')
expected = np.clip(world[0] + _growth(world[0], 13.0, 0.15, 0.015) / 10, 0, 1)
np.testing.assert_allclose(world[1], expected, atol=1e-9)

world = LeniaSystem().set_params(random_state=0).prepare().simulate(horizon=60).get_lattice('world.A')
masses, centres = zip(*(_centre(frame) for frame in world[10:]), strict=True)
assert np.ptp(masses) < 5
assert abs(np.mean(masses) - 71) <= 2
assert np.linalg.norm(centres[-1] - centres[0]) > 5

rng = np.random.default_rng(0)
initial = np.zeros((2, 32, 32))
initial[:, 10:22, 10:22] = rng.random((2, 12, 12))
kernels = [
    (0, 0, 1.0, 1.0, (1.0,), 0.15, 0.03),
    (1, 0, 0.5, 3.0, (1.0,), 0.2, 0.05),
    (0, 1, 1.0, 1.0, (1.0,), 0.1, 0.02),
]
two = LeniaSystem(shape=(32, 32), initial=initial, R=6.0, channels=2, kernels=kernels).set_params(random_state=0)
two = two.prepare().simulate(horizon=1)
first, second = two.get_lattice('world.A'), two.get_lattice('world.B')
growth_a = (_growth(initial[0], 6.0, 0.15, 0.03) + 3 * _growth(initial[1], 3.0, 0.2, 0.05)) / 4
np.testing.assert_allclose(first[1], np.clip(initial[0] + growth_a / 10, 0, 1), atol=1e-9)
growth_b = _growth(initial[0], 6.0, 0.1, 0.02)
np.testing.assert_allclose(second[1], np.clip(initial[1] + growth_b / 10, 0, 1), atol=1e-9)

rng = np.random.default_rng(1)
initial = np.zeros((10, 10, 10))
initial[3:7, 3:7, 3:7] = rng.random((4, 4, 4))
cube = LeniaSystem(shape=(10, 10, 10), initial=initial, R=3.0).set_params(random_state=0).prepare()
cube = cube.simulate(horizon=2).get_lattice('world.A')
assert cube.shape == (3, 10, 10, 10)
assert cube.min() >= 0
assert cube.max() <= 1

with expect_error(ParameterError, 'channels'):
    LeniaSystem(kernels=[(1, 0, 1.0, 1.0, (1.0,), 0.15, 0.015)]).prepare()
