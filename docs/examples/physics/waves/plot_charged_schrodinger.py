"""
# Charged Schrödinger equation

A charged wave packet at rest feels an electric field through the vector potential in its covariant derivative,
`d_x - i q A_x`. While the field is on, the packet accelerates uniformly, and once it is off, the packet keeps the
momentum it gained and moves at constant speed. The space-time image shows the real part of the wave function, one row
per saved step with the earliest at the top: the packet bends to the right along a parabola for the two time units of
the field and then runs along a straight line, while its real part alternates in sign as its phase turns.
"""

# %%
# The example builds `ChargedSchrodingerSystem`: a Gaussian packet of width 2 at rest at the centre of a periodic line
# of length 80, with `D = 1/2` and charge `q = 1`, in the electric field `E = 1` switched on from `t = 0` to `t = 2`.
# The observer saves every frame of 0.1 time units with the default blueprint.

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
from skcomplex.components.laws.utils import gradient, laplacian, ramp
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ChargedWaveFunctionElement(Element):
    """Sites of the wave function `psi = u + i w` of a charge, held as its real part `u` and its imaginary part `w`.

    Args:
        label:
            The label of the wave function.

        u:
            The initial real part, one value per site or one for all.

        w:
            The initial imaginary part, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, w: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.w = w


class MinimalCouplingInteraction(Interaction):
    """The Schrödinger equation of a charge `q` minimally coupled to a uniform electromagnetic potential.

    The wave function `psi = u + i w` of the target follows `(d_t - i q A_t) psi = i D (d_x - i q A_x)^2 psi`. The
    vector potential `A_x(t) = A_x - E min(t, duration)` holds a uniform electric field `E` from time 0 to `duration`,
    and the scalar potential `A_t` is constant. Expanded, the equation is
    `psi_t = i D psi_xx + 2 D q A_x psi_x + i (q A_t - D q^2 A_x^2) psi`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the wave function, with the real part `u` and the imaginary part `w`.

        D:
            The coefficient of the Laplacian, `ħ / (2 m)`.

        q:
            The electric charge.

        A_x:
            The vector potential at time 0.

        A_t:
            The scalar potential.

        E:
            The electric field.

        duration:
            The time the electric field is on.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D: Annotated[float, RealSet.open(0, oo)] = 0.5,
        q: float = 1.0,
        A_x: float = 0.0,
        A_t: float = 0.0,
        E: float = 0.0,
        duration: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D
        self.q = q
        self.A_x = A_x
        self.A_t = A_t
        self.E = E
        self.duration = duration

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the minimally coupled Schrödinger equation of the real and imaginary parts of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        u, w = s.get_value(f'{self.target}.u'), s.get_value(f'{self.target}.w')
        potential = s.get_value('A_x') - s.get_value('E') * ramp(t, 0, s.get_value('duration'), s.get_value('duration'))
        drift = 2 * s.get_value('D') * s.get_value('q') * potential
        phase = s.get_value('q') * s.get_value('A_t') - s.get_value('D') * s.get_value('q') ** 2 * potential**2
        self.laws_ = [
            DynamicLaw(target=u.diff(t), rate=-s.get_value('D') * laplacian(w) + drift * gradient(u, 1)[0] - phase * w),
            DynamicLaw(target=w.diff(t), rate=s.get_value('D') * laplacian(u) + drift * gradient(w, 1)[0] + phase * u),
        ]


class ChargedSchrodingerSystem(BaseSystem):
    """A Gaussian wave packet of a charge in a prescribed electromagnetic potential.

    The system follows Schwichtenberg 4.3.

    The wave function follows the Schrödinger equation with the covariant derivatives `d - i q A`, `(d_t - i q A_t) psi
    = i D (d_x - i q A_x)^2 psi`, on a periodic line with spectral derivatives. A mode of wave number `k` turns at the
    frequency `D (k - q A_x)^2 - q A_t`, so the packet moves at the group velocity `2 D (k - q A_x)`. A constant `A_x`
    is a pure gauge that only shifts the canonical momentum, while the electric field `E` switched on for `duration`
    changes `A_x` and accelerates the packet at the rate `2 D q E`. The system has the real part `packet.u` and the
    imaginary part `packet.w` of the wave function.

    Args:
        n_sites:
            The number of sites of the periodic lattice.

        length:
            The length of the periodic line, centered on 0.

        D:
            The coefficient of the Laplacian, `ħ / (2 m)`.

        q:
            The electric charge.

        momentum:
            The mean wave number `k` of the packet.

        width:
            The width of the packet.

        A_x:
            The vector potential at time 0.

        A_t:
            The scalar potential.

        E:
            The electric field.

        duration:
            The time the electric field is on.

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
        - Schwichtenberg 2020
    """

    _topics = ('quantum', 'gauge field', 'electromagnetism', 'wave packet', 'spectral', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 256,
        length: float = 80.0,
        D: float = 0.5,
        q: float = 1.0,
        momentum: float = 0.0,
        width: float = 2.0,
        A_x: float = 0.0,
        A_t: float = 0.0,
        E: float = 1.0,
        duration: float = 2.0,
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
        self.n_sites = n_sites
        self.length = length
        self.D = D
        self.q = q
        self.momentum = momentum
        self.width = width
        self.A_x = A_x
        self.A_t = A_t
        self.E = E
        self.duration = duration

    def _build_system(self) -> System:
        """Return the system of a Gaussian wave packet of a charge in the electromagnetic potential."""
        spacing = self.length / self.n_sites
        positions = spacing * np.arange(self.n_sites) - self.length / 2
        envelope = np.exp(-(positions**2) / (4 * self.width**2)) / (2 * np.pi * self.width**2) ** 0.25
        psi = envelope * np.exp(1j * self.momentum * positions)
        space = LatticeSpace(self.n_sites, spacing=spacing, discretization='spectral')
        packet = ChargedWaveFunctionElement('packet', u=psi.real, w=psi.imag, space=space)
        coupling = MinimalCouplingInteraction(
            'coupling',
            target='packet',
            D=self.D,
            q=self.q,
            A_x=self.A_x,
            A_t=self.A_t,
            E=self.E,
            duration=self.duration,
        )
        return System(self.label, components=[packet, coupling])


SYSTEM = 'charged_schrodinger'

system = ChargedSchrodingerSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(81) * 0.1, observers=[observer])

# %%
# Acceleration by the field, not by a gauge
# -----------------------------------------
# A mode of wave number `k` moves at the group velocity `2 D (k - q A_x)`, so the field, which makes
# `A_x = -E t`, accelerates the centre of `|psi|^2` at `2 D q E`: it should follow `D q E t^2` up to `t = 2` and then a
# line of slope `2 D q E t_E = 2`. A constant `A_x` alone is a pure gauge: a packet of momentum `k = q A_x` should stay
# at rest, since only the kinetic momentum `k - q A_x` moves it. The norm `sum |psi|^2` is conserved in both runs.

positions = 80 / 256 * np.arange(256) - 40
times = trajectory.times
density = trajectory.get_values('packet.u') ** 2 + trajectory.get_values('packet.w') ** 2
centres = density @ positions / density.sum(axis=1)
expected = np.where(times < 2.0, 0.5 * times**2, 2.0 + 2.0 * (times - 2.0))
gauge = ChargedSchrodingerSystem(E=0.0, A_x=1.0, momentum=1.0).prepare().simulate(horizon=np.arange(81) * 0.1)
gauge_density = gauge.get_values('packet.u') ** 2 + gauge.get_values('packet.w') ** 2

fig, (motion, norm) = plt.subplots(1, 2, figsize=(10, 4))
motion.plot(times, centres, label='field E = 1 for t < 2')
motion.plot(times, expected, 'k--', label='D q E t^2, then constant speed')
motion.plot(gauge.times, gauge_density @ positions / gauge_density.sum(axis=1), label='pure gauge A_x = k / q')
motion.set_xlabel('time')
motion.set_ylabel('centre of |psi|^2')
motion.set_title('The field accelerates the packet, the gauge does not')
motion.legend()
norm.plot(times, density.sum(axis=1) / density[0].sum() - 1, label='field')
norm.plot(gauge.times, gauge_density.sum(axis=1) / gauge_density[0].sum() - 1, label='pure gauge')
norm.set_xlabel('time')
norm.set_ylabel('relative change of the norm')
norm.set_title('The norm is conserved')
norm.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a field pulse accelerates the packet at `2 D q E`
# while a pure gauge leaves it in place.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(ChargedSchrodingerSystem())


def _packet_centres(**potential):
    """Return the times and the centres of the charged packet over a run."""
    run = ChargedSchrodingerSystem(n_sites=256, **potential).prepare().simulate(horizon=_horizon(6, 0.5))
    density = run.get_values('packet.u') ** 2 + run.get_values('packet.w') ** 2
    positions = 80 / 256 * np.arange(256) - 40
    return run.times, density @ positions / density.sum(axis=1)


times, centres = _packet_centres(E=1.0, duration=2.0)
expected = np.where(times < 2.0, 0.5 * times**2, 2.0 + 2.0 * (times - 2.0))
np.testing.assert_allclose(centres, expected, atol=1e-3)
_, centres = _packet_centres(E=0.0, A_x=1.0, momentum=1.0)
np.testing.assert_allclose(centres, 0.0, atol=1e-6)
