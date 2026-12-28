"""
# Brusselator

Small noise around the uniform steady state grows into a pattern of spots of the activator `u`, because the inhibitor
`v` diffuses eight times faster: a Turing instability with a wavelength set by the reaction and the diffusion. In one
well-mixed reactor the same reactions settle on a limit cycle instead.
"""

# %%
# The example builds `BrusselatorSystem` on a 64 by 64 grid with `a = 1`, `b = 3`, `Du = 1`, and `Dv = 8`, and
# integrates it with RK4. Naming the `u` field as primary puts its view first, so it becomes the thumbnail.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.chemistry.kinetics import CubicAutocatalysisInteraction, get_small_noise
from shared.general.reactions import ReactionInteraction
from skcomplex.analysis import spectrum
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

BRUSSELATOR_SOLVER = RungeKuttaSolver(dt=0.01)


class BrusselatorElement(Element):
    """Reactor of the Brusselator, the concentrations `u` and `v` of its intermediates.

    The reactions `A -> U`, `B + U -> V + D`, `2U + V -> 3U`, and `U -> E` of `BrusselatorSystem` change the
    concentrations, with the buffered reactants `A` and `B` held at the supplies `a` and `b`, the rate constants of the
    feed and the conversion. On a lattice the reactor is a field of sites, and the diffusions hold `Du` and `Dv`.

    Args:
        label:
            The label of the reactor or the field.

        u:
            The initial concentration of `u`.

        v:
            The initial concentration of `v`.

        space:
            The lattice of the sites, or `None` for one well-mixed reactor.
    """

    def __init__(
        self,
        label: str,
        *,
        u: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        v: Annotated[object, RealSet.closed_open(0, oo)] = 3.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.v = v


class BrusselatorSystem(BaseSystem):
    """The Brusselator, in one well-mixed reactor or at every site of a lattice where its intermediates diffuse.

    The reactions `A -> U`, `B + U -> V + D`, `2U + V -> 3U`, and `U -> E` with the buffered reactants `A` and `B`
    give `du/dt = a - (b + 1) u + u^2 v` and `dv/dt = b u - u^2 v`, with the steady state `(a, b / a)`. In one
    reactor the concentrations oscillate on a limit cycle when `b > 1 + a**2`, and they are `reactor.u` and
    `reactor.v`. On a periodic lattice both intermediates diffuse, so small noise around the steady state grows into a
    Turing pattern when `v` diffuses fast enough, and the concentrations are `cells.u` and `cells.v`.

    Args:
        shape:
            The number of rows and columns of the periodic lattice, or `None` for one well-mixed reactor.

        a:
            The constant supply of the first reactant, the feed of `u`.

        b:
            The constant supply of the second reactant, the conversion of `u` into `v`.

        Du:
            The diffusion of `u` on the lattice.

        Dv:
            The diffusion of `v` on the lattice.

        u:
            The initial concentration of `u`, or `None` for the steady state `a` with small noise.

        v:
            The initial concentration of `v`, or `None` for the steady state `b / a`.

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
        - Prigogine and Lefever 1968
        - Datseris and Parlitz 2022
        - Gros 2015
        - Trzaska 2023
    """

    _topics = ('ode', 'field', 'reaction-diffusion', 'Turing', 'oscillation', 'limit cycle', 'autocatalysis', 'pde')

    def _get_diffusions(self) -> list[Interaction]:
        """Return the diffusions of `u` and `v` on the field `cells`, at the coefficients `Du` and `Dv`."""
        return [
            Interaction(
                'u_diffusion',
                roles={'target': 'cells'},
                constants={'Du': self.Du},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('cells.u').diff(s.get_value('time')),
                        rate=s.get_value('Du') * laplacian(s.get_value('cells.u')),
                    ),
                ],
            ),
            Interaction(
                'v_diffusion',
                roles={'target': 'cells'},
                constants={'Dv': self.Dv},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('cells.v').diff(s.get_value('time')),
                        rate=s.get_value('Dv') * laplacian(s.get_value('cells.v')),
                    ),
                ],
            ),
        ]

    def _get_reactions(self, target: str) -> list[ReactionInteraction]:
        """Return the reactions of the Brusselator in the reactor or at every site of the field, at the supplies."""
        return [
            ReactionInteraction('feed', target=target, products={'u': 1}, k=self.a),
            ReactionInteraction('conversion', target=target, reactants={'u': 1}, products={'v': 1}, k=self.b),
            CubicAutocatalysisInteraction('autocatalysis', target=target, substrate='v', autocatalyst='u'),
            ReactionInteraction('decay', target=target, reactants={'u': 1}),
        ]

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = (64, 64),
        a: float = 1.0,
        b: float = 3.0,
        Du: float = 1.0,
        Dv: float = 8.0,
        u: float | None = None,
        v: float | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BRUSSELATOR_SOLVER,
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
        self.a = a
        self.b = b
        self.Du = Du
        self.Dv = Dv
        self.u = u
        self.v = v

    def _check(self) -> None:
        """Raise an error for a lattice shape or a supply `a` the system cannot take.

        Raises:
            ValidationError:
                The shape is neither `None` nor positive sizes, or `a` is not positive, named in the message.
        """
        super()._check()
        if self.shape is not None and (
            not isinstance(self.shape, Sequence) or not all(isinstance(size, int) and size > 0 for size in self.shape)
        ):
            error_msg = f'The shape of the system {self.label!r} must be positive sizes or None, not {self.shape!r}.'
            raise ValidationError(error_msg)
        if self.a <= 0:
            error_msg = f'The supply a of the system {self.label!r} must be positive, not {self.a!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the reactor or the field near its steady state, its reactions, and its diffusions."""
        shape = () if self.shape is None else tuple(self.shape)
        space = None if self.shape is None else LatticeSpace(shape)
        target = 'reactor' if self.shape is None else 'cells'
        u = self.a + get_small_noise(shape, 0.01, self.random_state) if self.u is None else self.u
        v = self.b / self.a + np.zeros(shape) if self.v is None else self.v
        cells = BrusselatorElement(target, u=u, v=v, space=space)
        diffusions = [] if self.shape is None else self._get_diffusions()
        return System(self.label, components=[cells, *self._get_reactions(target), *diffusions])


SYSTEM = 'brusselator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='cells/u')
trajectory = BrusselatorSystem(random_state=0).prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Pattern wavelength against the linear instability
# -------------------------------------------------
# Linearized around `(a, b / a)`, a mode of wavenumber `q` grows at the largest eigenvalue of
# `[[b - 1 - Du q^2, a^2], [-b, -a^2 - Dv q^2]]`. With `b = 3` the uniform mode oscillates too, but the Turing band
# grows faster, so the structure factor of the final `u` should peak in that band, near the fastest growing mode, with
# the nonlinear spots settling at a slightly shorter wavelength.

a, b, Du, Dv = 1.0, 3.0, 1.0, 8.0
u = trajectory.get_lattice('cells.u')[-1]
factor = spectrum(u, kind='structure-factor')
q = np.linspace(0.01, 2.0, 300)
growth = [np.linalg.eigvals([[b - 1 - Du * k**2, a**2], [-b, -(a**2) - Dv * k**2]]).real.max() for k in q]
fig, (field, spectrum_axes) = plt.subplots(1, 2, figsize=(10, 4))
field.imshow(u, cmap='viridis')
field.set_title('u at the last frame')
field.set_axis_off()
spectrum_axes.plot(factor.wavenumbers, factor.power / factor.power.max(), label='structure factor of u')
spectrum_axes.plot(q, np.array(growth) / max(growth), color='black', label='linear growth rate')
spectrum_axes.axvline(q[np.argmax(growth)], color='black', linestyle='--', linewidth=0.8)
spectrum_axes.set_xlim(0, 2)
spectrum_axes.set_ylim(-0.5, 1.1)
spectrum_axes.set_xlabel('wavenumber q')
spectrum_axes.set_ylabel('normalized value')
spectrum_axes.set_title('The pattern selects the fastest growing mode')
spectrum_axes.legend()
fig.tight_layout()
plt.show()

# %%
# One limit cycle in a well-mixed reactor
# ---------------------------------------
# With `shape=None` the Brusselator runs in one well-mixed reactor. Its fixed point `(a, b / a) = (1, 3)` is unstable
# for `b > 1 + a^2`, so runs started inside and outside the cycle should all wind onto the same closed orbit.

fig, ax = plt.subplots(figsize=(6, 5))
for u0, v0 in [(1.0, 1.0), (1.0, 3.2), (0.5, 0.5), (4.0, 1.0), (3.0, 5.0)]:
    run = BrusselatorSystem(shape=None, u=u0, v=v0, random_state=0).prepare().simulate(horizon=np.arange(2001) * 0.05)
    late = run.times > 30
    ax.plot(run.get_values('reactor.u')[late], run.get_values('reactor.v')[late], color='black', linewidth=2)
    ax.plot(run.get_values('reactor.u'), run.get_values('reactor.v'), linewidth=0.8, alpha=0.7)
    ax.plot(u0, v0, 'o', color='gray', markersize=4)
ax.plot(1.0, 3.0, 'x', color='red', markersize=10, label='unstable fixed point')
ax.set_xlabel('u')
ax.set_ylabel('v')
ax.set_title('All initial states converge to the limit cycle')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, rests below its Hopf bifurcation in one reactor and
# oscillates above it, stays bounded on a lattice, rejects a bad shape or supply, and holds its supplies on the
# reactions.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(BrusselatorSystem(random_state=0))

resting = (
    BrusselatorSystem(shape=None, b=1.5, u=1.0, v=1.0, random_state=0).prepare().simulate(horizon=_horizon(60, 0.5))
)
assert np.allclose([resting.get_values('reactor.u')[-1], resting.get_values('reactor.v')[-1]], [1.0, 1.5], atol=1e-3)
oscillating = BrusselatorSystem(shape=None, u=1.0, v=1.0, random_state=0).prepare().simulate(horizon=_horizon(60, 0.1))
assert np.ptp(oscillating.get_values('reactor.u')[oscillating.times > 30.0]) > 1.0

for name, value in [('shape', (8, -1)), ('a', 0.0)]:
    with expect_error(ValidationError, f"{name} of the system 'brusselator'"):
        BrusselatorSystem(label='brusselator', **{name: value}).prepare()

bounded = BrusselatorSystem(shape=(32, 32), random_state=0).prepare().simulate(horizon=np.arange(21.0)).states[-1]
assert np.all(np.isfinite(bounded))
assert bounded.max() < 20

brusselator = BrusselatorSystem(shape=(8, 8), a=1.5, b=2.5, Dv=6.0, random_state=0).prepare().system_
params = brusselator.get_params()
assert (params['feed__k'], params['conversion__k'], params['v_diffusion__Dv']) == (1.5, 2.5, 6.0)
assert 'cells__b' not in params
reactor = BrusselatorSystem(shape=None, u=1.0, v=1.0, random_state=0).prepare().system_
stopped = reactor.set_params(feed__k=0.0, conversion__k=0.0).prepare().simulate(horizon=_horizon(50, 50))
assert stopped.get_values('reactor.u')[-1] < stopped.get_values('reactor.u')[0]
