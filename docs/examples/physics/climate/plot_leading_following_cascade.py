"""
# Leading-following tipping cascade

A leading tipping element is pushed through its fold by a slowly rising control, and its state forces a following
element. A strong enough coupling makes the follower tip too, a domino cascade, and a follower near a Hopf bifurcation
starts to oscillate instead.
"""

# %%
# The control of the leader rises from -1 to 1 at the rate 0.004, past the fold at `2 / (3 √3)`. The default blueprint
# shows the leader and the fold follower, coupled with the strength 0.4.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system, expect_error
from shared.physics.tipping_types import (
    NONNEGATIVE,
    SDE_SOLVER,
    RampedFoldElement,
    RampedFoldInteraction,
    RampedStochasticFoldSystem,
)
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

FOLLOWERS = ('fold', 'hopf')


class FoldFollowerElement(Element):
    """Follower of a cascade in the normal form of a fold, its state `y`.

    Args:
        label:
            The label of the follower.

        y:
            The initial state.
    """

    def __init__(self, label: str, *, y: float = -1.0) -> None:
        super().__init__(label)
        self.y = y


class FoldFollowerInteraction(Interaction):
    """Stochastic fold `dy = (-y³ + y + c + coupling x) dt + sigma dW` of a follower forced by a leader.

    The fold has a lower and an upper stable branch while `|c + coupling x| < 2 / (3 √3)`, and the state `x` of the
    leader shifts its control.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the follower.

        leader:
            The path of the leader.

        c:
            The control of the fold, without the coupling.

        coupling:
            The strength of the linear forcing by the leader.

        sigma:
            The amplitude of the noise.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        leader: Role,
        c: float = 0.0,
        coupling: float = 0.4,
        sigma: Annotated[float, NONNEGATIVE] = 0.02,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.leader = leader
        self.c = c
        self.coupling = coupling
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forced fold of the follower and its noise.

        Args:
            context:
                The namespace of the follower and the leader, the time `t`, and the constants.
        """
        super()._prepare(context)
        y = context.get_value(f'{self.target}.y')
        rate = (
            -(y**3) + y + context.get_value('c') + context.get_value('coupling') * context.get_value(f'{self.leader}.x')
        )
        self.laws_ = [
            DynamicLaw(target=y.diff(context.get_value('time')), rate=rate),
            DynamicLaw(target=y, noise=context.get_value('sigma')),
        ]


class HopfFollowerElement(Element):
    """Follower of a cascade in the Hopf normal form, whose complex amplitude is `y + i z`.

    Args:
        label:
            The label of the follower.

        y:
            The initial real part of the amplitude.

        z:
            The initial imaginary part of the amplitude.
    """

    def __init__(self, label: str, *, y: float = 0.1, z: float = 0.0) -> None:
        super().__init__(label)
        self.y = y
        self.z = z


class HopfFollowerInteraction(Interaction):
    """Stochastic Hopf normal form of a follower whose distance from the bifurcation a leader shifts.

    The complex amplitude `w = y + i z` follows `dw = ((mu + coupling x + i omega) w - |w|² w) dt + sigma dW`, where `x`
    is the state of the leader. For `mu + coupling x < 0` it decays to a focus at the origin, and for `mu + coupling x >
    0` it settles on a limit cycle of radius `sqrt(mu + coupling x)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the follower.

        leader:
            The path of the leader.

        mu:
            The distance from the Hopf bifurcation, without the coupling.

        omega:
            The frequency of the oscillation.

        coupling:
            The strength of the linear forcing by the leader.

        sigma:
            The amplitude of the noise.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        leader: Role,
        mu: float = 0.0,
        omega: float = 1.0,
        coupling: float = 0.4,
        sigma: Annotated[float, NONNEGATIVE] = 0.02,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.leader = leader
        self.mu = mu
        self.omega = omega
        self.coupling = coupling
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forced Hopf normal form of the follower and its noise.

        Args:
            context:
                The namespace of the follower and the leader, the time `t`, and the constants.
        """
        super()._prepare(context)
        y, z, t = (
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
            context.get_value('time'),
        )
        radius = y**2 + z**2
        forcing = context.get_value('coupling') * context.get_value(f'{self.leader}.x')
        self.laws_ = [
            DynamicLaw(
                target=y.diff(t),
                rate=context.get_value('mu') * y - context.get_value('omega') * z - radius * y + forcing * y,
            ),
            DynamicLaw(
                target=z.diff(t),
                rate=context.get_value('omega') * y + context.get_value('mu') * z - radius * z + forcing * z,
            ),
            DynamicLaw(target=y, noise=context.get_value('sigma')),
            DynamicLaw(target=z, noise=context.get_value('sigma')),
        ]


class LeadingFollowingCascadeSystem(BaseSystem):
    """A cascade of two tipping elements.

    A leading fold is driven by a ramp and a follower is forced by the leader.

    The leading element follows `dx = (-x³ + x + phi(t)) dt + sigma dW`, whose control rises as `phi = phi0 + rate t`
    until `phi1`, and it tips from its lower to its upper branch when `phi` passes `2 / (3 √3)`. The following element
    is forced linearly by the state of the leader, Eq. 10 of Fang et al. after Dekker et al. A fold follower obeys `dy =
    (-y³ + y + c + coupling x) dt + sigma dW`, and it tips too, a domino cascade, when the tipped leader moves its
    control `c + coupling x` past `2 / (3 √3)`. A Hopf follower obeys `dw = ((mu + coupling x + i omega) w - |w|² w) dt
    + sigma dW`, and the tipped leader can carry it through its Hopf bifurcation onto an oscillation of radius `sqrt(mu
    + coupling x)`. The follower can show rising variance and autocorrelation before the leader tips even when it stays
    far from its own tipping point. The system has the leader `leader.x` and the follower `follower.y`, and also
    `follower.z` for the Hopf follower.

    Args:
        follower:
            The normal form of the following element, `'fold'` or `'hopf'`.

        coupling:
            The strength of the linear forcing of the follower by the leader.

        rate:
            The rate at which the control of the leader rises.

        sigma:
            The amplitude of the noise of both elements.

        phi0:
            The initial control of the leader.

        phi1:
            The final control of the leader.

        c:
            The control of a fold follower, without the coupling.

        mu:
            The distance of a Hopf follower from its bifurcation, without the coupling.

        omega:
            The frequency of a Hopf follower.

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
        ValidationError:
            The follower is neither `'fold'` nor `'hopf'`.

    References:
        - Dekker, von der Heydt, and Dijkstra 2018
        - Fang, Wang, Kurths, and Fan 2025
    """

    _topics = ('tipping points', 'cascades', 'fold', 'hopf bifurcation', 'ramp', 'sde')

    def __init__(
        self,
        *,
        follower: str = 'fold',
        coupling: float = 0.4,
        rate: float = 0.004,
        sigma: float = 0.02,
        phi0: float = -1.0,
        phi1: float = 1.0,
        c: float = 0.0,
        mu: float = 0.0,
        omega: float = 1.0,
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
        self.follower = follower
        self.coupling = coupling
        self.rate = rate
        self.sigma = sigma
        self.phi0 = phi0
        self.phi1 = phi1
        self.c = c
        self.mu = mu
        self.omega = omega

    def _check(self) -> None:
        """Raise an error for a model constant the system cannot take.

        Raises:
            ValidationError:
                The follower is neither `'fold'` nor `'hopf'`.
        """
        super()._check()
        if self.follower not in FOLLOWERS:
            error_msg = f'The follower of {self._get_owner()} is {self.follower!r}. Use one of {", ".join(FOLLOWERS)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the ramped leader and its forced follower."""
        start = RampedStochasticFoldSystem._lower_branch(-1.0, 1.0, self.phi0)
        leader = RampedFoldElement('leader', x=start)
        ramped = RampedFoldInteraction(
            'leader_fold',
            target='leader',
            sigma=self.sigma,
            phi0=self.phi0,
            phi1=self.phi1,
            rate=self.rate,
        )
        follows: Element
        forcing: Interaction
        if self.follower == 'fold':
            follows = FoldFollowerElement(
                'follower',
                y=RampedStochasticFoldSystem._lower_branch(-1.0, 1.0, self.c + self.coupling * start),
            )
            forcing = FoldFollowerInteraction(
                'forcing',
                target='follower',
                leader='leader',
                c=self.c,
                coupling=self.coupling,
                sigma=self.sigma,
            )
        else:
            follows = HopfFollowerElement('follower')
            forcing = HopfFollowerInteraction(
                'forcing',
                target='follower',
                leader='leader',
                mu=self.mu,
                omega=self.omega,
                coupling=self.coupling,
                sigma=self.sigma,
            )
        return System(
            self.label,
            components=[leader, follows, ramped, forcing],
        )


SYSTEM = 'leading_following_cascade'

system = LeadingFollowingCascadeSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
system.prepare().simulate(observers=[observer], horizon=500)

# %%
# Domino cascade or not
# ---------------------
# The follower tips only when the tipped leader shifts its control past its own fold, for a coupling above about
# 0.29. A Hopf follower should instead leave its focus and settle on a cycle once the leader has tipped.

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for coupling in (0.2, 0.4):
    trajectory = LeadingFollowingCascadeSystem(coupling=coupling, random_state=0).prepare().simulate(horizon=500)
    times = np.asarray(trajectory.times)
    axes[0].plot(times, np.ravel(trajectory.get_values('follower.y')), label=f'follower, coupling = {coupling}')
axes[0].plot(times, np.ravel(trajectory.get_values('leader.x')), '--', color='black', label='leader')
axes[0].set_xlabel('time')
axes[0].set_title('Fold follower')
axes[0].legend()
trajectory = LeadingFollowingCascadeSystem(follower='hopf', random_state=0).prepare().simulate(horizon=500)
axes[1].plot(np.asarray(trajectory.times), np.ravel(trajectory.get_values('follower.y')), label='Hopf follower')
axes[1].plot(
    np.asarray(trajectory.times),
    np.ravel(trajectory.get_values('leader.x')),
    '--',
    color='black',
    label='leader',
)
axes[1].set_xlabel('time')
axes[1].set_title('Hopf follower')
axes[1].legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, a fold follower tips only when the tipped leader pushes
# it past its fold, and a Hopf follower oscillates after the leader tips.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _final(system):
    """Return the trajectory of a cascade run with a fixed seed to time 500."""
    return system.set_params(random_state=0).prepare().simulate(horizon=_horizon(500, 0.5))


check_system(LeadingFollowingCascadeSystem(random_state=0))
for coupling, tips in [(0.4, True), (0.2, False)]:
    cascade = _final(LeadingFollowingCascadeSystem(coupling=coupling))
    leader, follower = (np.ravel(cascade.get_values(name)) for name in ('leader.x', 'follower.y'))
    assert leader[0] < -1
    assert leader[-1] > 1
    assert (coupling * 1.32 > 2 / (3 * math.sqrt(3))) == tips
    assert (follower[-1] > 0) == tips
hopf = _final(LeadingFollowingCascadeSystem(follower='hopf'))
leader, y, z = (np.ravel(hopf.get_values(name)) for name in ('leader.x', 'follower.y', 'follower.z'))
radius = np.hypot(y, z)
assert radius[np.asarray(hopf.times) < 50].max() < 0.15
assert abs(radius[-50:].mean() - math.sqrt(0.4 * leader[-50:].mean())) <= 0.03
assert LeadingFollowingCascadeSystem(phi0=0.2, phi1=0.2).prepare().system_.components[2].phi1 == 0.2
with expect_error(ValidationError, 'The follower of'):
    LeadingFollowingCascadeSystem(follower='saddle').prepare()
