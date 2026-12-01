"""Kuramoto systems.

The module covers phase oscillators coupled all to all, in populations, on rings, delayed, and as a mean field.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, cos, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import neighbors, reduction
from ....core.components.spaces import BaseNeighborhood, ContinuousSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Role, check_random_state
from ..common.oscillators import (
    PhaseOscillatorElement,
    PhaseRotationInteraction,
    SitedOscillatorElement,
    StuartLandauInteraction,
    order_parameter,
)

REDUCTIONS = ('sum', 'mean')


class KuramotoCouplingInteraction(Interaction):
    """Kuramoto coupling `theta_i' += K sum_j sin(theta_j - theta_i - alpha)` of the phases of a group.

    The sum, or the mean, runs over every other member of the group, or over the members within a neighbourhood such as
    `Neighborhood('radius', {'radius': r})`. With `include_self` it also runs over `j = i`, whose term `-K sin(alpha)`
    slows every phase. Over the whole group, the coupling reads the group sums of `sin theta` and `cos theta` once, so
    it costs time linear in the size of the group, as for fireflies that all see each other or the generators of one
    grid.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of oscillators.

        K:
            The coupling strength of one pair.

        alpha:
            The phase lag.

        reduce:
            `'sum'` or `'mean'`.

        include_self:
            Whether the sum also runs over the member itself.

        neighborhood:
            The neighbourhood of every member, or `None` for the whole group.

    Raises:
        ValidationError:
            The reduction is neither `'sum'` nor `'mean'`.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.common.oscillators import PhaseOscillatorElement
        >>> from skcomplex.systems.physics.synchronization import KuramotoCouplingInteraction
        >>> phases = PhaseOscillatorElement('phases', theta=[0.0, 1.0, 2.0, 3.0], n_members=4)
        >>> coupling = KuramotoCouplingInteraction('coupling', target='phases', K=2.0, reduce='mean')
        >>> system = System(elements=[phases], interactions=[coupling]).prepare()
        >>> theta = system.simulate(until=20.0, dt=1.0).get_values('phases.theta')
        >>> round(float(np.ptp(theta[-1])), 6)
        0.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: float = 1.0,
        alpha: float = 0.0,
        reduce: str = 'sum',
        include_self: bool = False,
        neighborhood: BaseNeighborhood | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.alpha = alpha
        self.reduce = reduce
        self.include_self = include_self
        self.neighborhood = neighborhood

    def _get_group_sum(self, context: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the sum of the sines over the whole group and the number of terms, from the group sums."""
        theta = context.target.theta
        shifted = theta + context.alpha
        sines, cosines = reduction(sin(theta)), reduction(cos(theta))
        summed = sines * cos(shifted) - cosines * sin(shifted)
        if self.include_self:
            return summed, reduction(1, kind='count')
        return summed + sin(context.alpha), reduction(1, kind='count') - 1

    def _get_neighbour_sum(self, context: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the sum of the sines over the neighbourhood and the number of terms."""
        theta, other = context.target.theta, context.target.other.theta
        summed = neighbors(sin(other - theta - context.alpha), neighborhood=self.neighborhood)
        terms = neighbors(SR(1), neighborhood=self.neighborhood)
        if self.include_self:
            return summed - sin(context.alpha), terms + 1
        return summed, terms

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The reduction is neither `'sum'` nor `'mean'`.
        """
        super()._check()
        if self.reduce not in REDUCTIONS:
            error_msg = f'Unknown reduction {self.reduce!r}. Use one of {", ".join(REDUCTIONS)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases from the lagged sines of the other phases.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        get_sum = self._get_group_sum if self.neighborhood is None else self._get_neighbour_sum
        summed, terms = get_sum(context)
        rate = context.K * summed if self.reduce == 'sum' else context.K * summed / terms
        self.laws_ = [RateLaw(context.target.theta.diff(context.t), rate)]


class DelayedCouplingInteraction(Interaction):
    """Delayed sine coupling of one phase oscillator to another.

    The coupling is `theta_t' += K sin(theta_s(t - tau) - theta_t)`.

    The target reads the phase of the source as it was a delay `tau` earlier, as a signal that travels along a nerve
    or a cable.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        source:
            The path of the oscillator whose delayed phase the coupling reads.

        target:
            The path of the oscillator whose phase the coupling turns.

        K:
            The coupling strength.

        tau:
            The delay.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import DelayedCouplingInteraction
        >>> DelayedCouplingInteraction('coupling', source='a', target='b', tau=2.0).tau
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        K: float = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.K = K
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `K sin(theta_s(t - tau) - theta_t)` of the phase of the target.

        Args:
            context:
                The namespace of the source, the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta, t = context.target.theta, context.t
        delayed = context.source.theta(t=t - context.tau)
        self.laws_ = [RateLaw(theta.diff(t), context.K * sin(delayed - theta))]


class DelayedKuramotoSystem(BaseSystem):
    """Kuramoto phase oscillators coupled all to all through delayed signals.

    The signals arrive after a delay.

    Oscillator `i` follows `theta_i' = omega_i + (K / N) sum_j sin(theta_j(t - tau) - theta_i)`, with natural
    frequencies spread evenly around 1 and initial phases spread around the circle. The system has the phases
    `oscillator_<i>.theta`.

    Args:
        n_oscillators:
            The number of oscillators.

        K:
            The coupling strength.

        tau:
            The delay of the coupling.

        spread:
            The width of the interval of natural frequencies around 1.

        random_state:
            The seed or the generator of the initial phases.

        label:
            The label of the system, which names it when it is nested in another one.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Yeung and Strogatz 1999
        - Kuramoto 1984

    Examples:
        >>> from skcomplex.systems.physics.synchronization import DelayedKuramotoSystem
        >>> len(DelayedKuramotoSystem(n_oscillators=3).prepare().system_.interactions)
        9
    """

    _topics = ('synchronization', 'delay', 'oscillators')
    until = 50.0
    dt = 0.1

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        n_oscillators: int = 5,
        *,
        K: float = 2.0,
        tau: float = 1.0,
        spread: float = 0.2,
        random_state: int | np.random.Generator | None = 0,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label, solver=solver, backend=backend)
        self.n_oscillators = n_oscillators
        self.K = K
        self.tau = tau
        self.spread = spread
        self.random_state = random_state

    def _prepare(self, context: None = None) -> None:
        """Set the system of Kuramoto phase oscillators coupled all to all through delayed signals.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        offset = check_random_state(self.random_state).random()
        phases = [2 * math.pi * ((offset + index / self.n_oscillators) % 1.0) for index in range(self.n_oscillators)]
        omegas = [
            1.0 + self.spread * (index / max(self.n_oscillators - 1, 1) - 0.5) for index in range(self.n_oscillators)
        ]
        elements = [
            Element(f'oscillator_{index}', values={'theta': phases[index], 'omega': omegas[index]})
            for index in range(self.n_oscillators)
        ]
        interactions: list[Interaction] = [
            PhaseRotationInteraction(f'rotation_{index}', target=f'oscillator_{index}')
            for index in range(self.n_oscillators)
        ]
        interactions += [
            DelayedCouplingInteraction(
                f'coupling_{source}_{target}',
                source=f'oscillator_{source}',
                target=f'oscillator_{target}',
                K=self.K / self.n_oscillators,
                tau=self.tau,
            )
            for source in range(self.n_oscillators)
            for target in range(self.n_oscillators)
            if source != target
        ]
        self.system_ = System(self.label, elements=elements, interactions=interactions)


class KuramotoSystem(BaseSystem):
    """Kuramoto oscillators coupled all to all.

    The oscillators follow `theta_i' = omega_i + (K / N) sum_j sin(theta_j - theta_i)`.

    Every oscillator reads the group means of `cos theta` and `sin theta`, so the coupling costs time linear in the
    number of oscillators. The natural frequencies are drawn from a normal distribution of width `sigma`, and the phases
    uniformly from the circle. Above the critical coupling `K_c = 2 sigma sqrt(2 / pi)` a synchronized cluster forms,
    and the order parameter `r`, the modulus of the mean of `exp(i theta)`, grows from about `1 / sqrt(N)` towards 1.
    The system has the phases `oscillators.theta` and the order parameter `order`.

    Args:
        n_oscillators:
            The number of oscillators.

        K:
            The coupling strength.

        sigma:
            The standard deviation of the natural frequencies.

        random_state:
            The seed or the generator of the natural frequencies and the initial phases.

        label:
            The label of the system, which names it when it is nested in another one.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Kuramoto 1984
        - Datseris and Parlitz 2022
        - Gros 2015
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.physics.synchronization import KuramotoSystem
        >>> system = KuramotoSystem(10).prepare().system_
        >>> system.elements[0].n_members, system.space
        (10, None)
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'mean field')
    until = 50.0
    dt = 0.5
    observables = tuple(order_parameter('order', 'oscillators'))

    @staticmethod
    def _spread_phases(size: int, random_state: int | np.random.Generator | None) -> list[float]:
        """Return phases drawn uniformly from the circle with a random state."""
        return [float(phase) for phase in check_random_state(random_state).uniform(0, 2 * math.pi, size)]

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        n_oscillators: int = 50,
        *,
        K: float = 4.0,
        sigma: float = 1.0,
        random_state: int | np.random.Generator | None = 0,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label, solver=solver, backend=backend)
        self.n_oscillators = n_oscillators
        self.K = K
        self.sigma = sigma
        self.random_state = random_state

    def _prepare(self, context: None = None) -> None:
        """Set the system of Kuramoto oscillators coupled all to all.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        oscillators = PhaseOscillatorElement(
            'oscillators',
            theta=KuramotoSystem._spread_phases(self.n_oscillators, self.random_state),
            omega=rng.normal(0.0, self.sigma, self.n_oscillators),
            n_members=self.n_oscillators,
        )
        interactions = [
            PhaseRotationInteraction('rotation', target='oscillators'),
            KuramotoCouplingInteraction('coupling', target='oscillators', K=self.K, reduce='mean', include_self=True),
        ]
        self.system_ = System(self.label, elements=[oscillators], interactions=interactions)


class PopulationCouplingInteraction(Interaction):
    """Kuramoto-Sakaguchi coupling of a population to the mean of a population of one size.

    Oscillator `i` of the target turns as `theta_i' += (K / N) sum_j sin(theta_j - theta_i - alpha)`, a sum over every
    member `j` of the source, the oscillator itself included when the source is the target. The coupling reads the
    sums of `sin theta` and `cos theta` of the source once, so it costs time linear in the size of the populations, as
    for two groups of fireflies or two hemispheres of a brain.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the population whose phases the coupling turns.

        source:
            The path of the population whose phases the coupling reads, of the size of the target.

        K:
            The coupling strength.

        alpha:
            The phase lag.

    Examples:
        >>> from skcomplex.systems.physics.synchronization import PopulationCouplingInteraction
        >>> PopulationCouplingInteraction('coupling', target='first', source='second', alpha=1.5).alpha
        1.5
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, source: Role, K: float = 1.0, alpha: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.K = K
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phases of the target from the sums of the source.

        Args:
            context:
                The namespace of the target, the source, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta, phases = context.target.theta, context.source.theta
        shifted = theta + context.alpha
        sines, cosines = reduction(sin(phases)), reduction(cos(phases))
        rate = context.K * (sines * cos(shifted) - cosines * sin(shifted)) / reduction(1, kind='count')
        self.laws_ = [RateLaw(theta.diff(context.t), rate)]


class KuramotoSakaguchiChimeraSystem(BaseSystem):
    """Two populations of identical phase oscillators with phase lag.

    One population synchronizes and one drifts.

    Oscillator `i` of population `p` follows `theta_i' = sum_q (K_pq / N) sum_j sin(theta_j - theta_i - alpha)`, with
    the stronger coupling `mu = (1 + A) / 2` inside a population, the weaker `nu = (1 - A) / 2` between them, and the
    lag `alpha = pi / 2 - beta`. Every population reads the means of `cos theta` and `sin theta` of both populations.
    The first population starts nearly synchronized and the second spread over the circle. The populations settle in a
    chimera, where one is fully synchronized and the other keeps drifting with a partial order parameter, which breathes
    for `A = 0.2`. Which population ends up coherent depends on the initial phases. The system has the phases
    `first.theta` and `second.theta` and the order parameters `first_order` and `second_order`.

    Args:
        n_oscillators:
            The number of oscillators of every population.

        A:
            The disparity of the couplings inside and between the populations.

        beta:
            The distance of the phase lag from `pi / 2`.

        spread:
            The width of the initial phases of the first population.

        random_state:
            The seed or the generator of the initial phases.

        label:
            The label of the system, which names it when it is nested in another one.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Abrams et al. 2008
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.physics.synchronization import KuramotoSakaguchiChimeraSystem
        >>> len(KuramotoSakaguchiChimeraSystem(4).prepare().system_.interactions)
        4
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'chimera')
    until = 100.0
    dt = 1.0
    observables = (
        *order_parameter('first_order', 'first'),
        *order_parameter('second_order', 'second'),
    )

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        n_oscillators: int = 32,
        *,
        A: float = 0.2,
        beta: float = 0.1,
        spread: float = 0.1,
        random_state: int | np.random.Generator | None = 0,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label, solver=solver, backend=backend)
        self.n_oscillators = n_oscillators
        self.A = A
        self.beta = beta
        self.spread = spread
        self.random_state = random_state

    def _prepare(self, context: None = None) -> None:
        """Set the system of two populations of identical phase oscillators with phase lag.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        rng = check_random_state(self.random_state)
        alpha, mu, nu = math.pi / 2 - self.beta, (1 + self.A) / 2, (1 - self.A) / 2
        first = rng.normal(0.0, self.spread, self.n_oscillators)
        second = KuramotoSystem._spread_phases(self.n_oscillators, rng)
        populations = [
            Element('first', values={'theta': first}, n_members=self.n_oscillators),
            Element('second', values={'theta': second}, n_members=self.n_oscillators),
        ]
        interactions = [
            PopulationCouplingInteraction(
                f'{target}_from_{source}',
                target=target,
                source=source,
                K=mu if target == source else nu,
                alpha=alpha,
            )
            for target in ('first', 'second')
            for source in ('first', 'second')
        ]
        self.system_ = System(self.label, elements=populations, interactions=interactions)


class RingSitedOscillatorElement(SitedOscillatorElement):
    """Phase oscillator with a place, drawn on the phase ring at its place."""

    _visual = ('phase_ring', {'phase': 'theta', 'position': 'x'})


class NonlocalRingChimeraSystem(BaseSystem):
    """Identical phase oscillators on a ring.

    Each oscillator is coupled to its `R` nearest neighbours on both sides.

    Oscillator `i` follows `phi_i' = omega - (1 / 2R) sum_{j = i - R}^{i + R} sin(phi_i - phi_j + alpha)`, where the sum
    includes the oscillator itself. Near `alpha = pi / 2`, coherent and incoherent domains coexist on the ring as a
    chimera state, which is a long transient on small rings. The system has the phases `ring.theta` and the places of
    the oscillators `ring.x`.

    Args:
        n_oscillators:
            The number of oscillators on the ring.

        R:
            The range of the coupling.

        alpha:
            The phase lag.

        omega:
            The natural frequency.

        random_state:
            The seed or the generator of the initial phases.

        label:
            The label of the system, which names it when it is nested in another one.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Kuramoto and Battogtokh 2002
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.physics.synchronization import NonlocalRingChimeraSystem
        >>> NonlocalRingChimeraSystem(20, R=3).prepare().system_.interactions[1].neighborhood.kind_params['radius']
        3.5
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'chimera', 'nonlocal coupling')
    until = 100.0
    dt = 1.0
    observables = tuple(order_parameter('order', 'ring'))

    random_state: int | np.random.Generator | None

    def __init__(
        self,
        n_oscillators: int = 100,
        *,
        R: int = 14,
        alpha: float = 1.46,
        omega: float = 0.0,
        random_state: int | np.random.Generator | None = 0,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label, solver=solver, backend=backend)
        self.n_oscillators = n_oscillators
        self.R = R
        self.alpha = alpha
        self.omega = omega
        self.random_state = random_state

    def _prepare(self, context: None = None) -> None:
        """Set the system of identical phase oscillators on a ring, each coupled to its `R` nearest neighbours.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        ring = RingSitedOscillatorElement(
            'ring',
            theta=KuramotoSystem._spread_phases(self.n_oscillators, self.random_state),
            omega=self.omega,
            x=np.arange(self.n_oscillators, dtype=float).reshape(-1, 1),
            n_members=self.n_oscillators,
            space=ContinuousSpace((float(self.n_oscillators),), boundary='periodic'),
        )
        interactions = [
            PhaseRotationInteraction('rotation', target='ring'),
            KuramotoCouplingInteraction(
                'coupling',
                target='ring',
                K=1 / (2 * self.R),
                alpha=self.alpha,
                include_self=True,
                neighborhood=Neighborhood('radius', {'radius': self.R + 0.5}),
            ),
        ]
        self.system_ = System(self.label, elements=[ring], interactions=interactions)


class OttAntonsenSystem(BaseSystem):
    """The Ott-Antonsen equation for the order parameter of Kuramoto oscillators.

    The oscillators are infinitely many.

    For natural frequencies with a Lorentzian distribution of center `omega` and half width `Delta`, the complex order
    parameter `z = x + i y` follows exactly `z' = (i omega - Delta) z + (K / 2)(1 - |z|²) z`, a Stuart-Landau oscillator
    with the growth rate `K / 2 - Delta` and the saturation `K / 2`. Its modulus settles at `sqrt(1 - 2 Delta / K)`
    above the critical coupling `K_c = 2 Delta`, and at 0 below it. The system has the real part `field.x` and the
    imaginary part `field.y` of the order parameter.

    Args:
        r:
            The initial modulus of the order parameter.

        K:
            The coupling strength.

        Delta:
            The half width of the distribution of natural frequencies.

        omega:
            The center of the distribution of natural frequencies.

        label:
            The label of the system, which names it when it is nested in another one.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Ott and Antonsen 2008
        - Bick et al. 2020

    Examples:
        >>> from skcomplex.systems.physics.synchronization import OttAntonsenSystem
        >>> OttAntonsenSystem(K=3.0).prepare().system_.elements[0].values['kappa']
        1.5
    """

    _topics = ('synchronization', 'ode', 'mean field', 'dimension reduction')
    until = 30.0
    dt = 0.1

    def __init__(
        self,
        r: float = 0.1,
        *,
        K: float = 2.0,
        Delta: float = 0.5,
        omega: float = 0.0,
        label: str = 'system',
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(label, solver=solver, backend=backend)
        self.r = r
        self.K = K
        self.Delta = Delta
        self.omega = omega

    def _prepare(self, context: None = None) -> None:
        """Set the system of the order parameter, a Stuart-Landau oscillator.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        values = {
            'x': self.r,
            'y': 0.0,
            'mu': self.K / 2 - self.Delta,
            'omega': self.omega,
            'beta': 0.0,
            'kappa': self.K / 2,
            'tau': 1.0,
        }
        self.system_ = System(
            self.label,
            elements=[Element('field', values=values)],
            interactions=[StuartLandauInteraction('flow', target='field')],
        )
