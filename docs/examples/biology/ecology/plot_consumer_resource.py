"""
# Consumer-resource

Two consumers that never meet compete only through the two resources they eat. They settle where neither can grow any
more, the crossing of their zero net growth isoclines, and their coexistence lasts because each eats relatively more of
the resource that limits it most.
"""

# %%
# The example builds `ConsumerResourceSystem` with the settings of Mehta and Blumenthal (2024, figure 4), and the
# observer saves every frame with the default blueprint, whose primary view is the time series of the consumers.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet
from scipy.integrate import solve_ivp

from shared.checks import check_system, expect_error
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role

KINDS = ('substitutable', 'essential')


SUPPLIES = ('logistic', 'chemostat')


UPTAKE = ((0.5, 0.3), (0.4, 0.6))


CAPACITIES = (4.8, 2.85)


class ConsumerElement(Element):
    """Consumer species that grows on the energy it takes from resources.

    It needs a maintenance energy to persist, which `ConsumerGrowthInteraction` holds with its efficiency.

    Args:
        label:
            The label of the species or of the group of species.

        N:
            The initial population size.

        n_members:
            The number of species, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        N: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 0.1,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.N = N


class ResourceElement(Element):
    """Resource that consumers take up, self-renewing or supplied from outside.

    A self-renewing resource grows logistically.

    A self-renewing resource grows as `r R (K - R) / K`, and a supplied one flows in at `kappa` and is washed out at
    the rate `omega`. `ResourceTurnoverInteraction` holds these rates and chooses which supply applies.

    Args:
        label:
            The label of the resource or of the group of resources.

        R:
            The initial abundance.

        n_members:
            The number of resources, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        R: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.R = R


class ConsumptionInteraction(Interaction):
    """Consumption of substitutable or essential resources by consumer species.

    Consumption is the only way the consumers interact.

    Consumer `i` takes up resource `a` at the rate `c_ia R_a` per individual. Substitutable resources add their
    energies `w_b c_ib R_b`, and essential resources all limit the growth, `g_i = (sum_b (c_ib R_b)^n)^(1/n)` for
    `n < -1`, which tends to Liebig's law `g_i = min_b c_ib R_b` as `n` goes to minus infinity. Its subclasses give the
    laws of the consumers and of the resources, which read the other group through reductions.

    Args:
        label:
            The label of the interaction.

        consumers:
            The path of the group of consumers.

        resources:
            The path of the group of resources.

        c:
            The uptake rates, one row per consumer and one column per resource.

        kind:
            `'substitutable'` or `'essential'` resources.

        n:
            The exponent of the growth on essential resources, below -1.

    Raises:
        ValidationError:
            The kind is unknown, or the exponent of essential resources is not below -1.
    """

    def __init__(
        self,
        label: str,
        *,
        consumers: Role,
        resources: Role,
        c: Sequence[Sequence[float]] = ((1.0,),),
        kind: str = 'substitutable',
        n: float = -10.0,
    ) -> None:
        super().__init__(label)
        self.consumers = consumers
        self.resources = resources
        self.c = c
        self.kind = kind
        self.n = n

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The kind is unknown, or the exponent of essential resources is not below -1.
        """
        super()._check()
        if self.kind not in KINDS:
            error_msg = f'The kind must be one of {", ".join(KINDS)}, not {self.kind!r}.'
            raise ValidationError(error_msg)
        if self.kind == 'essential' and self.n >= -1:
            error_msg = f'The exponent of essential resources must be below -1, not {self.n}.'
            raise ValidationError(error_msg)

    def _get_essential_growth(self, R: Expression) -> Expression:
        """Return the growth of a consumer on essential resources.

        The growth is `(sum_b (c_ib R_b)^n)^(1/n)`.
        """
        uptake = np.asarray(self.c, dtype=float)
        return reduction(R**self.n, weights=uptake**self.n) ** (1 / self.n)


class ConsumerGrowthInteraction(ConsumptionInteraction):
    """Growth of consumers on the resources they take up, minus their maintenance.

    On substitutable resources, `dN_i/dt = e_i N_i (sum_b w_b c_ib R_b - m_i)`. On essential resources, `dN_i/dt =
    N_i (g_i - m_i)` with `g_i = (sum_b (c_ib R_b)^n)^(1/n)`.

    Args:
        label:
            The label of the interaction.

        consumers:
            The path of the group of consumers.

        resources:
            The path of the group of resources.

        c:
            The uptake rates, one row per consumer and one column per resource.

        kind:
            `'substitutable'` or `'essential'` resources.

        n:
            The exponent of the growth on essential resources, below -1.

        e:
            The efficiency that converts the energy taken in into growth, one per consumer.

        m:
            The maintenance energy, the intake at which a population neither grows nor declines, one per consumer.

        w:
            The energy a unit of a resource carries, one per resource.
    """

    def __init__(
        self,
        label: str,
        *,
        consumers: Role,
        resources: Role,
        c: Sequence[Sequence[float]] = ((1.0,),),
        kind: str = 'substitutable',
        n: float = -10.0,
        e: Annotated[npt.ArrayLike, PerMember('consumers'), RealSet.open(0, oo)] = 1.0,
        m: Annotated[npt.ArrayLike, PerMember('consumers'), RealSet.closed_open(0, oo)] = 1.0,
        w: Annotated[npt.ArrayLike, PerMember('resources'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, consumers=consumers, resources=resources, c=c, kind=kind, n=n)
        self.e = e
        self.m = m
        self.w = w

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the consumers.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        consumers, resources = s.get_value(self.consumers), s.get_value(self.resources)
        if self.kind == 'essential':
            growth = self._get_essential_growth(resources.R) - s.get_value('m')
        else:
            intake = reduction(s.get_value('w') * resources.R, weights=np.asarray(self.c, dtype=float))
            growth = s.get_value('e') * (intake - s.get_value('m'))
        self.laws_ = [DynamicLaw(target=consumers.N, rate=consumers.N * growth)]


class ResourceTurnoverInteraction(ConsumptionInteraction):
    """Supply of resources and their depletion by the consumers.

    The supply is a logistic renewal or a chemostat.

    A `'logistic'` supply renews resource `a` at `r_a R_a (K_a - R_a) / K_a`, and a `'chemostat'` supply at `kappa_a -
    omega_a R_a`. Substitutable resources lose `sum_j c_ja N_j R_a`, and essential resources lose `sum_j v_ja N_j g_j`
    by the fixed stoichiometry `v` of the consumers.

    Args:
        label:
            The label of the interaction.

        consumers:
            The path of the group of consumers.

        resources:
            The path of the group of resources.

        c:
            The uptake rates, one row per consumer and one column per resource.

        kind:
            `'substitutable'` or `'essential'` resources.

        n:
            The exponent of the growth on essential resources, below -1.

        supply:
            `'logistic'` for self-renewing resources or `'chemostat'` for resources supplied from outside.

        v:
            The stoichiometry of essential resources in the consumers, one row per consumer, or `None` for `c`.

        r:
            The growth rate of a self-renewing resource at low abundance, one per resource.

        K:
            The carrying capacity of a self-renewing resource, one per resource.

        kappa:
            The inflow of a supplied resource, one per resource.

        omega:
            The dilution rate of a supplied resource, one per resource.

    Raises:
        ValidationError:
            The supply or the kind is unknown, or the exponent of essential resources is not below -1.
    """

    def __init__(
        self,
        label: str,
        *,
        consumers: Role,
        resources: Role,
        c: Sequence[Sequence[float]] = ((1.0,),),
        kind: str = 'substitutable',
        n: float = -10.0,
        supply: str = 'logistic',
        v: Sequence[Sequence[float]] | None = None,
        r: Annotated[npt.ArrayLike, PerMember('resources'), RealSet.closed_open(0, oo)] = 1.0,
        K: Annotated[npt.ArrayLike, PerMember('resources'), RealSet.open(0, oo)] = 1.0,
        kappa: Annotated[npt.ArrayLike, PerMember('resources'), RealSet.closed_open(0, oo)] = 1.0,
        omega: Annotated[npt.ArrayLike, PerMember('resources'), RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, consumers=consumers, resources=resources, c=c, kind=kind, n=n)
        self.supply = supply
        self.v = v
        self.r = r
        self.K = K
        self.kappa = kappa
        self.omega = omega

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The supply or the kind is unknown, or the exponent of essential resources is not below -1.
        """
        super()._check()
        if self.supply not in SUPPLIES:
            error_msg = f'The supply must be one of {", ".join(SUPPLIES)}, not {self.supply!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the supply and the depletion of the resources, checking the supply, the kind, and the exponent.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        consumers, resources = s.get_value(self.consumers), s.get_value(self.resources)
        R = resources.R
        logistic = s.get_value('r') * R * (s.get_value('K') - R) / s.get_value('K')
        renewal = logistic if self.supply == 'logistic' else s.get_value('kappa') - s.get_value('omega') * R
        if self.kind == 'essential':
            stoichiometry = np.asarray(self.c if self.v is None else self.v, dtype=float)
            depletion = reduction(consumers.N * self._get_essential_growth(R), weights=stoichiometry.T)
        else:
            depletion = R * reduction(consumers.N, weights=np.asarray(self.c, dtype=float).T)
        self.laws_ = [DynamicLaw(target=R, rate=renewal - depletion)]


class ConsumerResourceSystem(BaseSystem):
    """Consumer species that compete only through the resources they take up.

    It follows MacArthur's niche theory.

    The `'logistic'` supply of substitutable resources is MacArthur's consumer-resource model, `dN_i/dt = e_i N_i
    (sum_b w_b c_ib R_b - m_i)` and `dR_a/dt = r_a R_a (K_a - R_a) / K_a - sum_j c_ja N_j R_a`. The `'chemostat'` supply
    `kappa_a - omega_a R_a` models nutrients that flow in from outside, and essential resources limit growth jointly
    through `(sum_b (c_ib R_b)^n)^(1/n)`, consumed by the stoichiometry `v`. At most as many consumers as resources
    coexist, at the point where their zero net growth isoclines `g_i(R) = m_i` cross. With the defaults, the settings of
    Mehta and Blumenthal (2024, figure 4), both consumers coexist at `R = (5/3, 5/9)`, the point of the region where
    no consumer can invade that is closest to the supply point `K`.

    The competition for one resource of Gros (2015, exercise 8), `dx_i/dt = (f r_i - d) x_i` and `df/dt = a - f sum_i
    r_i x_i`, is the chemostat with one resource, `c = r`, `m = d`, `kappa = a`, and `omega = 0`. The total population
    tends to `a / d`, the resource to `min_i d / r_i`, and only the consumer with the largest `r_i` survives. The system
    has the populations `consumers.N` and the resources `resources.R`.

    Args:
        consumers:
            The initial population sizes, or `None` for 0.1 each.

        resources:
            The initial resource abundances, or `None` for the capacities `K` or the inflows `kappa`.

        c:
            The uptake rates, one row per consumer and one column per resource.

        m:
            The maintenance energies of the consumers.

        e:
            The efficiencies of the consumers.

        w:
            The energies of the resources.

        r:
            The growth rates of self-renewing resources.

        K:
            The carrying capacities of self-renewing resources.

        kappa:
            The inflows of supplied resources.

        omega:
            The dilution rates of supplied resources.

        supply:
            `'logistic'` for self-renewing resources or `'chemostat'` for supplied ones.

        kind:
            `'substitutable'` or `'essential'` resources.

        n:
            The exponent of the growth on essential resources, below -1.

        v:
            The stoichiometry of essential resources, one row per consumer, or `None` for `c`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        ValidationError:
            The uptake rates are not one row per consumer with one column per resource.

    References:
        - MacArthur 1970
        - Tilman 1982
        - Mehta and Blumenthal 2024
        - Gros 2015
    """

    _topics = ('consumer-resource', 'competitive exclusion', 'niche theory', 'ode')

    def __init__(
        self,
        *,
        consumers: Sequence[float] | None = None,
        resources: Sequence[float] | None = None,
        c: Sequence[Sequence[float]] = UPTAKE,
        m: Sequence[float] | float = 1.0,
        e: Sequence[float] | float = 1.0,
        w: Sequence[float] | float = 1.0,
        r: Sequence[float] | float = 1.0,
        K: Sequence[float] | float = CAPACITIES,
        kappa: Sequence[float] | float = CAPACITIES,
        omega: Sequence[float] | float = 1.0,
        supply: str = 'logistic',
        kind: str = 'substitutable',
        n: float = -10.0,
        v: Sequence[Sequence[float]] | None = None,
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
        self.consumers = consumers
        self.resources = resources
        self.c = c
        self.m = m
        self.e = e
        self.w = w
        self.r = r
        self.K = K
        self.kappa = kappa
        self.omega = omega
        self.supply = supply
        self.kind = kind
        self.n = n
        self.v = v

    def _check(self) -> None:
        """Raise an error for initial populations or resources that do not match the uptake rates.

        Raises:
            ValidationError:
                The kind or the supply is unknown, or the initial populations or resources do not have one entry per
                row or column of the uptake rates.
        """
        super()._check()
        if self.kind not in KINDS:
            error_msg = (
                f'ConsumerResourceSystem {self.label!r}: kind must be one of {", ".join(KINDS)}, not {self.kind!r}.'
            )
            raise ValidationError(error_msg)
        if self.supply not in SUPPLIES:
            error_msg = (
                f'ConsumerResourceSystem {self.label!r}: supply must be one of {", ".join(SUPPLIES)}, not '
                f'{self.supply!r}.'
            )
            raise ValidationError(error_msg)
        uptake = np.atleast_2d(np.asarray(self.c, dtype=float))
        n_consumers, n_resources = uptake.shape
        consumers = (n_consumers,) if self.consumers is None else np.shape(self.consumers)
        resources = (n_resources,) if self.resources is None else np.shape(self.resources)
        if consumers != (n_consumers,) or resources != (n_resources,):
            error_msg = (
                f'ConsumerResourceSystem {self.label!r}: the uptake rates c of shape {uptake.shape} need '
                f'{n_consumers} initial consumers and {n_resources} initial resources.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of consumer species that compete only through resources.

        They compete only through the resources they take up.
        """
        uptake = np.atleast_2d(np.asarray(self.c, dtype=float))
        n_consumers, n_resources = uptake.shape
        sizes = np.full(n_consumers, 0.1) if self.consumers is None else np.asarray(self.consumers, dtype=float)
        supplied = self.K if self.supply == 'logistic' else self.kappa
        abundances = np.asarray(
            self.resources if self.resources is not None else np.broadcast_to(supplied, n_resources),
            float,
        )
        consumer_group = ConsumerElement('consumers', N=sizes, n_members=n_consumers)
        resource_group = ResourceElement('resources', R=np.array(abundances, dtype=float), n_members=n_resources)
        uptake_rates = tuple(map(tuple, uptake.tolist()))
        growth = ConsumerGrowthInteraction(
            'growth',
            consumers='consumers',
            resources='resources',
            c=uptake_rates,
            kind=self.kind,
            n=self.n,
            e=self.e,
            m=self.m,
            w=self.w,
        )
        turnover = ResourceTurnoverInteraction(
            'turnover',
            consumers='consumers',
            resources='resources',
            c=uptake_rates,
            kind=self.kind,
            n=self.n,
            supply=self.supply,
            v=None if self.v is None else tuple(map(tuple, np.asarray(self.v, dtype=float).tolist())),
            r=self.r,
            K=self.K,
            kappa=self.kappa,
            omega=self.omega,
        )
        return System(self.label, components=[consumer_group, resource_group, growth, turnover])


SYSTEM = 'consumer_resource'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ConsumerResourceSystem().prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# Isoclines in resource space
# ---------------------------
# A consumer stops growing on its isocline `sum_b c_ib R_b = m_i`. The resources should travel from the supply point
# `K` to the crossing of both isoclines at `R = (5/3, 5/9)`.

resources = trajectory.get_values('resources.R')
uptake = np.array([[0.5, 0.3], [0.4, 0.6]])
first = np.linspace(0, 5, 50)
fig, ax = plt.subplots(figsize=(6, 5))
for row, colour in zip(uptake, ('tab:blue', 'tab:orange'), strict=True):
    ax.plot(first, (1.0 - row[0] * first) / row[1], color=colour, label=f'isocline of consumer with c = {row}')
ax.plot(resources[:, 0], resources[:, 1], color='black', label='resources')
ax.plot(4.8, 2.85, 's', color='gray', label='supply point K')
ax.plot(5 / 3, 5 / 9, '*', color='red', markersize=12, label='coexistence')
ax.set_xlim(0, 5)
ax.set_ylim(0, 3.5)
ax.set_xlabel('resource 1')
ax.set_ylabel('resource 2')
ax.set_title('Resources settle where the isoclines cross')
ax.legend(fontsize=8)
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its consumers settle where the solutions of MacArthur,
# Gros, and Mehta and Blumenthal put them.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return _simulate(system, PRECISE, until=until, dt=dt)


check_system(ConsumerResourceSystem())

# Check that the consumers of MacArthur's model settle where both zero net growth isoclines `c R = m` cross.
trajectory = _run_precise(ConsumerResourceSystem(), 200, dt=1.0)
resources = trajectory.get_values('resources.R')[-1]
np.testing.assert_allclose(resources, [5 / 3, 5 / 9], rtol=1e-5)
assert np.all(trajectory.get_values('consumers.N')[-1] > 0.1)

# Check Gros's solution: the total tends to `a / d`, the resource to `d / max r`, and one consumer survives.
a, d = 2.0, 0.5
system = (
    ConsumerResourceSystem(
        consumers=[0.1, 0.1, 0.1],
        resources=[1.0],
        c=((1.0,), (1.5,), (2.0,)),
        m=d,
        K=1.0,
        kappa=a,
        omega=0.0,
        supply='chemostat',
    )
    .prepare()
    .system_
)
trajectory = _run_precise(system, 300, dt=1.0)
consumers = trajectory.get_values('consumers.N')[-1]
np.testing.assert_allclose(consumers.sum(), a / d, rtol=0.0001, atol=0.0)
np.testing.assert_allclose(trajectory.get_values('resources.R')[-1, 0], d / 2.0, rtol=0.0001, atol=0.0)
assert consumers[:2].max() < 1e-3

# Check that essential resources in a chemostat follow Eqs. (13)-(14) of Mehta and Blumenthal (2024).
c = np.array([[0.5, 0.3], [0.4, 0.6]])
v = np.array([[1.0, 0.2], [0.3, 1.0]])
kappa, n, m = np.array([4.8, 2.85]), -4.0, 0.6


def rates(t, y):
    consumers, resources = y[:2], y[2:]
    growth = ((c * resources) ** n).sum(axis=1) ** (1 / n)
    return np.r_[consumers * (growth - m), kappa - resources - (v * (consumers * growth)[:, None]).sum(axis=0)]


reference = solve_ivp(rates, (0, 50), [0.1, 0.1, 4.8, 2.85], rtol=1e-10, atol=1e-12).y[:, -1]
system = ConsumerResourceSystem(supply='chemostat', kind='essential', n=n, v=v, m=m).prepare().system_
trajectory = _run_precise(system, 50, dt=1.0)
np.testing.assert_allclose(trajectory.get_values('consumers.N')[-1], reference[:2], rtol=1e-5, atol=1e-8)
np.testing.assert_allclose(trajectory.get_values('resources.R')[-1], reference[2:], rtol=1e-5)

# Check that initial values that do not match the uptake matrix raise an error.
with expect_error(ValidationError):
    ConsumerResourceSystem(consumers=[0.1, 0.1, 0.1]).prepare()

# Check that the maintenance of every consumer is a constant of the growth, which a higher value starves.
system = ConsumerResourceSystem(m=[1.0, 1.0]).prepare()
assert np.asarray(system.system_.get_params()['growth__m']).tolist() == [1.0, 1.0]
trajectory = _run_precise(system.set_params(m=[1.0, 3.0]), 200, dt=1.0)
assert trajectory.get_values('consumers.N')[-1][1] < 1e-3
