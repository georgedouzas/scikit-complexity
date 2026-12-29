"""
# Forest dieback with replicator dynamics of mitigators

A population decides whether to mitigate climate change by weighing the cost of mitigation against the warming it
perceived over the last ten years, and its mitigation helps a forest that warms the climate when it dies back. The two
feed back on each other with a delay.
"""

# %%
# The forest starts at the cover 0.8 and half of the population mitigates, at the ambient temperature of 30 degrees and
# the critical warming `Tc = 1`. The default blueprint shows the cover and the share of mitigators.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.forests import ForestCoverElement, ForestGrowthInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class MitigatorsElement(Element):
    """Share of mitigators in a population.

    The share `x` runs from 0 to 1, and `MitigationInteraction` gives its replicator dynamics.

    Args:
        label:
            The label of the population.

        x:
            The initial share of mitigators.
    """

    def __init__(self, label: str, *, x: Annotated[float, RealSet.closed(0, 1)] = 0.5) -> None:
        super().__init__(label)
        self.x = x


class MitigatedForestGrowthInteraction(ForestGrowthInteraction):
    """Growth of the cover of a forest helped by the share of mitigators of a population.

    The growth rate of `ForestGrowthInteraction` is scaled by `0.2 + 0.4 x`, where `x` is the share of mitigators.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the forest.

        mitigators:
            The path of the population whose share of mitigators helps the forest.

        Tv:
            The ambient temperature, the temperature under full forest cover, in degrees Celsius.

        a:
            The warming of bare soil over forest.

        g0:
            The largest growth rate.

        beta:
            The half width of the growth rate against the temperature.

        Topt:
            The optimal temperature of growth.

        gamma:
            The disturbance rate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mitigators: Role,
        Tv: float = 30.0,
        a: float = 5.0,
        g0: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 10.0,
        Topt: float = 28.0,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label, target=target, Tv=Tv, a=a, g0=g0, beta=beta, Topt=Topt, gamma=gamma)
        self.mitigators = mitigators

    def _get_efficiency(self, context: SimpleNamespace) -> Expression | float:
        """Return the factor `0.2 + 0.4 x` of the growth rate."""
        efficiency: Expression = 0.2 + 0.4 * context.get_value(f'{self.mitigators}.x')
        return efficiency


class MitigationInteraction(Interaction):
    """Replicator dynamics of the share of mitigators, who perceive the warming of a forest.

    The share `x` of the target follows `x' = x (1 - x) (-alpha + f + delta (2 x - 1))`, with the cost of mitigation
    `alpha`, the strength `delta` of the social norm, and the cost of warming `f = fmax / (1 + exp(-w (Tf - Tc)))`. The
    perceived warming `Tf = tf / tp (T(t) - T(t - tp))` projects the warming of the forest over the last `tp` years
    over `tf` years. The local temperature `T = Tv + a (1 - v)` of the forest warms by `a` per cover lost, so the
    warming reads only `a`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the population.

        forest:
            The path of the forest whose warming the population perceives.

        a:
            The warming of bare soil over forest.

        alpha:
            The cost of mitigation.

        delta:
            The strength of the social norm.

        fmax:
            The largest cost of warming.

        w:
            The steepness of the cost of warming.

        Tc:
            The critical warming.

        tp:
            The years of past warming that the projection reads.

        tf:
            The years ahead of the projection.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        forest: Role,
        a: float = 5.0,
        alpha: float = 1.0,
        delta: float = 1.0,
        fmax: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        w: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        Tc: float = 1.0,
        tp: Annotated[float, RealSet.open(0, oo)] = 10.0,
        tf: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.forest = forest
        self.a = a
        self.alpha = alpha
        self.delta = delta
        self.fmax = fmax
        self.w = w
        self.Tc = Tc
        self.tp = tp
        self.tf = tf

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the replicator rate of the share of mitigators.

        Args:
            context:
                The namespace of the population and the forest, the time `t`, and the constants.
        """
        super()._prepare(context)
        people, forest, t = context.get_value(self.target), context.get_value(self.forest), context.get_value('time')
        past = forest.v(t=t - context.get_value('tp'))
        perceived = context.get_value('tf') / context.get_value('tp') * context.get_value('a') * (past - forest.v)
        cost = context.get_value('fmax') / (1 + exp(-context.get_value('w') * (perceived - context.get_value('Tc'))))
        rate = (
            people.x
            * (1 - people.x)
            * (-context.get_value('alpha') + cost + context.get_value('delta') * (2 * people.x - 1))
        )
        self.laws_ = [DynamicLaw(target=people.x.diff(t), rate=rate)]


class SocialForestDiebackSystem(BaseSystem):
    """The forest dieback model coupled with the replicator dynamics of mitigators.

    The mitigators perceive the warming of the forest.

    The forest grows as in `ForestDiebackSystem`, with its growth rate scaled by `0.2 + 0.4 x`, so that mitigation by
    the share `x` of the population helps it. The share follows the replicator equation `x' = x (1 - x) (-alpha + f(Tf)
    + delta (2 x - 1))`, where the cost of warming `f = fmax / (1 + exp(-w (Tf - Tc)))` reads the warming `Tf = tf / tp
    (T(t) - T(t - tp))` projected from the last `tp` years, a delay differential equation. Before the start the cover
    keeps its initial value. With no warming the shares 0 and 1 are stable and the share `x* = 1 - (fmax / 2) / (1 +
    exp(w Tc))` between them is unstable, for the defaults of `alpha`, `delta`, and `w`. The population converges to all
    or no mitigators, and the forest to a positive cover or to bare soil, the green, brown, and barren outcomes, with
    long swings for some temperatures. The system has the vegetation cover `forest.v` and the share of mitigators
    `people.x`.

    Args:
        v:
            The initial vegetation cover, and its value before the start.

        x:
            The initial share of mitigators.

        Tv:
            The ambient temperature under full forest cover, in degrees Celsius.

        Tc:
            The critical warming.

        alpha:
            The cost of mitigation.

        delta:
            The strength of the social norm.

        fmax:
            The largest cost of warming.

        w:
            The steepness of the cost of warming.

        tp:
            The years of past warming that the projection reads.

        tf:
            The years ahead of the projection.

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
        - Liu and Bauch 2023
        - Bury, Bauch, and Anand 2019
    """

    _topics = ('tipping points', 'vegetation', 'social dynamics', 'replicator', 'delay', 'dde')

    def __init__(
        self,
        *,
        v: float = 0.8,
        x: float = 0.5,
        Tv: float = 30.0,
        Tc: float = 1.0,
        alpha: float = 1.0,
        delta: float = 1.0,
        fmax: float = 5.0,
        w: float = 3.0,
        tp: float = 10.0,
        tf: float = 15.0,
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
        self.v = v
        self.x = x
        self.Tv = Tv
        self.Tc = Tc
        self.alpha = alpha
        self.delta = delta
        self.fmax = fmax
        self.w = w
        self.tp = tp
        self.tf = tf

    def _build_system(self) -> System:
        """Return the system of the forest, the population, and their coupling."""
        mitigation = MitigationInteraction(
            'mitigation',
            target='people',
            forest='forest',
            alpha=self.alpha,
            delta=self.delta,
            fmax=self.fmax,
            w=self.w,
            Tc=self.Tc,
            tp=self.tp,
            tf=self.tf,
        )
        return System(
            self.label,
            components=[
                ForestCoverElement('forest', v=self.v),
                MitigatorsElement('people', x=self.x),
                MitigatedForestGrowthInteraction('growth', target='forest', mitigators='people', Tv=self.Tv),
                mitigation,
            ],
        )


SYSTEM = 'social_forest_dieback'

system = SocialForestDiebackSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.5, observers=[observer])

# %%
# Outcomes after 200 years
# ------------------------
# For several ambient temperatures and critical warmings, the population should end with all or no mitigators, and the
# forest with a positive cover or bare soil. Sensitive populations, with a low critical warming, should mitigate and
# keep their forest over a wider range of temperatures.

temperatures = np.linspace(26.0, 34.0, 17)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for tc in (0.25, 1.0, 2.0):
    covers, shares = [], []
    for t in temperatures:
        run = SocialForestDiebackSystem(Tv=t, Tc=tc).prepare().simulate(horizon=np.arange(201.0))
        covers.append(np.ravel(run.get_values('forest.v'))[-1])
        shares.append(np.ravel(run.get_values('people.x'))[-1])
    axes[0].plot(temperatures, covers, 'o-', label=f'Tc = {tc}')
    axes[1].plot(temperatures, shares, 'o-', label=f'Tc = {tc}')
axes[0].set_ylabel('final value')
axes[0].set_title('forest cover')
axes[1].set_title('share of mitigators')
for ax in axes:
    ax.set_xlabel('ambient temperature (degrees Celsius)')
axes[1].legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, without warming the share of mitigators leaves its
# unstable value towards 0 or 1, and the cover and the share stay in the unit interval.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(SocialForestDiebackSystem())
unstable = 1 - 2.5 / (1 + math.exp(1.5))
assert 0.53 < unstable < 0.56
for share, outcome in [(0.56, 1.0), (0.53, 0.0)]:
    v, x = _series(_run(SocialForestDiebackSystem(v=0.0, x=share, Tc=0.5), 200.0, 0.5), 'forest.v', 'people.x')
    assert np.abs(v).max() == 0
    assert abs(x[-1] - outcome) <= 1e-6
v, x = _series(_run(SocialForestDiebackSystem(Tv=31.0), 200.0, 0.5), 'forest.v', 'people.x')
assert v.min() >= 0
assert v.max() <= 1
assert x.min() >= -1e-9
assert x.max() <= 1 + 1e-9
