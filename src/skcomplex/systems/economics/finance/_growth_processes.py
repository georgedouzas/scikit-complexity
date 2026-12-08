"""Finance systems: random multiplicative growth of the sizes of firms or fortunes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class GibratFirmView(AgentViewProtocol, Protocol):
    """Firm of Gibrat's process as the rules see it, with its size `x` and its `previous` size."""

    x: float
    previous: float


class GibratFirmElement(Element):
    """Firm whose size is multiplied every step by a normal growth factor.

    The factor is independent, `x = lambda x`.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial size.

        previous:
            The size before the last step.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.finance import GibratFirmElement
        >>> GibratFirmElement('firms', x=50.0, n_members=10).n_members
        10
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        x: object = 100.0,
        previous: object = 100.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.previous = previous


class KestenFirmView(AgentViewProtocol, Protocol):
    """Firm of Kesten's process as its rule sees it, with its size `x`."""

    x: float


class KestenFirmElement(Element):
    """Firm whose size follows Kesten's process, `x = lambda x + b`.

    The `lambda` and `b` are uniform random, between the bounds the growth holds.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial size.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.finance import KestenFirmElement
        >>> KestenFirmElement('firms', x=50.0, n_members=10).n_members
        10
    """

    _draws = True

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 100.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class GibratGrowthInteraction(Interaction):
    """Growth of the sizes of firms by independent random factors, `x = lambda x`.

    Every step every firm first keeps its size as `previous`, and then multiplies it by a factor drawn from a normal
    distribution of mean `mu` and deviation `sigma`. With `factors`, the factor is drawn from them instead, each with
    its weight, and `mu` and `sigma` are unused.

    Args:
        label:
            The label of the interaction.

        target:
            The firms, with their sizes `x` and `previous`.

        mu:
            The mean of the normal growth factor.

        sigma:
            The standard deviation of the normal growth factor.

        factors:
            The values of a discrete law of the factor, or `None` for the normal law.

        weights:
            The probabilities of the factors, which sum to 1, or `None` for equal probabilities.

    Raises:
        ValidationError:
            The weights come without factors, differ in number from them, are negative, or do not sum to 1.

    Examples:
        >>> from skcomplex.systems.economics.finance import GibratGrowthInteraction
        >>> GibratGrowthInteraction('growth', factors=(1.5, 0.6)).factors
        (1.5, 0.6)
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'firms',
        mu: float = 1.02,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        factors: tuple[float, ...] | None = None,
        weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.sigma = sigma
        self.factors = factors
        self.weights = weights

    def _check(self) -> None:
        """Raise an error for weights that are no discrete law of the factors.

        Raises:
            ValidationError:
                The weights come without factors, differ in number from them, are negative, or do not sum to 1.
        """
        super()._check()
        if self.weights is None:
            return
        if self.factors is None or len(self.weights) != len(self.factors):
            error_msg = f'The weights of {self.label!r} are {self.weights!r}. Give one weight per factor of `factors`.'
            raise ValidationError(error_msg)
        weights = np.asarray(self.weights, dtype=float)
        if (weights < 0).any() or not np.isclose(weights.sum(), 1):
            error_msg = f'The weights of {self.label!r} are {self.weights!r}. Give nonnegative weights that sum to 1.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the memory of the sizes and their growth as the rules of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._remember), UpdateLaw(context, self._grow)]

    def _remember(self, system: SystemView) -> None:
        """Keep the size of every firm as its previous size."""
        for firm in cast(list[GibratFirmView], system.get_agents('target')):
            firm.previous = firm.x

    def _grow(self, system: SystemView) -> None:
        """Multiply the size of every firm by a growth factor of the normal or the discrete law."""
        firms = cast(list[GibratFirmView], system.get_agents('target'))
        if self.factors is None:
            mu, sigma = system.get_parameter('mu'), system.get_parameter('sigma')
            factors = [float(system.random_state.normal(mu, sigma)) for _ in firms]
        else:
            factors = system.random_state.choice(self.factors, size=len(firms), p=self.weights).tolist()
        sizes = [firm.x * factor for firm, factor in zip(firms, factors, strict=True)]
        for firm, size in zip(firms, sizes, strict=True):
            firm.x = size


class KestenGrowthInteraction(Interaction):
    """Growth of the sizes of firms by Kesten's process, `x = lambda x + b`.

    Every step every firm multiplies its size by a factor drawn uniformly between `lambda_low` and `lambda_high` and
    adds a term drawn uniformly between `b_low` and `b_high`.

    Args:
        label:
            The label of the interaction.

        target:
            The firms, with their sizes `x`.

        lambda_low:
            The lower bound of the multiplicative factor.

        lambda_high:
            The upper bound of the multiplicative factor.

        b_low:
            The lower bound of the additive term.

        b_high:
            The upper bound of the additive term.

    Raises:
        ValidationError:
            A lower bound exceeds its upper bound.

    Examples:
        >>> from skcomplex.systems.economics.finance import KestenGrowthInteraction
        >>> KestenGrowthInteraction('growth', b_high=2.0).b_high
        2.0
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'firms',
        lambda_low: Annotated[float, RealSet.closed_open(0, oo)] = 0.48,
        lambda_high: Annotated[float, RealSet.closed_open(0, oo)] = 1.48,
        b_low: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        b_high: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.lambda_low = lambda_low
        self.lambda_high = lambda_high
        self.b_low = b_low
        self.b_high = b_high

    def _check(self) -> None:
        """Raise an error for a lower bound above its upper bound.

        Raises:
            ValidationError:
                A lower bound exceeds its upper bound.
        """
        super()._check()
        for low, high, name in ((self.lambda_low, self.lambda_high, 'lambda'), (self.b_low, self.b_high, 'b')):
            if low > high:
                error_msg = f'The bounds of `{name}` of {self.label!r} are {low!r} and {high!r}. Give low <= high.'
                raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the sizes as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._grow)]

    def _grow(self, system: SystemView) -> None:
        """Multiply the size of every firm by a random factor and add a random term."""
        firms = cast(list[KestenFirmView], system.get_agents('target'))
        sizes = []
        lambda_low, lambda_high = system.get_parameter('lambda_low'), system.get_parameter('lambda_high')
        b_low, b_high = system.get_parameter('b_low'), system.get_parameter('b_high')
        for firm in firms:
            factor = float(system.random_state.uniform(lambda_low, lambda_high))
            sizes.append(factor * firm.x + float(system.random_state.uniform(b_low, b_high)))

        for firm, size in zip(firms, sizes, strict=True):
            firm.x = size


class ReflectingFloorInteraction(Interaction):
    """Lower bound on the sizes of a group at a fraction of their mean.

    The mean is taken before the step, `x = max(x, c <x_{t-1}>)`. It is a rule of the system that raises every size
    below the floor to the floor, the mean of the values `previous` of the group times `c`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of firms.

        c:
            The fraction of the previous mean size below which no size falls.

        phase:
            The phase of the step the floor acts in, or `None` for the default phase.

    Examples:
        >>> from skcomplex.systems.economics.finance import ReflectingFloorInteraction
        >>> ReflectingFloorInteraction('floor', target='firms', c=0.5).c
        0.5
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        c: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        phase: str | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.c = c
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the floor of the sizes as the rule of the system, in its phase.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._raise, phase=self.phase)]

    def _raise(self, system: SystemView) -> None:
        """Raise every size below `c` times the mean size of the group before the step to that floor."""
        firms = cast(list[GibratFirmView], system.get_agents('target'))
        floor = system.get_parameter('c') * float(np.mean([firm.previous for firm in firms]))
        for firm in firms:
            firm.x = max(firm.x, floor)


def _get_size_observables() -> list[Observable]:
    """Return the mean and the largest size of the firms."""
    return [
        Observable('mean_size', group='firms', variable='x'),
        Observable('max_size', group='firms', kind='max', variable='x'),
    ]


OBSERVABLES = tuple(_get_size_observables())


class GibratProcessSystem(BaseSystem):
    """Firms that grow by Gibrat's law of proportionate effect.

    The law makes their sizes lognormal. The growth factor is normal by default. With `factors`, it follows a discrete
    law, such as the multiplicative gamble of the factors 1.5 and 0.6 with equal weights, whose mean size grows as
    `1.05^t` while the median size shrinks as `0.9^(t/2)`. The system has the group `firms`, the mean size
    `mean_size`, and the largest size `max_size`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_firms:
            The number of firms.

        x:
            The initial size of every firm.

        mu:
            The mean of the normal growth factor, unused with `factors`.

        sigma:
            The standard deviation of the normal growth factor, unused with `factors`.

        factors:
            The values of a discrete law of the growth factor, or `None` for the normal law.

        weights:
            The probabilities of the factors, which sum to 1, or `None` for equal probabilities.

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
            The weights come without factors, differ in number from them, are negative, or do not sum to 1.

    References:
        - Caiani et al. 2016
        - Thurner et al. 2018
        - Gibrat 1931

    Examples:
        >>> from skcomplex.systems.economics.finance import GibratProcessSystem
        >>> GibratProcessSystem(n_firms=10).prepare().system_.elements[0].n_members
        10
        >>> gamble = GibratProcessSystem(n_firms=3, x=1.0, factors=(1.5, 0.6), random_state=0).prepare()
        >>> sorted(set(gamble.simulate(horizon=1).get_values('firms.x')[-1].tolist()))
        [0.6, 1.5]
    """

    _horizon = 100.0

    _topics = ('multiplicative process', 'lognormal', 'agents')

    def __init__(
        self,
        *,
        n_firms: int = 200,
        x: float = 100.0,
        mu: float = 1.02,
        sigma: float = 0.05,
        factors: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_firms = n_firms
        self.x = x
        self.mu = mu
        self.sigma = sigma
        self.factors = factors
        self.weights = weights

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = GibratFirmElement('firms', x=self.x, previous=self.x, n_members=self.n_firms)
        growth = GibratGrowthInteraction(
            'growth',
            target='firms',
            mu=self.mu,
            sigma=self.sigma,
            factors=None if self.factors is None else tuple(float(factor) for factor in self.factors),
            weights=None if self.weights is None else tuple(float(weight) for weight in self.weights),
        )
        return System(self.label, elements=[firms], interactions=[growth])


class MultiplicativeProcessSystem(BaseSystem):
    """Levy and Solomon's multiplicative process.

    Its floor at a fraction of the mean makes a power-law tail. Every size is multiplied by a normal growth factor and
    then raised to `c` times the mean size of the step before if it fell below it. With `c = 0` the process is Gibrat's.
    The system has the group `firms`, the mean size `mean_size`, and the largest size `max_size`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_firms:
            The number of firms.

        x:
            The initial size of every firm.

        mu:
            The mean of the growth factor.

        sigma:
            The standard deviation of the growth factor.

        c:
            The fraction of the previous mean size below which no size falls.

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

    References:
        - Caiani et al. 2016
        - Thurner et al. 2018
        - Levy and Solomon 1996

    Examples:
        >>> from skcomplex.systems.economics.finance import MultiplicativeProcessSystem
        >>> MultiplicativeProcessSystem(c=0.5).prepare().system_.interactions[-1].c
        0.5
    """

    _horizon = 100.0

    _topics = ('multiplicative process', 'power law', 'agents')

    def __init__(
        self,
        *,
        n_firms: int = 200,
        x: float = 100.0,
        mu: float = 1.02,
        sigma: float = 0.05,
        c: float = 0.9,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_firms = n_firms
        self.x = x
        self.mu = mu
        self.sigma = sigma
        self.c = c

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = GibratFirmElement('firms', x=self.x, previous=self.x, n_members=self.n_firms)
        return System(
            self.label,
            elements=[firms],
            interactions=[
                GibratGrowthInteraction('growth', target='firms', mu=self.mu, sigma=self.sigma),
                ReflectingFloorInteraction('floor', target='firms', c=self.c),
            ],
        )


class KestenProcessSystem(BaseSystem):
    """Firms whose sizes follow Kesten's process.

    It is a random multiplicative factor plus a random positive term. When the factor shrinks sizes on average, the
    additive term reinjects them, and the stationary distribution has a power-law tail. The system has the group
    `firms`, the mean size `mean_size`, and the largest size `max_size`.

    `simulate()` runs to time 100 by default, in frames at the default spacing of its form.

    Args:
        n_firms:
            The number of firms.

        x:
            The initial size of every firm.

        lambda_low:
            The lower bound of the multiplicative factor.

        lambda_high:
            The upper bound of the multiplicative factor.

        b_low:
            The lower bound of the additive term.

        b_high:
            The upper bound of the additive term.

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

    References:
        - Caiani et al. 2016
        - Thurner et al. 2018
        - Kesten 1973

    Examples:
        >>> from skcomplex.systems.economics.finance import KestenProcessSystem
        >>> KestenProcessSystem(n_firms=10).prepare().system_.elements[0].n_members
        10
    """

    _horizon = 100.0

    _topics = ('multiplicative process', 'power law', 'agents')

    def __init__(
        self,
        *,
        n_firms: int = 200,
        x: float = 100.0,
        lambda_low: float = 0.48,
        lambda_high: float = 1.48,
        b_low: float = 0.0,
        b_high: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.n_firms = n_firms
        self.x = x
        self.lambda_low = lambda_low
        self.lambda_high = lambda_high
        self.b_low = b_low
        self.b_high = b_high

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = KestenFirmElement('firms', x=self.x, n_members=self.n_firms)
        growth = KestenGrowthInteraction(
            'growth',
            target='firms',
            lambda_low=self.lambda_low,
            lambda_high=self.lambda_high,
            b_low=self.b_low,
            b_high=self.b_high,
        )

        return System(self.label, elements=[firms], interactions=[growth])
