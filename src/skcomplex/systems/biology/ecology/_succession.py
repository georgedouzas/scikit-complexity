"""Ecology systems: succession of pioneer, intermediate, and climax tree species."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import clip
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class StandElement(Element):
    """Stand of trees of one successional group, measured by its stem volume.

    Args:
        label:
            The label of the stand.

        volume:
            The initial stem volume.

    Examples:
        >>> from skcomplex.systems.biology.ecology import StandElement
        >>> StandElement('keora', volume=1.5).volume
        1.5
    """

    def __init__(
        self,
        label: str,
        *,
        volume: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.volume = volume


class PioneerGrowthInteraction(Interaction):
    """Michaelis-Menten regrowth of pioneer trees.

    The other groups suppress their input from seeds.

    Alone, the volume follows `V(t) = V_mat t / (K_M + t)` after a clear cut, which is
    `dV/dt = V (V / V_mat - 2) / K_M + C V_mat / K_M` with `C = 1`. The other groups reduce the factor
    `C = 1 - w_I V_I / V_mat,I - w_C V_C / V_mat,C`, with weights normalized to sum to one, and no lower than 0.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the pioneer stand.

        intermediate:
            The path of the intermediate stand.

        climax:
            The path of the climax stand.

        half_time:
            The time `K_M` the pioneers take to reach half their mature volume.

        w_intermediate:
            The weight of the intermediate group in the competition.

        w_climax:
            The weight of the climax group in the competition.

        mature:
            The stem volume `V_mat` of the pioneers in a mature forest.

        mature_intermediate:
            The stem volume `V_mat,I` of the intermediate group in a mature forest.

        mature_climax:
            The stem volume `V_mat,C` of the climax group in a mature forest.

    Examples:
        >>> from skcomplex.systems.biology.ecology import PioneerGrowthInteraction
        >>> PioneerGrowthInteraction('growth', target='keora', intermediate='gewa', climax='sundari').half_time
        3.65
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        intermediate: Role,
        climax: Role,
        half_time: Annotated[float, RealSet.open(0, oo)] = 3.65,
        w_intermediate: Annotated[float, RealSet.closed_open(0, oo)] = 0.32,
        w_climax: Annotated[float, RealSet.closed_open(0, oo)] = 0.68,
        mature: Annotated[float, RealSet.open(0, oo)] = 196.11,
        mature_intermediate: Annotated[float, RealSet.open(0, oo)] = 80.0,
        mature_climax: Annotated[float, RealSet.open(0, oo)] = 320.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.intermediate = intermediate
        self.climax = climax
        self.half_time = half_time
        self.w_intermediate = w_intermediate
        self.w_climax = w_climax
        self.mature = mature
        self.mature_intermediate = mature_intermediate
        self.mature_climax = mature_climax

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the `volume` of the target.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [RateLaw(context.target.volume, self._get_rate(context))]

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the regrowth with the suppressed input from seeds.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the stands.

        Returns:
            rate:
                The rate of the volume of the pioneers.
        """
        s = namespace
        volume, mature = s.target.volume, s.mature
        crowding = PioneerGrowthInteraction._get_crowding(
            s.intermediate.volume / s.mature_intermediate,
            s.climax.volume / s.mature_climax,
            s.w_intermediate,
            s.w_climax,
        )
        suppression = clip(1 - crowding, low=0)
        rate: Expression = (volume * (volume / mature - 2) + suppression * mature) / s.half_time
        return rate

    @staticmethod
    def _get_crowding(
        first: Expression,
        second: Expression,
        weight_first: Expression,
        weight_second: Expression,
    ) -> Expression:
        """Return the weighted share of the mature volumes that two stands fill, given the share each fills."""
        total = weight_first + weight_second
        return weight_first / total * first + weight_second / total * second


class SuccessionalGrowthInteraction(Interaction):
    """Logistic growth of intermediate or climax trees with seedling input.

    They are crowded by their own group and another.

    The rate is `dV/dt = a + g V (1 - w_1 V_1 / V_mat,1 - w_2 V_2 / V_mat,2)`, with weights normalized to sum to one.
    One of the two crowding stands is usually the target itself.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the growing stand.

        first:
            The path of the first crowding stand.

        second:
            The path of the second crowding stand.

        g:
            The specific growth rate.

        w_first:
            The weight of the first crowding stand.

        w_second:
            The weight of the second crowding stand.

        seedlings:
            The constant input `a` of seedlings that averts extinction.

        mature_first:
            The stem volume `V_mat,1` of the first crowding stand in a mature forest.

        mature_second:
            The stem volume `V_mat,2` of the second crowding stand in a mature forest.

    Examples:
        >>> from skcomplex.systems.biology.ecology import SuccessionalGrowthInteraction
        >>> SuccessionalGrowthInteraction('growth', target='gewa', first='gewa', second='sundari', g=0.1).g
        0.1
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        first: Role,
        second: Role,
        g: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        w_first: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        w_second: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        seedlings: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        mature_first: Annotated[float, RealSet.open(0, oo)] = 80.0,
        mature_second: Annotated[float, RealSet.open(0, oo)] = 320.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.first = first
        self.second = second
        self.g = g
        self.w_first = w_first
        self.w_second = w_second
        self.seedlings = seedlings
        self.mature_first = mature_first
        self.mature_second = mature_second

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the `volume` of the target.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [RateLaw(context.target.volume, self._get_rate(context))]

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the crowded logistic growth with the seedling input.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the stands.

        Returns:
            rate:
                The rate of the volume of the target.
        """
        s = namespace
        crowding = PioneerGrowthInteraction._get_crowding(
            s.first.volume / s.mature_first,
            s.second.volume / s.mature_second,
            s.w_first,
            s.w_second,
        )
        rate: Expression = s.seedlings + s.g * s.target.volume * (1 - crowding)
        return rate


class MangroveSuccessionSystem(BaseSystem):
    """The regrowth of a mangrove forest of the Sundarbans after a clear cut.

    It goes from pioneers to climax trees.

    Keora, the pioneer, regrows fastest, Gewa, the intermediate group, follows, and Sundari, the climax group, grows
    slowest but comes to dominate the mature forest and suppresses the others. Volumes, mature volumes, and competition
    weights follow Bala et al. (2017), and the growth rates of Gewa and Sundari are illustrative. The system has the
    stands `keora`, `gewa`, and `sundari`.

    `simulate()` runs to time 300 in frames 1 apart by default.

    Args:
        keora:
            The initial stem volume of Keora, the pioneer.

        gewa:
            The initial stem volume of Gewa, the intermediate group.

        sundari:
            The initial stem volume of Sundari, the climax group.

        g_gewa:
            The specific growth rate of Gewa.

        g_sundari:
            The specific growth rate of Sundari.

        seedlings:
            The constant input of Gewa and Sundari seedlings.

        mature_keora:
            The stem volume of Keora in a mature forest.

        mature_gewa:
            The stem volume of Gewa in a mature forest.

        mature_sundari:
            The stem volume of Sundari in a mature forest.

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

    References:
        - Bala et al. 2017
        - Tietjen and Huth 2006

    Examples:
        >>> from skcomplex.systems.biology.ecology import MangroveSuccessionSystem
        >>> MangroveSuccessionSystem().prepare().system_.get_params()['keora_growth__mature']
        196.11
    """

    _horizon = np.arange(301.0)

    _topics = ('succession', 'forest', 'ode', 'system dynamics', 'competition')

    def __init__(
        self,
        *,
        keora: float = 0.0,
        gewa: float = 0.0,
        sundari: float = 0.0,
        g_gewa: float = 0.05,
        g_sundari: float = 0.03,
        seedlings: float = 0.01,
        mature_keora: Annotated[float, RealSet.open(0, oo)] = 196.11,
        mature_gewa: Annotated[float, RealSet.open(0, oo)] = 80.0,
        mature_sundari: Annotated[float, RealSet.open(0, oo)] = 320.0,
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
        self.keora = keora
        self.gewa = gewa
        self.sundari = sundari
        self.g_gewa = g_gewa
        self.g_sundari = g_sundari
        self.seedlings = seedlings
        self.mature_keora = mature_keora
        self.mature_gewa = mature_gewa
        self.mature_sundari = mature_sundari

    def _build_system(self) -> System:
        """Return the system of the regrowth of a mangrove forest after a clear cut.

        The forest is of the Sundarbans.
        """
        return System(
            self.label,
            elements=[
                StandElement('keora', volume=self.keora),
                StandElement('gewa', volume=self.gewa),
                StandElement('sundari', volume=self.sundari),
            ],
            interactions=[
                PioneerGrowthInteraction(
                    'keora_growth',
                    target='keora',
                    intermediate='gewa',
                    climax='sundari',
                    mature=self.mature_keora,
                    mature_intermediate=self.mature_gewa,
                    mature_climax=self.mature_sundari,
                ),
                SuccessionalGrowthInteraction(
                    'gewa_growth',
                    target='gewa',
                    first='gewa',
                    second='sundari',
                    g=self.g_gewa,
                    w_first=0.32,
                    w_second=0.68,
                    seedlings=self.seedlings,
                    mature_first=self.mature_gewa,
                    mature_second=self.mature_sundari,
                ),
                SuccessionalGrowthInteraction(
                    'sundari_growth',
                    target='sundari',
                    first='gewa',
                    second='sundari',
                    g=self.g_sundari,
                    w_first=0.01,
                    w_second=0.99,
                    seedlings=self.seedlings,
                    mature_first=self.mature_gewa,
                    mature_second=self.mature_sundari,
                ),
            ],
        )
