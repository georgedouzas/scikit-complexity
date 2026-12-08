"""Process systems: stocks of material that flows between stages.

The material flows in, out, and between stages.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import step, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.dynamics import StockFlowSystem
from ...general.dynamics.types import FlowTable

INFLOW_START = 5.0


class StageElement(Element):
    """Stage of a process, a stock of material `m`.

    Args:
        label:
            The label of the stage.

        m:
            The initial material of the stage.

    Examples:
        >>> from skcomplex.systems.engineering.processes import StageElement
        >>> StageElement('stage', m=2.0).m
        2.0
    """

    def __init__(self, label: str, *, m: Annotated[object, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.m = m


class FeedInteraction(Interaction):
    """Constant feed of material into a stage, at the rate `feed`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the stage that receives the feed.

        feed:
            The feed rate.

    Examples:
        >>> from skcomplex.systems.engineering.processes import FeedInteraction
        >>> FeedInteraction('feed', target='stage_1', feed=2.0).feed
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        feed: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.feed = feed

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the constant feed of the stage.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [RateLaw(context.target.m.diff(context.t), context.feed)]


class StageSplitInteraction(Interaction):
    """Material that leaves a stage at unit rate, a fraction `k` upwards and `1 - k` downwards.

    The flow `up` carries `k m` to the stage above and the flow `down` carries `(1 - k) m` to the stage below.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the stage the material leaves.

        above:
            The path of the stage above.

        below:
            The path of the stage below.

        k:
            The distribution coefficient, the fraction of material moving up.

    Examples:
        >>> from skcomplex.systems.engineering.processes import StageSplitInteraction
        >>> StageSplitInteraction('split', target='stage_2', above='stage_1', below='stage_3').k
        0.6
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        above: Role,
        below: Role,
        k: Annotated[float, RealSet.closed(0, 1)] = 0.6,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.above = above
        self.below = below
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flows up and down out of the stage.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        m = s.target.m
        self.laws_: list[BaseLaw] = [
            RateLaw({m: -1, s.above.m: +1}, s.k * m, label='up'),
            RateLaw({m: -1, s.below.m: +1}, (1 - s.k) * m, label='down'),
        ]


class BathtubSystem(StockFlowSystem):
    """A bathtub, one stock of water with an inflow and an outflow.

    The inflow is from the faucet and the outflow is through the drain. The drain empties the tub at `outflow` gallons
    per minute while there is water, and the faucet opens to `inflow` gallons per minute after five minutes. With equal
    flows the level falls for five minutes and then stays constant. The system has the water `tub.water` in gallons and
    the flows `tub.faucet` and `tub.drain` in gallons per minute, over minutes.

    `simulate()` runs to time 10 in frames 0.5 apart by default.

    Args:
        water:
            The initial water in the tub, in gallons.

        inflow:
            The inflow after five minutes, in gallons per minute.

        outflow:
            The outflow, in gallons per minute.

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

    References:
        - Meadows 2008

    Examples:
        >>> from skcomplex.systems.engineering.processes import BathtubSystem
        >>> BathtubSystem(inflow=4.0).prepare().system_.get_params()['flows__inflow']
        4.0
    """

    _horizon = np.arange(21) * 0.5

    _topics = ('stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        water: float = 50.0,
        inflow: float = 5.0,
        outflow: float = 5.0,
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
            element='tub',
            label=label,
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
        self.water = water
        self.inflow = inflow
        self.outflow = outflow

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'water': self.water,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the water."""
        return {
            'water': RealSet.closed_open(0, oo),
        }

    def _check(self) -> None:
        """Raise an error for a negative inflow or outflow.

        Raises:
            ValidationError:
                The inflow or the outflow is negative, named in the message.
        """
        super()._check()
        for name, value in (('inflow', self.inflow), ('outflow', self.outflow)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'water': 'water',
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'inflow': self.inflow,
            'outflow': self.outflow,
        }

    def _get_flows(self) -> FlowTable:
        """Return the faucet and drain flows of the tub."""
        return {
            'faucet': (None, 'water', lambda s: s.inflow * step(s.t, INFLOW_START)),
            'drain': ('water', None, lambda s: where(s.target.water > 0, s.outflow, 0)),
        }


class CascadeClassifierSystem(BaseSystem):
    """A cascade classifier, a column of stages that separates particles.

    An air flow separates them. The particles separated are of a narrow size class. Material leaves every stage at unit
    rate, a fraction `k` upwards and `1 - k` downwards. The top stage releases into the fine product and the bottom
    stage into the coarse product. Material of one size class is fed into one stage at a constant rate. At steady state
    the share of the feed that ends in the fine product is
    `F_f = (1 - ((1 - k) / k)^(z + 1 - i)) / (1 - ((1 - k) / k)^(z + 1))` for `z` stages and feeding at stage `i`
    counted from the top, Barsky's fractional extraction.

    The system has the material `stage_<i>.m` of each stage from the top, and the accumulated products `fine.m` and
    `coarse.m`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        n_stages:
            The number of stages `z`.

        k:
            The distribution coefficient, the fraction of material moving up from a stage.

        feed_stage:
            The stage that receives the feed, counted from 1 at the top, or `None` for the middle stage.

        feed:
            The feed rate.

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

    References:
        - Barsky 2020

    Examples:
        >>> from skcomplex.systems.engineering.processes import CascadeClassifierSystem
        >>> len(CascadeClassifierSystem(n_stages=4).prepare().system_.interactions)
        5
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('separation', 'cascade', 'stocks and flows', 'ode')

    def __init__(
        self,
        *,
        n_stages: int = 10,
        k: float = 0.6,
        feed_stage: int | None = None,
        feed: float = 1.0,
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
        self.n_stages = n_stages
        self.k = k
        self.feed_stage = feed_stage
        self.feed = feed

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        entry = (self.n_stages + 1) // 2 if self.feed_stage is None else self.feed_stage
        stages = [StageElement(f'stage_{index}') for index in range(1, self.n_stages + 1)]
        labels = ['fine', *(stage.label for stage in stages), 'coarse']
        interactions = [
            FeedInteraction('feed', target=f'stage_{entry}', feed=self.feed),
            *(
                StageSplitInteraction(
                    f'split_{index}',
                    target=labels[index],
                    above=labels[index - 1],
                    below=labels[index + 1],
                    k=self.k,
                )
                for index in range(1, self.n_stages + 1)
            ),
        ]
        return System(
            self.label,
            elements=[StageElement('fine'), *stages, StageElement('coarse')],
            interactions=interactions,
        )
