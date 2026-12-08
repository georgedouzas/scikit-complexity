"""Macroeconomics systems: the exchange rate and the balance of trade.

The economy is open.
"""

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
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable


class TradingEconomyElement(Element):
    """Open economy that trades with the World at an exchange rate, floating or fixed.

    Its states are the exchange rate `E` in World currency per unit of home currency, the export and import volumes
    `X` and `M`, and the home price `PH`. The adjustments of `ExchangeRatesSystem` hold the prices, volumes, and
    elasticities of the balanced start, the world price, the rise of home prices, and whether the rate floats, and its
    spending holds the import share, the demand, and the government spending, which the observables read.

    Args:
        label:
            The label of the economy.

        E:
            The exchange rate.

        X:
            The export volume.

        M:
            The import volume.

        PH:
            The home price of home-produced goods.

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import TradingEconomyElement
        >>> TradingEconomyElement('home').PH
        1.2
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[object, RealSet.open(0, oo)] = 0.885,
        X: Annotated[object, RealSet.closed_open(0, oo)] = 32.0,
        M: Annotated[object, RealSet.closed_open(0, oo)] = 34.0,
        PH: Annotated[object, RealSet.open(0, oo)] = 1.2,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.X = X
        self.M = M
        self.PH = PH


def _balance(s: SimpleNamespace) -> Expression:
    """Return the balance of trade of the economy `home` at home prices, at the world price of the imports."""
    return s.home.X * s.home.PH - s.home.M * s.M_adjustment.world_price / s.home.E


def _get_real_rate(s: SimpleNamespace) -> Expression:
    """Return the real exchange rate.

    It is the home price level in World currency over the world price level, with the import share of the spending.
    """
    home, world_price, share = s.home, s.M_adjustment.world_price, s.spending.import_share
    price_level = world_price / home.E * share + home.PH * (1 - share)
    return price_level * home.E / world_price


def _get_output(s: SimpleNamespace) -> Expression:
    """Return the output, domestic demand and government spending of the spending plus net exports."""
    return s.spending.demand + s.spending.government + s.home.X - s.home.M


OBSERVABLES = (
    Observable('balance', _balance),
    Observable('real_rate', _get_real_rate),
    Observable('output', _get_output),
)


class ExchangeRatesSystem(BaseSystem):
    """Hamill and Gilbert's staged adjustment of trade and the exchange rate.

    The adjustment follows a rise in home prices. The economy starts in balance at the exchange rate
    `E = M * PW / (X * PH)`, in units of World currency per unit of Home currency, with the export and import volumes
    and prices of the United Kingdom in 1999 by default. Home prices rise by `inflation` at the first stage. At every
    stage a floating rate takes the value that balances the currency market at the current volumes, a fixed rate stays,
    and the volumes respond to the prices of the stage before with constant price elasticities. The book follows two
    stages, the default.

    The system has the economy `home`, the balance of trade at home prices `balance`, the real exchange rate
    `real_rate`, and the output `output`.

    `simulate()` runs to time 2 in frames 1 apart by default.

    Args:
        exports:
            The initial export volume.

        imports:
            The initial import volume.

        home_price:
            The home price of home-produced goods before the rise.

        inflation:
            The relative rise of the home prices.

        export_elasticity:
            The price elasticity of the exports.

        import_elasticity:
            The price elasticity of the imports.

        floating:
            Whether the exchange rate floats, or is fixed as in the Eurozone.

        demand:
            The private domestic demand, consumption and investment.

        government:
            The government spending.

        world_price:
            The world price level.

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
        - Hamill and Gilbert 2016

    Examples:
        >>> from skcomplex.systems.economics.macroeconomics import ExchangeRatesSystem
        >>> round(ExchangeRatesSystem().prepare().system_.elements[0].E, 3)
        0.885
    """

    _horizon = np.arange(3.0)

    _topics = ('international trade', 'exchange rate', 'discrete map')

    @staticmethod
    def _get_home_price(s: SimpleNamespace) -> Expression:
        """Return the home price after the rise."""
        price: Expression = s.home_price * (1 + s.inflation)
        return price

    @staticmethod
    def _exchange_rate(s: SimpleNamespace) -> Expression:
        """Return the rate that balances the currency market when it floats.

        It balances the market at the current volumes, and otherwise it is the rate. It reads the world price of the
        imports and the home price and the inflation of the price rise, where they live.
        """
        home, rise = s.target, s.PH_adjustment
        balancing = home.M * s.M_adjustment.world_price / (home.X * rise.home_price * (1 + rise.inflation))
        rate: Expression = where(s.floating > 0, balancing, home.E)
        return rate

    @staticmethod
    def _get_exports(s: SimpleNamespace) -> Expression:
        """Return the export volume.

        It responds to the World price of the exports with a constant elasticity.
        """
        home = s.target
        volume: Expression = s.exports * (1 + s.export_elasticity * (home.PH * home.E / s.export_price - 1))
        return volume

    @staticmethod
    def _get_imports(s: SimpleNamespace) -> Expression:
        """Return the import volume.

        It responds to the home price of the imports with a constant elasticity.
        """
        home = s.target
        volume: Expression = s.imports * (1 + s.import_elasticity * (s.world_price / (home.E * s.import_price) - 1))
        return volume

    def __init__(
        self,
        *,
        exports: float = 32.0,
        imports: float = 34.0,
        home_price: float = 1.2,
        inflation: float = 0.1,
        export_elasticity: float = -1.0,
        import_elasticity: float = -1.0,
        floating: bool = True,
        demand: float = 52.0,
        government: float = 50.0,
        world_price: float = 1.0,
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
        self.exports = exports
        self.imports = imports
        self.home_price = home_price
        self.inflation = inflation
        self.export_elasticity = export_elasticity
        self.import_elasticity = import_elasticity
        self.floating = floating
        self.demand = demand
        self.government = government
        self.world_price = world_price

    def _get_adjustments(self, rate: float) -> list[Interaction]:
        """Return the maps of the home price, the exchange rate, and the trade volumes, and the spending.

        There is one map of each at every stage, and the balanced start sets the prices of the exports and the imports
        from the exchange rate `rate`. Every parameter lives on one map, and the map of the exchange rate reads the
        prices of the others as `s.<label>.<name>`. The spending has no laws and holds the import share, the demand, and
        the government spending that the observables read.
        """
        return [
            Interaction(
                'PH_adjustment',
                roles={'target': 'home'},
                params={'home_price': self.home_price, 'inflation': self.inflation},
                laws=lambda s: [UpdateLaw(s.target.PH, self._get_home_price(s))],
            ),
            Interaction(
                'E_adjustment',
                roles={'target': 'home'},
                params={'floating': float(self.floating)},
                laws=lambda s: [UpdateLaw(s.target.E, self._exchange_rate(s))],
            ),
            Interaction(
                'X_adjustment',
                roles={'target': 'home'},
                params={
                    'exports': self.exports,
                    'export_price': self.home_price * rate,
                    'export_elasticity': self.export_elasticity,
                },
                laws=lambda s: [UpdateLaw(s.target.X, self._get_exports(s))],
            ),
            Interaction(
                'M_adjustment',
                roles={'target': 'home'},
                params={
                    'imports': self.imports,
                    'import_price': self.world_price / rate,
                    'import_elasticity': self.import_elasticity,
                    'world_price': self.world_price,
                },
                laws=lambda s: [UpdateLaw(s.target.M, self._get_imports(s))],
            ),
            Interaction(
                'spending',
                roles={'target': 'home'},
                params={
                    'import_share': self.imports / (self.demand + self.government + self.exports - self.imports),
                    'demand': self.demand,
                    'government': self.government,
                },
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rate = self.imports * self.world_price / (self.exports * self.home_price)
        home = TradingEconomyElement(
            'home',
            E=rate,
            X=self.exports,
            M=self.imports,
            PH=self.home_price,
        )

        return System(self.label, elements=[home], interactions=self._get_adjustments(rate))
