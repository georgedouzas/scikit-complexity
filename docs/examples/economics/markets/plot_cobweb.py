"""
# Cobweb

Producers decide their supply on the previous price, and the price then clears the market against demand. The price
overshoots the equilibrium in alternate directions, and the oscillation dies out when supply is less sensitive to the
price than demand, the cobweb theorem of Ezekiel.
"""

# %%
# Demand is `a - b p` and supply is `c + d p_prev`, so the price follows the map `p' = (a - c - d p) / b` with the
# equilibrium `p* = (a - c) / (b + d) = 2.5`. With `b = 2` and `d = 1.6` the oscillation is slowly damped. The blueprint
# shows the price over thirty periods.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class MarketElement(Element):
    """Market of one good described by its price.

    Args:
        label:
            The label of the market.

        price:
            The initial price.
    """

    def __init__(
        self,
        label: str,
        *,
        price: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.price = price


class CobwebInteraction(Interaction):
    """Cobweb system, where supply reacts to the previous price.

    Demand clears the market. Demand is `a - b * price` and supply is `c + d * previous price`, so the next price is
    `(a - c - d * price) / b`, a map of the state `price` of the market.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the market.

        a:
            The demand intercept.

        b:
            The demand slope.

        c:
            The supply intercept.

        d:
            The supply slope.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'market',
        a: float = 10.0,
        b: Annotated[float, RealSet.open(0, oo)] = 2.0,
        c: float = 1.0,
        d: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next price `(a - c - d * price) / b`, at which demand buys the supply of the last price.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        s = context
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.price'),
                update=(s.get_value('a') - s.get_value('c') - s.get_value('d') * s.get_value(f'{self.target}.price'))
                / s.get_value('b'),
            ),
        ]


class CobwebSystem(BaseSystem):
    """A market whose price converges to or oscillates around equilibrium.

    Supply lags the price. The system has the market `market`.

    Args:
        price:
            The initial price.

        a:
            The demand intercept.

        b:
            The demand slope.

        c:
            The supply intercept.

        d:
            The supply slope.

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
        - Ezekiel 1938
    """

    _topics = ('market', 'discrete map')

    def __init__(
        self,
        *,
        price: float = 1.0,
        a: float = 10.0,
        b: float = 2.0,
        c: float = 1.0,
        d: float = 1.0,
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
        self.price = price
        self.a = a
        self.b = b
        self.c = c
        self.d = d

    def _build_system(self) -> System:
        """Return the system of the market and its cobweb."""
        return System(
            self.label,
            components=[
                MarketElement('market', price=self.price),
                CobwebInteraction('cobweb', target='market', a=self.a, b=self.b, c=self.c, d=self.d),
            ],
        )


SYSTEM = 'cobweb'
A, B, C = 10.0, 2.0, 1.0

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    CobwebSystem(price=1.0, a=A, b=B, c=C, d=1.6).prepare().simulate(horizon=np.arange(31), observers=[observer])
)

# %%
# Cobweb diagram and the cobweb theorem
# -------------------------------------
# The price alternates around `p*`, and its distance from `p*` is multiplied by `-d / b` every period. The deviation
# should therefore shrink geometrically for `d < b`, stay constant for `d = b`, and grow for `d > b`, along the lines
# `(d / b)^t`.


def prices(d, until=30):
    """Return the prices of a cobweb market with supply slope `d`."""
    return CobwebSystem(price=1.0, a=A, b=B, c=C, d=d).prepare().simulate(horizon=until).get_values('market.price')


price = trajectory.get_values('market.price')
grid = np.linspace(0.5, 5.0, 2)
fig, (cobweb, theorem) = plt.subplots(1, 2, figsize=(10, 4))
cobweb.plot(grid, (A - C - 1.6 * grid) / B, color='C0', label='price map')
cobweb.plot(grid, grid, color='grey', linestyle=':', label='p\' = p')
corners = np.repeat(price, 2)
cobweb.plot(corners[:-1], corners[1:], color='C1', lw=0.8, label='trajectory')
cobweb.set_xlabel('price p')
cobweb.set_ylabel('next price p\'')
cobweb.set_title('Cobweb diagram for d = 1.6')
cobweb.legend()
times = np.arange(31)
for d, color in ((1.0, 'C0'), (2.0, 'C2'), (2.2, 'C3')):
    equilibrium = (A - C) / (B + d)
    theorem.semilogy(times, np.abs(prices(d) - equilibrium), 'o', ms=3, color=color, label=f'd / b = {d / B:.1f}')
    theorem.semilogy(times, abs(1.0 - equilibrium) * (d / B) ** times, color=color, lw=0.8)
theorem.set_xlabel('period t')
theorem.set_ylabel('|p - p*|')
theorem.set_title('The deviation scales as (d / b)^t')
theorem.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and a market with `d < b` converges to the equilibrium `(a - c) / (b + d)`.

check_system(CobwebSystem(price=1.0, a=A, b=B, c=C, d=1.6))

a, b, c, d = 10.0, 2.0, 1.0, 1.0
converging = System(
    components=[MarketElement('m', price=1.0), CobwebInteraction('c', target='m', a=a, b=b, c=c, d=d)],
)
assert np.isclose(converging.prepare().simulate(horizon=60).get_values('m.price')[-1], (a - c) / (b + d))
