"""
# Barter

Prisoners of war with random Red Cross parcels of chocolate and cigarettes barter in random pairs, and the price of
cigarettes in chocolate, scattered at first, settles on one value. Two barterers alone trade to the contract curve of
their Edgeworth box, where neither can gain without the other losing.
"""

# %%
# A hundred prisoners hold 1 to 9 bars of chocolate and 2 to 8 packs of cigarettes and weigh chocolate from 0.3 to
# 0.6 in their Cobb-Douglas tastes. Every step a matching law pairs them at random, and every pair trades small
# quantities at the geometric mean of their marginal rates of substitution while both gain. The blueprint shows the
# mean price of cigarettes in chocolate over the trades of every step, which settles as the trades go on.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.exchange import ExchangeInteraction, cobb_douglas
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MesaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state

GOODS = ('chocolate', 'cigarettes')
EDGEWORTH_BARTERERS = 2


def _get_utility(s: SimpleNamespace) -> float:
    """Return the logarithm of the Cobb-Douglas utility of a barterer, with its weights held by the exchange."""
    return cobb_douglas(s, GOODS, (s.exchange.first_weight, s.exchange.second_weight))


OBSERVABLES = (
    Observable('utility', _get_utility, group='barterers', kind='mean'),
    *(Observable(good, group='barterers', variable=good, kind='sum') for good in GOODS),
)


def contract_curve(
    chocolate: npt.ArrayLike,
    first_weight: float,
    second_weight: float,
    total_chocolate: float,
    total_cigarettes: float,
) -> npt.NDArray[np.float64]:
    """Return the cigarettes of the first of two barterers on the contract curve.

    They are given its chocolate. On the contract curve of two Cobb-Douglas barterers the marginal rates of substitution
    are equal, `a y / ((1 - a) x) = b (Y - y) / ((1 - b) (X - x))`, where `a` and `b` are the weights of chocolate, `x`
    and `y` the chocolate and cigarettes of the first barterer, and `X` and `Y` the totals.

    Args:
        chocolate:
            The chocolate of the first barterer.

        first_weight:
            The weight of chocolate of the first barterer.

        second_weight:
            The weight of chocolate of the second barterer.

        total_chocolate:
            The total chocolate of both.

        total_cigarettes:
            The total cigarettes of both.

    Returns:
        cigarettes:
            The cigarettes of the first barterer on the contract curve.
    """
    x = np.asarray(chocolate, dtype=float)
    a, b = first_weight, second_weight
    return b * (1 - a) * x * total_cigarettes / (a * (1 - b) * (total_chocolate - x) + b * (1 - a) * x)


class BartererElement(Element):
    """Barterer who holds chocolate and cigarettes.

    It values them with Cobb-Douglas weights, which the exchange holds.

    Args:
        label:
            The label of the agent or group.

        chocolate:
            The holding of chocolate.

        cigarettes:
            The holding of cigarettes.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'chocolate'})

    def __init__(
        self,
        label: str,
        *,
        chocolate: Annotated[object, RealSet.closed_open(0, oo)] = 5.0,
        cigarettes: Annotated[object, RealSet.closed_open(0, oo)] = 5.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.chocolate = chocolate
        self.cigarettes = cigarettes


class BarterSystem(BaseSystem):
    """Barter of chocolate and cigarettes.

    It happens in an Edgeworth box of two barterers or among many prisoners. Every step the barterers are paired at
    random, and every pair trades small quantities of one good for the other at the geometric mean of their marginal
    rates of substitution while both gain, so the totals of both goods are unchanged. Two barterers with the given
    endowments and weights of chocolate trade within the Edgeworth box until no trade improves both, which is a point of
    the contract curve, where their marginal rates of substitution are equal. More barterers are prisoners of war who
    receive random Red Cross parcels and random tastes, and their trades settle on a common price, as Radford (1945)
    observed (Hamill and Gilbert 2016 ch. 5).

    The system has the group `barterers` and the exchange `exchange`, whose reporters are the price of cigarettes in
    chocolate `exchange.price`, its `exchange.dispersion`, and `exchange.volume`.

    Args:
        n_barterers:
            The number of barterers, 2 for the Edgeworth box.

        chocolate:
            The chocolate of the two barterers of the Edgeworth box, and the range of the parcels of more barterers.

        cigarettes:
            The cigarettes of the two barterers of the Edgeworth box, and the range of the parcels of more
            barterers.

        weights:
            The weights of chocolate of the two barterers of the Edgeworth box, and the range of the weights of more
            barterers.

        quantity:
            The quantity of the bought good in every trade.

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
        ValueError:
            There are fewer than two barterers.

    References:
        - Hamill and Gilbert 2016 ch. 5
        - Radford 1945
    """

    _topics = ('market', 'agents', 'barter', 'Edgeworth box', 'contract curve')

    def __init__(
        self,
        *,
        n_barterers: int = 2,
        chocolate: tuple[float, float] = (9.0, 1.0),
        cigarettes: tuple[float, float] = (2.0, 8.0),
        weights: tuple[float, float] = (0.6, 0.3),
        quantity: float = 0.02,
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
        self.n_barterers = n_barterers
        self.chocolate = chocolate
        self.cigarettes = cigarettes
        self.weights = weights
        self.quantity = quantity

    def _check(self) -> None:
        """Raise an error for a number of barterers the system cannot take.

        Raises:
            ValidationError:
                There are fewer than two barterers, named in the message.
        """
        super()._check()
        if self.n_barterers < EDGEWORTH_BARTERERS:
            error_msg = f'The n_barterers of the system {self.label!r} must be at least two, not {self.n_barterers!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        if self.n_barterers == EDGEWORTH_BARTERERS:
            holdings: dict[str, list[float] | npt.NDArray[np.float64]] = {
                'chocolate': list(self.chocolate),
                'cigarettes': list(self.cigarettes),
            }
            shares = np.asarray(self.weights, dtype=float)
        else:
            holdings = {
                'chocolate': rng.uniform(min(self.chocolate), max(self.chocolate), self.n_barterers),
                'cigarettes': rng.uniform(min(self.cigarettes), max(self.cigarettes), self.n_barterers),
            }
            shares = rng.uniform(min(self.weights), max(self.weights), self.n_barterers)
        barterers = BartererElement('barterers', **holdings, n_members=self.n_barterers)
        return System(
            self.label,
            elements=[barterers],
            interactions=[
                ExchangeInteraction(
                    'exchange',
                    target='barterers',
                    goods=GOODS,
                    quantity=self.quantity,
                    first_weight=shares,
                    second_weight=1 - shares,
                ),
            ],
            solver=MesaSolver(phases={'trade': {}}),
        )


SYSTEM = 'barter'
A, B = 0.6, 0.3


whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters/exchange.price',
        name='price of cigarettes in chocolate',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = BarterSystem(n_barterers=100, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=30)

# %%
# The contract curve of the Edgeworth box
# ---------------------------------------
# Two barterers with weights of chocolate `a = 0.6` and `b = 0.3` share 10 bars and 10 packs. Barter stops where their
# marginal rates of substitution are equal, so every final allocation should lie on the contract curve
# `y = b (1 - a) x Y / (a (1 - b) (X - x) + b (1 - a) x)`, within the quantity of one trade, whatever the endowment.
# Among the prisoners the spread of the logarithm of the price should fall toward zero.

fig, (box, spread) = plt.subplots(1, 2, figsize=(11, 4.5))
chocolate = np.linspace(0.05, 9.95, 200)
box.plot(chocolate, contract_curve(chocolate, A, B, 10.0, 10.0), color='black', label='contract curve')
rng = np.random.default_rng(1)
for index in range(8):
    x, y = rng.uniform(1, 9, 2)
    edgeworth = BarterSystem(chocolate=(x, 10 - x), cigarettes=(y, 10 - y), weights=(A, B), random_state=0)
    final = edgeworth.prepare().simulate(horizon=2).get_agents('barterers', 2).values
    label = ('endowment', 'final allocation') if index == 0 else (None, None)
    box.plot([x, final['chocolate'][0]], [y, final['cigarettes'][0]], color='grey', lw=0.8)
    box.scatter(x, y, color='C0', label=label[0])
    box.scatter(final['chocolate'][0], final['cigarettes'][0], color='C3', label=label[1])
box.set_xlim(0, 10)
box.set_ylim(0, 10)
box.set_xlabel('chocolate of the first barterer')
box.set_ylabel('cigarettes of the first barterer')
box.set_title('Barter ends on the contract curve')
box.legend()
dispersion = trajectory.get_values('exchange.dispersion')
spread.semilogy(trajectory.times, dispersion, marker='.')
spread.set_xlabel('step')
spread.set_ylabel('standard deviation of log price')
spread.set_title('The prisoners settle on one price')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, Edgeworth barter ends on the contract curve and keeps the goods, the prices of
# many barterers converge, and the weights live on the exchange.

check_system(BarterSystem(n_barterers=100, random_state=0))

for chocolate, cigarettes, weights in [
    ((9.0, 1.0), (2.0, 8.0), (0.6, 0.3)),
    ((5.0, 5.0), (1.0, 9.0), (0.2, 0.7)),
    ((2.0, 6.0), (7.0, 3.0), (0.5, 0.5)),
]:
    simulation = (
        BarterSystem(chocolate=chocolate, cigarettes=cigarettes, weights=weights, random_state=0)
        .prepare()
        .simulate(horizon=5)
    )
    final = simulation.get_agents('barterers', 5).values
    expected = contract_curve(final['chocolate'][0], *weights, sum(chocolate), sum(cigarettes))
    assert abs(final['cigarettes'][0] - expected) < 0.02 * sum(cigarettes)
    assert np.isclose(final['chocolate'].sum(), sum(chocolate), rtol=1e-6)
    assert simulation.get_values('exchange.volume')[-1] == 0

dispersion = (
    BarterSystem(n_barterers=100, random_state=0).prepare().simulate(horizon=20).get_values('exchange.dispersion')
)
assert np.nanmean(dispersion[-5:]) < 0.1 * dispersion[1]

with expect_error(ValueError, 'at least two'):
    BarterSystem(n_barterers=1, random_state=0).prepare().simulate()

built = BarterSystem(random_state=0).prepare().system_
built.set_params(exchange__first_weight=[0.2, 0.7], exchange__second_weight=[0.8, 0.3])
final = built.prepare().simulate(horizon=5).get_agents('barterers', 5).values
assert abs(final['cigarettes'][0] - contract_curve(final['chocolate'][0], 0.2, 0.7, 10.0, 10.0)) < 0.2

pair = BarterSystem(chocolate=(4.0, 1.0), cigarettes=(1.0, 4.0), weights=(1.0, 0.0), random_state=0)
assert np.isclose(pair.prepare().simulate(horizon=0).get_values('utility')[0], np.log(4.0), rtol=1e-6)
pair.system_.set_params(exchange__first_weight=[0.0, 0.0], exchange__second_weight=[1.0, 1.0])
assert np.isclose(pair.system_.prepare().simulate(horizon=0).get_values('utility')[0], np.log(4.0) / 2, rtol=1e-6)
