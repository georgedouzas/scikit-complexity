"""
# Von Thünen land use

Around one market, every cell grows the crop that bids the highest rent `Y_i (p_i - c_i) - Y_i f_i d` at its distance
`d`. The crop with the highest yield per cell bids most near the market, and its bid falls fastest with distance, so
the land
use forms concentric rings, beyond which the land lies idle.
"""

# %%
# The system solves the crop of each of 41 x 41 cells once, drawn as an image.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, ConstraintLaw
from skcomplex.core.components.laws.utils import where
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class LandCellElement(Element):
    """Cell of a plain that grows one crop, numbered from 1, or lies idle as crop 0.

    Args:
        label:
            The label of the cell or the field.

        crop:
            The initial guess of the crop, which the equation replaces.

        distance:
            The distance from the market.

        values:
            Further values by name, or `None` for none.

        n_members:
            The number of cells, or `None` for one.

        space:
            The plain with one cell per site, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        crop: object = 0.0,
        distance: object = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.crop = crop
        self.distance = distance


class BidRentInteraction(Interaction):
    """Land use of highest bid rent.

    Crop `i` bids `Y_i (p_i - c_i) - Y_i f_i d` at the distance `d` of a market. A cell grows the crop of the highest
    positive bid, and lies idle as crop 0 when no bid is positive.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the field of cells, whose members hold `crop` and `distance`.

        yields:
            The yield `Y_i` of every crop per cell.

        prices:
            The price `p_i` of every crop at the market.

        costs:
            The cost `c_i` of every crop per unit of yield.

        rates:
            The transport rate `f_i` of every crop per unit of yield and of distance.

    Raises:
        ValidationError:
            The four sequences do not have one value per crop, raised by `prepare`.
    """

    _law_classes = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        yields: Sequence[float],
        prices: Sequence[float],
        costs: Sequence[float],
        rates: Sequence[float],
    ) -> None:
        super().__init__(label)
        self.target = target
        self.yields = yields
        self.prices = prices
        self.costs = costs
        self.rates = rates

    def _check(self) -> None:
        """Raise an error for sequences without one value per crop.

        Raises:
            ValidationError:
                The sequences have different lengths.
        """
        super()._check()
        lengths = {len(self.yields), len(self.prices), len(self.costs), len(self.rates)}
        if len(lengths) != 1:
            error_msg = (
                f'The yields, prices, costs, and rates of {self.label!r} have the lengths {sorted(lengths)}. Give one '
                'value per crop.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [self._get_equation(context)]

    def _get_equation(self, s: SimpleNamespace) -> ConstraintLaw:
        """Return the equation of the crop of highest bid of a cell."""
        crop, best = SR(0), SR(0)
        crops = zip(self.yields, self.prices, self.costs, self.rates, strict=True)
        for index, (yield_, price, cost, rate) in enumerate(crops, start=1):
            bid = yield_ * (price - cost) - yield_ * rate * s.target.distance
            crop, best = where(bid > best, index, crop), where(bid > best, bid, best)
        return ConstraintLaw(s.target.crop == crop, target=s.target.crop)


class VonThunenSystem(BaseSystem):
    """A square plain around one market at its centre.

    Every cell grows the crop of highest bid rent. A crop of a high yield per cell bids most near the market, and its
    bid falls fastest with distance, so the land use forms concentric rings whose boundaries lie where the bids of
    neighbouring crops are equal (Giordano 2024 §7). The system has the states `plain.crop` and `plain.distance`.

    Args:
        shape:
            The number of rows and columns of cells of the plain, one unit of distance each.

        yields:
            The yield of every crop per cell.

        prices:
            The price of every crop at the market.

        costs:
            The cost of every crop per unit of yield.

        rates:
            The transport rate of every crop per unit of yield and of distance.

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
        - Giordano 2024, arXiv 2407.02181
        - von Thünen 1826
    """

    _topics = ('land use', 'bid rent', 'static', 'lattice')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (41, 41),
        yields: Sequence[float] = (4.0, 2.0, 1.0),
        prices: Sequence[float] = (3.0, 3.0, 3.5),
        costs: Sequence[float] = (1.0, 0.5, 0.5),
        rates: Sequence[float] = (0.2, 0.2, 0.2),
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
        self.shape = shape
        self.yields = yields
        self.prices = prices
        self.costs = costs
        self.rates = rates

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        shape = tuple(self.shape)
        rows, columns = np.indices(shape)
        distance = np.hypot(rows - (shape[0] - 1) / 2, columns - (shape[1] - 1) / 2)
        plain = LandCellElement('plain', distance=distance, space=LatticeSpace(shape))
        bid = BidRentInteraction(
            'bid',
            target='plain',
            yields=self.yields,
            prices=self.prices,
            costs=self.costs,
            rates=self.rates,
        )
        return System(self.label, elements=[plain], interactions=[bid])


SYSTEM = 'von_thunen'

system = VonThunenSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Rings against the transport rate of the inner crop
# --------------------------------------------------
# A `sweep` varies the transport rates. A higher rate of the first crop lowers its bid faster, so its ring
# shrinks, while the second crop takes the land it gives up.

rates = [(0.2, 0.2, 0.2), (0.25, 0.2, 0.2), (0.3, 0.2, 0.2)]
scoring = {'crop': lambda trajectory: trajectory.get_values('plain.crop')[0]}
result = sweep(VonThunenSystem(), {'rates': rates}, scoring=scoring, horizon=1.0)
crops = result['score_crop']
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
for ax, rate, crop in zip(axes, rates, crops, strict=True):
    ax.imshow(crop.reshape(41, 41), cmap='viridis', vmin=0, vmax=3)
    ax.set_title(f'f_1 = {rate[0]}: {np.sum(crop == 1):.0f} cells of crop 1')
    ax.set_axis_off()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, the land use forms rings whose boundaries lie where the bids of neighbouring
# crops are equal, and a higher transport rate of a crop shrinks its ring.

check_system(VonThunenSystem())

YIELDS = (4.0, 2.0, 1.0)
MARGINS = (2.0, 2.5, 3.0)
RATES = (0.2, 0.2, 0.2)


def _land_use(rates=RATES):
    """Return the crop and the distance of every cell of the default plain at given transport rates."""
    land = VonThunenSystem(rates=rates).prepare().simulate(horizon=1.0)
    return land.get_values('plain.crop')[0].ravel(), land.get_values('plain.distance')[0].ravel()


crop, distance = _land_use()
grown = crop > 0
order = np.argsort(distance[grown])
assert np.all(np.diff(crop[grown][order]) >= 0)
assert np.all(distance[~grown] > distance[grown].max())
for first in range(2):
    bids = YIELDS[first] * MARGINS[first] - YIELDS[first + 1] * MARGINS[first + 1]
    boundary = bids / (YIELDS[first] * RATES[first] - YIELDS[first + 1] * RATES[first + 1])
    inner, outer = distance[crop == first + 1].max(), distance[crop == first + 2].min()
    assert abs(inner - boundary) < 1.0
    assert abs(outer - boundary) < 1.0

faster, _ = _land_use((0.3, 0.2, 0.2))
assert np.sum(faster == 1) < np.sum(crop == 1)
