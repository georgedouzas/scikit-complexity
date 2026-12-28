"""
# Linear-quadratic cell survival

The surviving fraction of cells after a dose `D` is `exp(-alpha D - beta G D^2)`, a shoulder on a logarithmic plot,
where the Lea-Catcheside factor `G` holds the repair of sublethal damage. Splitting a dose into fractions spares the
quadratic
term, and 30 fractions of 2 Gy at `alpha / beta = 10` give the biologically effective dose of 72 Gy.
"""

# %%
# The system solves its three equations once, for 30 fractions of 2 Gy, in one frame.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import StaticLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import sweep
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class LinearQuadraticSurvivalElement(Element):
    """Irradiated cells, with their surviving fraction, Lea-Catcheside factor, effective dose, and dose.

    Args:
        label:
            The label of the cells.

        survival:
            The initial guess of the surviving fraction, which the equations replace.

        protraction:
            The initial guess of the Lea-Catcheside factor, which the equations replace.

        effective_dose:
            The initial guess of the biologically effective dose, which the equations replace.
    """

    def __init__(
        self,
        label: str,
        *,
        survival: float = 1.0,
        protraction: float = 1.0,
        effective_dose: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.survival = survival
        self.protraction = protraction
        self.effective_dose = effective_dose


class LinearQuadraticSurvivalInteraction(Interaction):
    """Linear-quadratic survival, Lea-Catcheside factor, and effective dose of irradiated cells.

    The survival is `S = exp(-alpha D - beta G D^2)`, where `D` is the total dose. The Lea-Catcheside factor of `n`
    fractions, each delivered at a constant rate in a time `T` with repair at the rate `mu`, far enough apart to repair
    between them, is `G = 2 (mu T - 1 + exp(-mu T)) / (n (mu T)^2)`, which tends to `1 / n` as `T` tends to 0. The
    biologically effective dose is `BED = D (1 + G D beta / alpha)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells, whose values are `survival`, `protraction`, and `effective_dose`.

        alpha:
            The linear coefficient, per Gy.

        beta:
            The quadratic coefficient, per Gy squared.

        dose:
            The total dose, in Gy.

        fractions:
            The number of fractions.

        repair_rate:
            The rate of repair of sublethal damage, per hour.

        delivery_time:
            The time to deliver one fraction, in hours.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.3,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.03,
        dose: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        fractions: Annotated[float, RealSet.closed_open(1, oo)] = 1.0,
        repair_rate: Annotated[float, RealSet.open(0, oo)] = 0.46,
        delivery_time: Annotated[float, RealSet.open(0, oo)] = 1e-3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta
        self.dose = dose
        self.fractions = fractions
        self.repair_rate = repair_rate
        self.delivery_time = delivery_time

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the equations of the Lea-Catcheside factor, the survival, and the biologically effective dose.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context.get_value(self.target)
        repaired = context.get_value('repair_rate') * context.get_value('delivery_time')
        protraction = 2 * (repaired - 1 + exp(-repaired)) / (context.get_value('fractions') * repaired**2)
        self.laws_ = [
            StaticLaw(constraint=s.protraction == protraction, over=s.protraction),
            StaticLaw(
                constraint=s.survival
                == exp(
                    -context.get_value('alpha') * context.get_value('dose')
                    - context.get_value('beta') * protraction * context.get_value('dose') ** 2,
                ),
                over=s.survival,
            ),
            StaticLaw(
                constraint=s.effective_dose
                == context.get_value('dose')
                * (
                    1 + protraction * context.get_value('dose') * context.get_value('beta') / context.get_value('alpha')
                ),
                over=s.effective_dose,
            ),
        ]


class LQCellSurvivalSystem(BaseSystem):
    """The linear-quadratic survival of cells after a total dose.

    It comes with its biologically effective dose.

    The survival is `exp(-alpha D - beta G D^2)` (Padmanabhan et al. 2021 Eqs. 6.6-6.8), and the Lea-Catcheside factor
    `G` holds the repair between and during fractions. A `sweep` of the dose gives the survival
    curve, and 30 fractions of 2 Gy at `alpha / beta = 10` give the biologically effective dose of 72 Gy. The system has
    the states `cells.survival`, `cells.protraction`, and `cells.effective_dose`.

    Args:
        dose:
            The total dose, in Gy.

        fractions:
            The number of fractions.

        alpha:
            The linear coefficient, per Gy.

        beta:
            The quadratic coefficient, per Gy squared.

        repair_rate:
            The rate of repair of sublethal damage, per hour.

        delivery_time:
            The time to deliver one fraction, in hours.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Fowler 1989
    """

    _topics = ('radiotherapy', 'static', 'dose response')

    def __init__(
        self,
        *,
        dose: float = 2.0,
        fractions: float = 1.0,
        alpha: float = 0.3,
        beta: float = 0.03,
        repair_rate: float = 0.46,
        delivery_time: float = 0.001,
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
        self.dose = dose
        self.fractions = fractions
        self.alpha = alpha
        self.beta = beta
        self.repair_rate = repair_rate
        self.delivery_time = delivery_time

    def _build_system(self) -> System:
        """Return the system of the linear-quadratic survival of cells after a total dose."""
        cells = LinearQuadraticSurvivalElement('cells')
        survival = LinearQuadraticSurvivalInteraction(
            'survival',
            target='cells',
            alpha=self.alpha,
            beta=self.beta,
            dose=self.dose,
            fractions=self.fractions,
            repair_rate=self.repair_rate,
            delivery_time=self.delivery_time,
        )
        return System(
            self.label,
            components=[cells, survival],
        )


SYSTEM = 'lq_cell_survival'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = LQCellSurvivalSystem(dose=60.0, fractions=30.0).prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Survival against the dose
# -------------------------
# A `sweep` varies the total dose of one fraction and of 10 fractions, one static run per value. Fractions turn
# the curve into a nearly straight line of slope `alpha`, so the same dose kills far fewer cells.


def survival(fractions: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the doses and the surviving fractions of a number of fractions."""
    bounds = {'dose': np.linspace(0.0, 20.0, 21).tolist(), 'fractions': [fractions]}
    scoring = {'survival': lambda trajectory: float(np.ravel(trajectory.get_values('cells.survival')[0])[0])}
    result = sweep(LQCellSurvivalSystem, bounds, scoring=scoring, horizon=1.0)
    return result['param_dose'], result['score_survival']


fig, ax = plt.subplots(figsize=(7, 4))
for fractions in (1.0, 10.0):
    doses, surviving = survival(fractions)
    ax.semilogy(doses, surviving, 'o-', label=f'{fractions:.0f} fractions')
ax.set_xlabel('total dose D (Gy)')
ax.set_ylabel('surviving fraction')
ax.set_title('Fractionation spares the quadratic term')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. 30 fractions of 2 Gy give the biologically effective dose of 72
# Gy, the protraction factor tends to 1 for an acute dose, and the survival follows the closed form.

check_system(LQCellSurvivalSystem(dose=60.0, fractions=30.0))


def _first(path):
    """Return the scorer that gives the value of a path at the first frame."""
    return lambda run: np.ravel(run.get_values(path)[0])


built = LQCellSurvivalSystem(dose=60.0, fractions=30.0, alpha=0.3, beta=0.03, delivery_time=1e-3).prepare().system_
run = built.prepare().simulate(horizon=1.0)
assert len(run.times) == 1
assert abs(run.get_values('cells.effective_dose')[0] - 72.0) < 1e-2

result = sweep(
    LQCellSurvivalSystem,
    {'delivery_time': [10.0, 1.0, 0.1, 1e-3]},
    scoring={'protraction': _first('cells.protraction')},
    horizon=1.0,
)
protraction = result['score_protraction'].ravel()
assert np.all(np.diff(protraction) > 0)
assert abs(protraction[-1] - 1.0) < 1e-3

doses = [0.0, 1.0, 2.0, 5.0, 10.0]
result = sweep(LQCellSurvivalSystem, {'dose': doses}, scoring={'survival': _first('cells.survival')}, horizon=1.0)
expected = np.exp(-0.3 * np.array(doses) - 0.03 * np.array(doses) ** 2)
np.testing.assert_allclose(result['score_survival'].ravel(), expected, rtol=1e-3)
