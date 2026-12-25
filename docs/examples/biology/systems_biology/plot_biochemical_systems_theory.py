"""
# Power-law systems of biochemical systems theory

An unbranched pathway whose end product inhibits its supply, written as an S-system, relaxes to the steady state that
the linear equations in the logarithms of the concentrations predict.
"""

# %%
# The example builds `BiochemicalSystemsTheorySystem`. The pathway `X1 -> X2 -> X3` has power-law fluxes, and `X3`
# inhibits the supply of `X1` with a kinetic order of -0.5. The observer saves every frame of the 20 time units with the
# default blueprint, whose primary view is the time series of the three concentrations.

import math
from collections.abc import Mapping, Sequence
from math import prod
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression

from shared.biology.kinetics import SpeciesElement
from shared.checks import check_system
from skcomplex.components.interactions import BaseInteraction, Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

PATHWAY_ALPHA = (2.0, 1.0, 1.0)


PATHWAY_BETA = (1.0, 1.0, 1.0)


PATHWAY_G = ((0.0, 0.0, -0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0))


PATHWAY_H = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))


PATHWAY_STOICHIOMETRY = ((1.0, -1.0, 0.0, 0.0), (0.0, 1.0, -1.0, 0.0), (0.0, 0.0, 1.0, -1.0))


PATHWAY_GAMMA = (2.0, 1.0, 1.0, 1.0)


BST_FORMS = ('s-system', 'gma')


PATHWAY_ORDERS = ((0.0, 0.0, -0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))


class GeneralizedMassActionInteraction(Interaction):
    """Rates of a biochemical system in the generalized mass action form.

    The form is that of biochemical systems theory.

    Flux `j` is the power law `v_j = gamma_j prod_k x_k^f_jk`, and species `i` changes as `dx_i/dt = sum_j s_ij v_j`.
    The kinetic orders `f_jk` are real numbers, negative for inhibition.

    Args:
        label:
            The label of the interaction.

        species:
            The paths of the species, in the order of the rows of the stoichiometry.

        stoichiometry:
            The stoichiometric coefficient `s_ij` of every species in every flux, one row per species.

        gamma:
            The rate constant of every flux.

        orders:
            The kinetic order `f_jk` of every species in every flux, one row per flux.

    Raises:
        ValidationError:
            The matrices do not have one row per flux or species and one entry per species or flux.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        species: tuple[Role, ...],
        stoichiometry: Sequence[Sequence[float]] = ((0.0,),),
        gamma: Sequence[float] = (0.0,),
        orders: Sequence[Sequence[float]] = ((0.0,),),
    ) -> None:
        super().__init__(label)
        self.species = species
        self.stoichiometry = stoichiometry
        self.gamma = gamma
        self.orders = orders

    def _get_power_product(self, values: Sequence[Expression], orders: Sequence[float]) -> Expression:
        """Return the product `prod_k x_k^f_k` of the values raised to their kinetic orders.

        Zero orders are left out.
        """
        return prod((value**order for value, order in zip(values, orders, strict=True) if order), start=SR(1))

    def _check_shape(self, name: str, matrix: Sequence[Sequence[float]], rows: int, columns: int) -> None:
        """Raise an error unless the matrix argument `name` has the given shape.

        The shape is the given numbers of rows and columns.
        """
        if len(matrix) == rows and all(len(row) == columns for row in matrix):
            return
        error_msg = (
            f'The matrix {name} of {self.label!r} must have {rows} rows of {columns} entries, one row per flux or '
            'species.'
        )
        raise ValidationError(error_msg)

    def _check_matrices(self) -> None:
        """Raise an error for a stoichiometry or kinetic orders of the wrong shape.

        They must match the species and the fluxes.
        """
        self._check_shape('stoichiometry', self.stoichiometry, len(self.species), len(self.gamma))
        self._check_shape('orders', self.orders, len(self.gamma), len(self.species))

    def _get_fluxes(self, s: SimpleNamespace, values: Sequence[Expression]) -> list[Expression]:
        """Return the power-law fluxes `gamma_j prod_k x_k^f_jk`."""
        return [rate * self._get_power_product(values, row) for rate, row in zip(self.gamma, self.orders, strict=True)]

    def _get_stoichiometry(self) -> Sequence[Sequence[float]]:
        """Return the stoichiometric coefficient of every species in every flux.

        There is one row per species.
        """
        return self.stoichiometry

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The matrices do not have one row per flux or species and one entry per species or flux.
        """
        super()._check()
        self._check_matrices()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum of the power-law fluxes of every species.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        values = [item.x for item in s.species]
        fluxes = self._get_fluxes(s, values)
        self.laws_ = [
            DynamicLaw(
                target=value,
                rate=sum((c * flux for c, flux in zip(row, fluxes, strict=True) if c), start=SR(0)),
            )
            for value, row in zip(values, self._get_stoichiometry(), strict=True)
        ]


class SSystemInteraction(GeneralizedMassActionInteraction):
    """Rates of a biochemical system in the S-system form.

    The form is that of biochemical systems theory.

    Every species has one aggregated production and one aggregated degradation, both power laws:
    `dx_i/dt = alpha_i prod_j x_j^g_ij - beta_i prod_j x_j^h_ij`. It is the generalized mass action form with two
    fluxes per species.

    Args:
        label:
            The label of the interaction.

        species:
            The paths of the species.

        alpha:
            The rate constant of the production of every species.

        beta:
            The rate constant of the degradation of every species.

        g:
            The kinetic orders of the productions, one row per species.

        h:
            The kinetic orders of the degradations, one row per species.

    Raises:
        ValidationError:
            The kinetic orders do not have one row and one column per species.
    """

    def __init__(
        self,
        label: str,
        *,
        species: tuple[Role, ...],
        alpha: Sequence[float] = (),
        beta: Sequence[float] = (),
        g: Sequence[Sequence[float]] = ((0.0,),),
        h: Sequence[Sequence[float]] = ((0.0,),),
    ) -> None:
        super().__init__(label, species=species)
        self.alpha = alpha
        self.beta = beta
        self.g = g
        self.h = h

    def _check_matrices(self) -> None:
        """Raise an error for kinetic orders without one row and one column per species."""
        self._check_shape('g', self.g, len(self.species), len(self.species))
        self._check_shape('h', self.h, len(self.species), len(self.species))

    def _get_fluxes(self, s: SimpleNamespace, values: Sequence[Expression]) -> list[Expression]:
        """Return the production and the degradation flux of every species, in turn."""
        return [
            flux
            for alpha, beta, g, h in zip(s.alpha, s.beta, self.g, self.h, strict=True)
            for flux in (alpha * self._get_power_product(values, g), beta * self._get_power_product(values, h))
        ]

    def _get_stoichiometry(self) -> Sequence[Sequence[float]]:
        """Return the coefficients of every species in its production and degradation.

        The coefficient is 1 in its production and -1 in its degradation.
        """
        size = len(self.species)
        return [
            [1.0 if flux == 2 * row else -1.0 if flux == 2 * row + 1 else 0.0 for flux in range(2 * size)]
            for row in range(size)
        ]


class BiochemicalSystemsTheorySystem(BaseSystem):
    """A biochemical system of power-law rates.

    It takes the S-system or the generalized mass action form.

    The S-system form gives every species one production and one degradation, `dx_i/dt = alpha_i prod_j x_j^g_ij -
    beta_i prod_j x_j^h_ij`. The generalized mass action form sums power-law fluxes, `dx_i/dt = sum_j s_ij gamma_j
    prod_k x_k^f_jk`. The book states only the two forms. The default is a choice, an unbranched pathway `X1 -> X2 ->
    X3` whose end product inhibits the supply of `X1`, written in both forms with the same rates, `dX1/dt = 2 X3^-0.5 -
    X1^0.5`, `dX2/dt = X1^0.5 - X2^0.5`, and `dX3/dt = X2^0.5 - X3^0.5`. The steady state of an S-system solves the
    linear system `(g - h) log x = log(beta / alpha)`, here `x = (2, 2, 2)`. The system has the concentrations `X1.x`,
    `X2.x`, and so on.

    Args:
        x:
            The initial concentrations of the species.

        form:
            `'s-system'` or `'gma'`.

        alpha:
            The rate constants of the productions of the S-system.

        beta:
            The rate constants of the degradations of the S-system.

        g:
            The kinetic orders of the productions of the S-system, one row per species.

        h:
            The kinetic orders of the degradations of the S-system, one row per species.

        stoichiometry:
            The stoichiometric coefficients of the generalized mass action form, one row per species.

        gamma:
            The rate constants of the fluxes of the generalized mass action form.

        orders:
            The kinetic orders of the fluxes of the generalized mass action form, one row per flux.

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
            The form is unknown.

    References:
        - Raman 2021
        - Savageau 1976
        - Voit 2000
    """

    _topics = ('biochemical systems theory', 'power law', 'S-system', 'generalized mass action', 'ode')

    def __init__(
        self,
        *,
        x: Sequence[float] = (0.5, 1.0, 4.0),
        form: str = 's-system',
        alpha: Sequence[float] = PATHWAY_ALPHA,
        beta: Sequence[float] = PATHWAY_BETA,
        g: Sequence[Sequence[float]] = PATHWAY_G,
        h: Sequence[Sequence[float]] = PATHWAY_H,
        stoichiometry: Sequence[Sequence[float]] = PATHWAY_STOICHIOMETRY,
        gamma: Sequence[float] = PATHWAY_GAMMA,
        orders: Sequence[Sequence[float]] = PATHWAY_ORDERS,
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
        self.x = x
        self.form = form
        self.alpha = alpha
        self.beta = beta
        self.g = g
        self.h = h
        self.stoichiometry = stoichiometry
        self.gamma = gamma
        self.orders = orders

    def _check(self) -> None:
        """Raise an error for an unknown form of the rates.

        Raises:
            ValidationError:
                The form is unknown.
        """
        super()._check()
        if self.form not in BST_FORMS:
            error_msg = (
                f'BiochemicalSystemsTheorySystem {self.label!r}: unknown form {self.form!r}. Use one of '
                f'{", ".join(BST_FORMS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a biochemical system of power-law rates."""
        species = [SpeciesElement(f'X{index}', x=float(value)) for index, value in enumerate(self.x, start=1)]
        paths = [item.label for item in species]
        if self.form == 's-system':
            rates: BaseInteraction = SSystemInteraction(
                'rates',
                species=tuple(paths),
                alpha=[float(value) for value in self.alpha],
                beta=[float(value) for value in self.beta],
                g=tuple(tuple(row) for row in self.g),
                h=tuple(tuple(row) for row in self.h),
            )
        else:
            rates = GeneralizedMassActionInteraction(
                'rates',
                species=tuple(paths),
                stoichiometry=tuple(tuple(row) for row in self.stoichiometry),
                gamma=tuple(self.gamma),
                orders=tuple(tuple(row) for row in self.orders),
            )
        return System(self.label, elements=species, interactions=[rates])


SYSTEM = 'biochemical_systems_theory'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = BiochemicalSystemsTheorySystem().prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# The steady state of an S-system
# -------------------------------
# At a steady state of `dx_i/dt = alpha_i prod_j x_j^g_ij - beta_i prod_j x_j^h_ij` the production equals the
# degradation, which is linear in `y = log x`: `(g - h) y = log(beta / alpha)`. The concentrations should approach the
# solution, `x = (2, 2, 2)`. The same pathway written in the generalized mass action form, four fluxes with the same
# rates, should give the same curves.

g = np.array([[0.0, 0.0, -0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
h = 0.5 * np.eye(3)
steady = np.exp(np.linalg.solve(g - h, np.log(np.array([1.0, 1.0, 1.0]) / np.array([2.0, 1.0, 1.0]))))
gma = BiochemicalSystemsTheorySystem(form='gma').prepare().simulate(horizon=np.arange(201) * 0.1)
fig, ax = plt.subplots(figsize=(7, 4))
for index, color in zip((1, 2, 3), ('C0', 'C1', 'C2'), strict=False):
    ax.plot(trajectory.times, trajectory.get_values(f'X{index}.x'), color=color, label=f'X{index}, S-system')
    ax.plot(gma.times, gma.get_values(f'X{index}.x'), ':', color='black')
    ax.axhline(steady[index - 1], color=color, linestyle='--', alpha=0.5)
ax.plot([], [], ':', color='black', label='generalized mass action')
ax.set_xlabel('time')
ax.set_ylabel('concentration')
ax.set_title('Both forms relax to the log-linear steady state')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the S-system reaches the steady state its log-linear
# equations give.

SYSTEMS_PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-11)


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(BiochemicalSystemsTheorySystem())

# Both forms reach the steady state that solves `(g - h) log x = log(beta / alpha)`.
g = np.array([[0.0, 0.0, -0.5], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
h = 0.5 * np.eye(3)
expected = np.exp(np.linalg.solve(g - h, np.log(np.array([1.0, 1.0, 1.0]) / np.array([2.0, 1.0, 1.0]))))
for form in ('s-system', 'gma'):
    trajectory = _run_with_solver(
        BiochemicalSystemsTheorySystem(form=form),
        until=60.0,
        dt=0.5,
        solver=SYSTEMS_PRECISE,
    )
    final = np.array([trajectory.get_values(f'X{index}.x')[-1] for index in (1, 2, 3)])
    assert np.allclose(final, expected, rtol=1e-4)
