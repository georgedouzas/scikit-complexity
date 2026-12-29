"""
# Generalized Lotka-Volterra microbial community

Three microbial species that compete weakly and limit themselves grow from low abundances and coexist at the fixed
point of their interaction matrix.
"""

# %%
# The example builds `GeneralizedLotkaVolterraSystem`, three species of the group `species` that start at 0.1. The
# interaction matrix is read through a total over the group weighted by its rows. The observer saves every second frame
# of the 30 time units with the default blueprint, whose primary view is the time series of the abundances.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.integrate import solve_ivp

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.experiments import sweep
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role

COMMUNITY_GROWTH = (1.0, 0.8, 0.6)


COMMUNITY_INTERACTIONS = ((-1.0, -0.3, 0.2), (-0.2, -1.0, -0.3), (0.1, -0.2, -1.0))


class MicrobeElement(Element):
    """Species of a microbial community.

    It has an abundance, which `MicrobialGrowthInteraction` grows at an intrinsic rate.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The initial abundance.

        n_members:
            The number of species, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | npt.ArrayLike, RealSet.closed_open(0, oo)] = 0.1,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


class MicrobialGrowthInteraction(Interaction):
    """Growth of every species of a group at its own intrinsic rate, `dx_i/dt += b_i x_i`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species, whose members hold the abundance `x`.

        b:
            The intrinsic growth rate, one per species.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        b: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the abundance of every species.

        Args:
            context:
                The namespace of the species, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x'),
                rate=context.get_value('b') * context.get_value(f'{self.target}.x'),
            ),
        ]


class GeneralizedLotkaVolterraInteraction(Interaction):
    """Interactions of the species of a group, `dx_i/dt += x_i sum_j a_ij x_j`.

    They act through an interaction matrix `a`.

    Every species `i` couples to every species `j` of the group, itself included, through the term `x_i x_j` weighted
    by the entry `a_ij` of the interaction matrix, a constant with one row and one column per species, so a schedule or
    an experiment changes it. The diagonal entries are the interactions of a species with itself, negative for
    self-limitation. With the growth `b_i x_i` as a rate, it gives the generalized Lotka-Volterra equations
    `dx_i/dt = x_i (b_i + sum_j a_ij x_j)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species.

        a:
            The interaction matrix, where `a_ij` is the effect of species `j` on the growth of species `i`, or a number
            for every entry.

        state:
            The name of the state that holds the abundance of a species.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: object = -1.0,
        state: str = 'x',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.state = state

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of the abundance of every species to the abundances of the group.

        Args:
            context:
                The namespace of the species, the time `t`, and the matrix.
        """
        super()._prepare(context)
        abundance = getattr(context.get_value(self.target), self.state)
        self.laws_ = [
            DynamicLaw(target=abundance, rate=abundance * reduction(abundance, weights=context.get_value('a'))),
        ]


class GeneralizedLotkaVolterraSystem(BaseSystem):
    """The generalized Lotka-Volterra system of a microbial community.

    It follows `dx_i/dt = x_i (b_i + sum_j a_ij x_j)`.

    Every species grows at its intrinsic rate `b_i` and its growth changes with the abundance of every species through
    the pairwise interaction `a_ij`. A feasible interior fixed point solves `b + a x = 0`. The book gives no constant
    values. The default is a choice, a community of three self-limiting species with weak competition and one weak
    mutualism, whose fixed point `x = -a^-1 b` is positive and stable, so the species coexist. Abundances and time are
    in arbitrary units. The system has the abundances `species.x` of the members of the group `species`, the growth
    `growth`, and the interactions `glv`, whose matrix is the constant `glv.a`.

    Args:
        x:
            The initial abundances, or `None` for 0.1 each.

        b:
            The intrinsic growth rates.

        a:
            The interaction matrix, one row per species.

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
            The growth rates, the matrix, and the abundances do not have one entry per species.

    References:
        - Raman 2021
        - Stein et al. 2013
    """

    _topics = ('microbial community', 'Lotka-Volterra', 'interaction matrix', 'ode')

    def __init__(
        self,
        *,
        x: Sequence[float] | None = None,
        b: Sequence[float] = COMMUNITY_GROWTH,
        a: Sequence[Sequence[float]] = COMMUNITY_INTERACTIONS,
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
        self.b = b
        self.a = a

    def _check(self) -> None:
        """Raise an error for abundances or an interaction matrix of the wrong size.

        Raises:
            ValidationError:
                The abundances or the interaction matrix do not have one entry per growth rate.
        """
        super()._check()
        size = len(self.b)
        abundances = size if self.x is None else len(self.x)
        if abundances != size or len(self.a) != size or any(len(row) != size for row in self.a):
            error_msg = (
                f'GeneralizedLotkaVolterraSystem {self.label!r}: x and a must have one entry per species, {size} '
                'growth rates in b.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the generalized Lotka-Volterra microbial community."""
        size = len(self.b)
        abundances = [0.1] * size if self.x is None else [float(value) for value in self.x]
        species = MicrobeElement('species', x=abundances, n_members=size)
        matrix = np.asarray(self.a, dtype=float)
        return System(
            self.label,
            components=[
                species,
                MicrobialGrowthInteraction('growth', target='species', b=[float(value) for value in self.b]),
                GeneralizedLotkaVolterraInteraction('glv', target='species', a=matrix),
            ],
        )


SYSTEM = 'generalized_lotka_volterra'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = GeneralizedLotkaVolterraSystem().prepare().simulate(horizon=np.arange(301) * 0.1, observers=[observer])

# %%
# Coexistence at the interior fixed point
# ---------------------------------------
# The fixed point with every species present solves `b + a x = 0`, so `x* = -a^-1 b`. The abundances should approach
# the dashed lines, and the distance to the fixed point should fall exponentially.

b = np.array([1.0, 0.8, 0.6])
a = np.array([[-1.0, -0.3, 0.2], [-0.2, -1.0, -0.3], [0.1, -0.2, -1.0]])
fixed = -np.linalg.solve(a, b)
abundances = trajectory.get_values('species.x')
fig, (series, distance) = plt.subplots(1, 2, figsize=(10, 4))
for index in range(3):
    line = series.plot(trajectory.times, abundances[:, index], label=f'species {index + 1}')[0]
    series.axhline(fixed[index], color=line.get_color(), linestyle='--')
series.set_xlabel('time')
series.set_ylabel('abundance')
series.set_title('The species settle at x* = -a⁻¹ b')
series.legend()
distance.semilogy(trajectory.times, np.linalg.norm(abundances - fixed, axis=1))
distance.set_xlabel('time')
distance.set_ylabel('distance to x*')
distance.set_title('The approach is exponential')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the community reaches coexistence, follows the constant
# matrix, and changes with a swept matrix.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


SYSTEMS_PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-11)


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=0)


check_system(GeneralizedLotkaVolterraSystem())

# Check that the community settles on the interior fixed point `x = -a^-1 b`.
b = np.array([1.0, 0.8, 0.6])
a = np.array([[-1.0, -0.3, 0.2], [-0.2, -1.0, -0.3], [0.1, -0.2, -1.0]])
trajectory = _run_with_solver(
    GeneralizedLotkaVolterraSystem(),
    until=60.0,
    dt=0.5,
    solver=SYSTEMS_PRECISE,
)
assert np.allclose(trajectory.get_values('species.x')[-1], -np.linalg.solve(a, b), rtol=1e-4)

# Check that the matrix constant gives the trajectory of the rate `x_i (b_i + sum_j a_ij x_j)` of NumPy.
b, a = np.array(COMMUNITY_GROWTH), np.array(COMMUNITY_INTERACTIONS)
trajectory = GeneralizedLotkaVolterraSystem().prepare().simulate(horizon=np.arange(301) * 0.1)
expected = solve_ivp(
    lambda t, x: x * (b + a @ x),
    (0.0, 30.0),
    np.full(3, 0.1),
    t_eval=trajectory.times,
    rtol=1e-12,
    atol=1e-12,
)
np.testing.assert_allclose(trajectory.get_values('species.x'), expected.y.T, atol=1e-6)

# Check that a grid experiment over two matrices that differ off the diagonal gives different abundances.
first = np.array(COMMUNITY_INTERACTIONS)
second = first.copy()
second[0, 1] = 0.3
bounds = {'glv.a': [first, second]}
result = sweep(GeneralizedLotkaVolterraSystem().prepare().system_, bounds, scoring={'x': 'species.x'}, horizon=30.0)
final = result['score_x']
assert not np.allclose(final[0], final[1])
