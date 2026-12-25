"""
# Discrete master equation

Probability flows between 50 states on a ring, each with the potential `U = 2 cos(2 pi i / 50)`, by moves to the two
neighbouring states with Glauber probabilities that satisfy detailed balance. Started entirely on the state of highest
potential, the probability spreads both ways around the ring, slides into the valley opposite, and settles on the
Boltzmann distribution. The space-time image shows the probabilities, one row per saved step with the earliest at the
top.
"""

# %%
# The example builds `DiscreteMasterEquationSystem` at `beta = 1` with attempt probability `w = 0.5`. The observer saves
# every step with the default blueprint, whose primary view is the space-time image of the probabilities.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, PerMember, Role

RING = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


class MicrostateElement(Element):
    """State of a discrete master equation on a ring, with the probability `P`.

    Args:
        label:
            The label of the state or the ring of states.

        P:
            The initial probability.

        space:
            The ring whose sites hold one state each, or `None` for one state.
    """

    def __init__(
        self,
        label: str,
        *,
        P: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.P = P


class GlauberMasterInteraction(Interaction):
    """Discrete master equation of states on a ring with Glauber moves between neighbours.

    Every step the probability moves to each neighbouring state `B` from a state `A` with the Glauber probability
    `w / (1 + exp(beta (U_B - U_A)))`, so `P_A(t + 1) = P_A + sum_B T_AB P_B - sum_B T_BA P_A`, and the stationary
    distribution is `exp(-beta U) / Z`. The interaction holds the potential `U` of every state, which the rule reads
    at the state and its two neighbours. It is a molecule hopping between conformations, a walker in a landscape, or a
    queue whose length changes by one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the ring of states.

        beta:
            The inverse temperature.

        w:
            The attempt probability of a move to each neighbour, at most 1/2.

        U:
            The potential of every state.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        w: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        U: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.w = w
        self.U = U

    @staticmethod
    def _get_glauber(source: Array, destination: Array, beta: float, w: float) -> Array:
        """Return the probability of a move between two states.

        The probability is `w / (1 + exp(beta (U_destination - U_source)))`.
        """
        return w / (1 + np.exp(beta * (destination - source)))

    def _get_master_step(self, *around: Array, beta: float, w: float, **kwargs: object) -> Array:
        """Return the probabilities after one step of the master equation.

        The neighbourhood columns are the probabilities and then the potentials of the left state, the state, and the
        right state. The parameters of the interaction arrive by keyword.
        """
        left, center, right, energy_left, energy, energy_right = around
        gain = (
            self._get_glauber(energy_left, energy, beta, w) * left
            + self._get_glauber(energy_right, energy, beta, w) * right
        )
        loss = (
            self._get_glauber(energy, energy_left, beta, w) + self._get_glauber(energy, energy_right, beta, w)
        ) * center
        return center + gain - loss

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the master equation step of the probabilities of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        reads = (s.P, context.U)
        self.laws_ = [
            DynamicLaw(
                target=s.P,
                update=self._get_master_step,
                update_params={'neighborhood': RING, 'reads': reads},
                label=self.label,
            ),
        ]


class DiscreteMasterEquationSystem(BaseSystem):
    """The discrete-time master equation of states on a ring.

    The equation relaxes to the Boltzmann distribution.

    The potential is `U = depth cos(2 pi i / n_states)`, the probability starts on the state of highest potential, and
    moves to neighbouring states with Glauber probabilities, which satisfy detailed balance. The system has the
    probabilities `states.P`, and the interaction `moves` holds the potentials `moves.U`.

    Args:
        n_states:
            The number of states.

        beta:
            The inverse temperature.

        depth:
            The amplitude of the potential.

        w:
            The attempt probability of a move to each neighbour, at most 1/2.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Jensen 2023
        - van Kampen 2007
    """

    _topics = ('master equation', 'probability', 'detailed balance', 'lattice')

    def __init__(
        self,
        *,
        n_states: int = 50,
        beta: float = 1.0,
        depth: float = 2.0,
        w: float = 0.5,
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
        self.n_states = n_states
        self.beta = beta
        self.depth = depth
        self.w = w

    def _build_system(self) -> System:
        """Return the ring of states with all the probability on the state of highest potential."""
        potential = self.depth * np.cos(2 * np.pi * np.arange(self.n_states) / self.n_states)
        probability = np.zeros(self.n_states)
        probability[0] = 1.0
        states = MicrostateElement('states', P=probability, space=LatticeSpace(self.n_states))
        moves = GlauberMasterInteraction('moves', target='states', beta=self.beta, w=self.w, U=potential)
        return System(self.label, elements=[states], interactions=[moves])


SYSTEM = 'discrete_master_equation'

system = DiscreteMasterEquationSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(251.0))

# %%
# Relaxation to the Boltzmann distribution
# ----------------------------------------
# Detailed balance makes `exp(-beta U) / Z` stationary, and the H-theorem makes the Kullback-Leibler divergence of the
# probabilities from it fall at every step. For two temperatures the divergence should fall monotonically towards
# zero, and exponentially at late times, set by the slowest mode of the transition matrix.


def divergence(beta):
    """Return the Kullback-Leibler divergence from the Boltzmann distribution at every step."""
    run = DiscreteMasterEquationSystem(beta=beta).prepare().simulate(horizon=np.arange(2001.0))
    probabilities = np.clip(run.get_values('states.P'), 1e-300, None)
    boltzmann = np.exp(-beta * run.get_values('moves.U')[0])
    boltzmann /= boltzmann.sum()
    return run.times, np.sum(probabilities * np.log(probabilities / boltzmann), axis=1)


fig, ax = plt.subplots(figsize=(7, 4))
for beta in (0.5, 1.0):
    times, values = divergence(beta)
    ax.semilogy(times, values, label=f'beta = {beta}')
ax.set_xlabel('step')
ax.set_ylabel('KL divergence from Boltzmann')
ax.set_title('The master equation relaxes monotonically to Boltzmann')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the master equation conserves probability and reaches
# `exp(-beta U) / Z`.

check_system(DiscreteMasterEquationSystem())
run = DiscreteMasterEquationSystem().prepare().simulate(horizon=3000)
probability = run.get_lattice('states.P')
weights = np.exp(-run.get_values('moves.U')[-1])
assert np.allclose(probability.sum(axis=1), 1.0)
assert np.allclose(probability[-1], weights / weights.sum(), atol=1e-6)
