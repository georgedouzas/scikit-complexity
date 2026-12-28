"""
# Two-level replicator equation

Groups of defectors and altruistic punishers compete at two levels. Within groups defectors outgrow punishers, and
between groups those with more punishers win pairwise conflicts and copy themselves over the losers. With an additively
separable victory probability the pairwise conflict reduces to a two-level replicator equation, whose groups keep
punishers only when between-group competition is strong enough.
"""

# %%
# The density of groups over the fraction `z` of punishers starts uniform, with `b = 2`, `c = 1`, `p = 0.5`, and
# `k = 0.5`, and the victory probability depends on the difference of the fractions of punishers. The default
# blueprint shows the density.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system, expect_error
from shared.social.cooperation import SIMPLEX_SAMPLES, NonlinearPairwiseGroupConflictSystem, SelectionDriftInteraction
from shared.social.kinetics import ActivityDensityElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import coordinate, integral_transform, integration_variable
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable

TWO_LEVEL_REPLICATOR_SOLVER = RungeKuttaSolver(dt=0.01)


ADDITIVE_VICTORIES = ('punishers', 'payoff')


class TwoLevelReplicatorSystem(BaseSystem):
    """The two-level replicator equation of defectors and altruistic punishers.

    The group conflict is additive and pairwise. The density `f(z)` of groups with a fraction `z` of punishers is
    advected by the replicator dynamics within groups, `z (1 - z) (pi_P - pi_D)`, and groups replicate at the rate
    `group_strength f(z) (G(z) - int G(u) f(u) du)` (Cooney 2024, arXiv 2405.18419 Eq. 3.3). Pairwise group conflict
    with an additively separable victory probability `rho(z, u) = 1/2 + (G(z) - G(u)) / 2` reduces to this equation (Eq.
    3.11): `G(z) = z` for the probability of Boyd and coauthors based on the fraction of punishers (`'punishers'`, Eq.
    3.6 and section 5.1), or the average payoff of a group normalized by its range, `G(z) / (G* - G_*)` (`'payoff'`, Eq.
    3.8 and section 5.2). From a uniform density with `G(z) = z` and `p < c + q`, the groups concentrate at the
    all-defector state below the threshold `lambda* = c + q - p`, and above it the mean fraction of punishers tends to
    `1 - (c + q - p) / lambda` (Eq. 5.4).

    The system has the density `groups.x`.

    Args:
        n_cells:
            The number of cells of the axis of the fraction of punishers.

        victory:
            The group-level victory probability, `'punishers'` or `'payoff'`.

        group_strength:
            The relative strength `lambda` of between-group competition.

        benefit:
            The benefit `b` of the donation game.

        cost:
            The cost `c` of cooperating.

        punishment:
            The punishment `p` of a defector by every punisher it meets.

        interaction_cost:
            The cost `k` a punisher pays per defector it meets.

        fixed_cost:
            The fixed cost `q` of being able to punish.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The victory probability is unknown.

    References:
        - Cooney 2024
    """

    _topics = ('field', 'multilevel selection', 'punishment', 'two-level replicator', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 100,
        victory: str = 'punishers',
        group_strength: float = 2.0,
        benefit: float = 2.0,
        cost: float = 1.0,
        punishment: float = 0.5,
        interaction_cost: float = 0.5,
        fixed_cost: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TWO_LEVEL_REPLICATOR_SOLVER,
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
        self.n_cells = n_cells
        self.victory = victory
        self.group_strength = group_strength
        self.benefit = benefit
        self.cost = cost
        self.punishment = punishment
        self.interaction_cost = interaction_cost
        self.fixed_cost = fixed_cost

    @staticmethod
    def _get_group_rate(z: Expression, payoffs: tuple[float, ...], victory: str) -> Expression:
        """Return the net group-level replication rate `G(z)`.

        The victory probability is additively separable.
        """
        if victory == 'punishers':
            return z
        centres = np.linspace(0.0, 1.0, SIMPLEX_SAMPLES)
        values = np.asarray(NonlinearPairwiseGroupConflictSystem._get_pairwise_payoff(centres, payoffs), dtype=float)
        return NonlinearPairwiseGroupConflictSystem._get_pairwise_payoff(z, payoffs) / float(
            values.max() - values.min(),
        )

    def _check(self) -> None:
        """Raise an error for an unknown victory probability.

        Raises:
            ValidationError:
                The victory probability is not one of `ADDITIVE_VICTORIES`.
        """
        super()._check()
        NonlinearPairwiseGroupConflictSystem._check_victory(type(self).__name__, self.victory, ADDITIVE_VICTORIES)

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        payoffs = (self.benefit, self.cost, self.punishment, self.interaction_cost, self.fixed_cost)
        z, u = coordinate('z'), integration_variable('z')
        gain = self._get_group_rate(z, payoffs, self.victory) - self._get_group_rate(u, payoffs, self.victory)
        advantage = (self.punishment + self.interaction_cost) * z - (
            self.cost + self.fixed_cost + self.interaction_cost
        )
        position = LatticeSpace((1,), discretization='finite-volume', scheme='rusanov', scheme_params={'limiter': None})
        space = PhaseSpace(position, [('z', self.n_cells, 0.0, 1.0, False)])
        groups = ActivityDensityElement('groups', x=np.ones((1, self.n_cells)), space=space)
        within = SelectionDriftInteraction(
            'within',
            target='groups',
            state='x',
            drift=lambda _: [0, z * (1 - z) * advantage],
        )
        between = Interaction(
            'between',
            roles={'target': 'groups'},
            constants={'group_strength': self.group_strength},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('groups.x').diff(s.get_value('time')),
                    rate=s.get_value('group_strength')
                    * s.get_value('groups.x')
                    * integral_transform(s.get_value('groups.x'), gain, ('z',)),
                ),
            ],
        )
        return System(
            self.label,
            components=[groups, within, between],
        )


SYSTEM = 'two_level_replicator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    TwoLevelReplicatorSystem(solver=RungeKuttaSolver(dt=0.01))
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(21.0))
)

# %%
# The threshold of group selection
# --------------------------------
# Below `lambda* = c + q - p = 0.5` the punishers should vanish, and above it their mean fraction should tend to
# `1 - (c + q - p) / lambda`, Eq. 5.4 of Cooney.

centres = (np.arange(100) + 0.5) / 100
strengths = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
means = []
for strength in strengths:
    system = TwoLevelReplicatorSystem(group_strength=float(strength))
    final = (
        system.set_params(solver=RungeKuttaSolver(dt=0.01))
        .prepare()
        .simulate(horizon=np.arange(2) * 20.0)
        .get_values('groups.x')[-1]
        .ravel()
    )
    means.append(np.sum(centres * final) / np.sum(final))
density = trajectory.get_values('groups.x')[-1].ravel()
fig, (steady, threshold) = plt.subplots(1, 2, figsize=(10, 4))
steady.plot(centres, density)
steady.set_xlabel('fraction of punishers z')
steady.set_ylabel('density f(z)')
steady.set_title('Steady density at lambda = 2')
threshold.plot(strengths, means, 'o', label='simulation')
grid = np.linspace(0.25, 4, 100)
threshold.plot(grid, np.where(grid > 0.5, 1 - 0.5 / grid, 0.0), color='black', linestyle=':', label='Eq. 5.4')
threshold.set_xlabel('strength of group competition lambda')
threshold.set_ylabel('mean fraction of punishers')
threshold.set_title('Punishers above lambda* = 0.5')
threshold.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, above the threshold `c + q - p` the mean fraction of punishers
# tends to `1 - (c + q - p) / lambda`, below it the groups lose the punishers, only additive victory probabilities are
# taken, and the strength of group selection is a constant of the conflict between groups.


def _final_density(system, until, dt=0.02):
    """Return the initial and final density of a system of group compositions."""
    trajectory = (
        system.set_params(solver=RungeKuttaSolver(dt=dt))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + until / 2, until))
    )
    values = trajectory.get_values('groups.x')
    return values[0], values[-1]


check_system(TwoLevelReplicatorSystem(solver=RungeKuttaSolver(dt=0.01)))
for strength, expected in ((2.0, 0.75), (1.0, 0.5)):
    _, final = _final_density(TwoLevelReplicatorSystem(group_strength=strength).prepare().system_, 20.0, dt=0.01)
    final = final.ravel()
    cell_centres = (np.arange(final.size) + 0.5) / final.size
    assert abs(np.sum(cell_centres * final) / np.sum(final) - expected) <= 0.02
    assert abs(np.mean(final) - 1.0) <= 1e-3
cell_centres = (np.arange(100) + 0.5) / 100
_, weak = _final_density(TwoLevelReplicatorSystem(group_strength=0.3).prepare().system_, 20.0, dt=0.01)
assert np.sum(cell_centres * weak.ravel()) / np.sum(weak) < 0.05
_, strong = _final_density(TwoLevelReplicatorSystem(punishment=1.5).prepare().system_, 20.0, dt=0.01)
assert np.sum(cell_centres * strong.ravel()) / np.sum(strong) > 0.95
with expect_error(ValidationError, 'no victory probability'):
    TwoLevelReplicatorSystem(victory='fermi').prepare()
built = TwoLevelReplicatorSystem(n_cells=20, group_strength=1.5).prepare().system_
assert built.get_params()['between__group_strength'] == 1.5
