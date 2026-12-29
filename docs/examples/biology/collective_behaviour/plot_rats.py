"""
# Nervous rats

Nervousness spreads among rats by contact and fades on its own. When contagion is stronger than calming, a few nervous
rats start an outbreak and the colony settles with a share `1 - calming / contagion` of rats that stay nervous.
"""

# %%
# The system runs as a jump process of single rats becoming nervous or calm, with a hundred rats, five of them nervous,
# and contagion twice the calming. The observer saves every frame with the default blueprint, whose primary view is
# the time series of the calm and the nervous rats.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.kinetics import CompartmentElement
from shared.checks import check_system
from shared.general.reactions import ReactionInteraction, Stoichiometry
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class RatsElement(CompartmentElement):
    """Rats in one behavioural state, calm or nervous, counted by the state `x`.

    Args:
        label:
            The label of the state.

        x:
            The initial number of rats.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label, x=x)


class AlarmInteraction(ReactionInteraction):
    """Calm rats that turn nervous on their own or by meeting nervous rats.

    They turn nervous at the alarm propensity.

    A calm rat turns nervous at rate `spontaneous + contagion * nervous / N`, where `N` is the total number of rats, so
    the propensity of the reaction calm to nervous is that rate times the calm rats. It is a `ReactionInteraction` that
    moves one rat from the calm to the nervous rats, a rate equation, or in stochastic mode a random event per rat.

    Args:
        label:
            The label of the interaction.

        calm:
            The path of the calm rats.

        nervous:
            The path of the nervous rats.

        spontaneous:
            The rate at which a calm rat turns nervous on its own.

        contagion:
            The rate at which a calm rat turns nervous when all others are nervous.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.
    """

    def __init__(
        self,
        label: str,
        *,
        calm: Role,
        nervous: Role,
        spontaneous: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        contagion: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        mode: str = 'jump',
    ) -> None:
        super().__init__(label)
        self.calm = calm
        self.nervous = nervous
        self.spontaneous = spontaneous
        self.contagion = contagion
        self.mode = mode

    def _get_reactants(self) -> Stoichiometry:
        """Return the calm rats `x`.

        Every alarm takes one from them.
        """
        return {(self.calm, 'x'): 1}

    def _get_products(self) -> Stoichiometry:
        """Return the nervous rats `x`.

        Every alarm adds one to them.
        """
        return {(self.nervous, 'x'): 1}

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the alarm propensity.

        The propensity is the rate at which a calm rat turns nervous times the calm rats.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the calm and the nervous rats.

        Returns:
            rate:
                The propensity of the alarm.
        """
        s = namespace
        calm, nervous = s.get_value(f'{self.calm}.x'), s.get_value(f'{self.nervous}.x')
        propensity: Expression = (
            s.get_value('spontaneous') + s.get_value('contagion') * nervous / (calm + nervous)
        ) * calm
        return propensity


class RatsSystem(BaseSystem):
    """A colony of calm and nervous rats, a mean-field contagion of nervousness.

    Nervousness spreads by contact and fades on its own, by three reactions of single rats among `N` well-mixed rats:
    a calm rat turns nervous on its own at the rate `spontaneous`, the spontaneous alarm, and by contagion at the rate
    `contagion * nervous / N`, proportional to the nervous share, and a nervous rat calms down at the rate `calming`.
    The reactions are rate equations, or random events of single rats in the mode `'jump'`.

    Without spontaneous alarm the colony has a phase transition at `contagion = calming`: below it every rat calms down,
    and above it a share `1 - calming / contagion` of the rats stays nervous. The system has the numbers `calm.x` and
    `nervous.x`.

    It is not the nervous rats of Gros (2015, Sec. 4.3.1), whose rats keep a comfort zone of area `a` in an area `A`:
    there a calm rat turns nervous when any nervous rat enters its comfort zone, at the probability
    `1 - exp(-n a)` for the density `n` of nervous rats, and a nervous rat calms down only when its comfort zone is
    empty, at the probability `exp(-rho a)` for the density `rho` of all rats, so the transition sits at the critical
    number of rats per comfort zone `rho a = 0.567`, not at a ratio of rates. This system keeps only the contagion and
    the calming of that model.

    Args:
        n_rats:
            The number of rats.

        nervous:
            The initial number of nervous rats.

        spontaneous:
            The rate at which a calm rat turns nervous on its own.

        contagion:
            The rate at which a calm rat turns nervous when all others are nervous.

        calming:
            The rate at which a nervous rat calms down.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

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
        - Gros 2015
    """

    _topics = ('contagion', 'phase transition', 'jump process')

    def __init__(
        self,
        *,
        n_rats: int = 100,
        nervous: int = 5,
        spontaneous: float = 0.01,
        contagion: float = 2.0,
        calming: float = 1.0,
        mode: str = 'jump',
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
        self.n_rats = n_rats
        self.nervous = nervous
        self.spontaneous = spontaneous
        self.contagion = contagion
        self.calming = calming
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of a colony of calm and nervous rats."""
        groups = [
            RatsElement('calm', x=float(self.n_rats - self.nervous)),
            RatsElement('nervous', x=float(self.nervous)),
        ]
        alarm = AlarmInteraction(
            'alarm',
            calm='calm',
            nervous='nervous',
            spontaneous=self.spontaneous,
            contagion=self.contagion,
            mode=self.mode,
        )
        calming_reaction = ReactionInteraction(
            'calming',
            reactants={('nervous', 'x'): 1},
            products={('calm', 'x'): 1},
            k=self.calming,
            mode=self.mode,
        )
        return System(self.label, components=[*groups, alarm, calming_reaction])


SYSTEM = 'rats'

system = RatsSystem(n_rats=100, nervous=5, contagion=2.0, calming=1.0, spontaneous=0.0).prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.set_params(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# The phase transition
# --------------------
# Without spontaneous alarm, the long-run share of nervous rats should be zero below `contagion = calming` and
# `1 - calming / contagion` above it. The deterministic mode of the system should trace that curve.

contagions = np.linspace(0.25, 4.0, 16)
shares = []
for contagion in contagions:
    system = RatsSystem(contagion=contagion, calming=1.0, spontaneous=0.0, mode='rate').prepare().system_
    trajectory = system.prepare().simulate(horizon=60)
    shares.append(trajectory.get_values('nervous.x')[-1] / 100)
grid = np.linspace(0.25, 4.0, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(contagions, shares, 'o', label='deterministic mode')
ax.plot(grid, np.clip(1 - 1 / grid, 0, None), '--', color='black', label='1 - calming / contagion')
ax.axvline(1.0, color='grey', linestyle=':', label='transition')
ax.set_xlabel('contagion / calming')
ax.set_ylabel('share of nervous rats')
ax.set_title('Nervousness persists above the transition')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and nervousness dies out below the transition and settles at `1
# - calming / contagion` above it.

check_system(RatsSystem(n_rats=100, nervous=5, contagion=2.0, calming=1.0, spontaneous=0.0))

below = (
    RatsSystem(spontaneous=0.0, contagion=0.5, mode='rate')
    .prepare()
    .system_.prepare()
    .simulate(horizon=np.arange(51.0))
    .states[-1]
)
above = (
    RatsSystem(spontaneous=0.0, contagion=2.0, mode='rate')
    .prepare()
    .system_.prepare()
    .simulate(horizon=np.arange(51.0))
    .states[-1]
)
assert below[1] < 0.1
assert abs(above[1] / above.sum() - 0.5) <= 1e-3 * 0.5
