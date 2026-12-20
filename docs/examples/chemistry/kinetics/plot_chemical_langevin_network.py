"""
# Chemical Langevin network

The enzyme reaction `E + S <-> C -> E + P` runs here as a chemical Langevin equation, a rate equation with noise. Every
reaction drives all the species it changes with one Wiener process, so the amounts fluctuate around the rate equations
while the total enzyme `E + C` and the total substrate `S + C + P` stay exactly constant.
"""

# %%
# The example builds `ChemicalLangevinNetworkSystem` with the rate constants of the Michaelis-Menten system, and starts
# with 100 enzymes and 300 substrates. It is integrated with the Euler-Maruyama scheme for 50 time units. The default
# blueprint shows the four amounts in one time series view.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.chemistry.kinetics import MichaelisMentenSystem
from shared.general.reactions import ReactionNetworkSystem, ReactionTable
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable

SOLVER = SDESolver(dt=1e-3)


class ChemicalLangevinNetworkSystem(ReactionNetworkSystem):
    """The chemical Langevin equation of the enzyme reaction `E + S <-> C -> E + P`.

    Every reaction adds its rate times its change of every species to the drift, and one Wiener process with the
    amplitude the square root of its rate drives every species it changes. Since one increment changes all of them, the
    total enzyme `E + C` and the total substrate `S + C + P` stay constant under the noise, as in the jump process. The
    amounts are `E.x`, `S.x`, `C.x`, and `P.x`.

    Args:
        enzyme:
            The initial amount of free enzyme.

        substrate:
            The initial amount of substrate.

        k_binding:
            The rate constant of the binding of enzyme and substrate.

        k_unbinding:
            The rate constant of the unbinding of the complex.

        k_catalysis:
            The rate constant of the conversion of the complex into enzyme and product.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Michaelis and Menten 1913
        - Gillespie 2000
    """

    _topics = ('enzyme kinetics', 'sde', 'chemical Langevin equation', 'noise')

    def __init__(
        self,
        *,
        enzyme: float = 100.0,
        substrate: float = 300.0,
        k_binding: float = 0.01,
        k_unbinding: float = 0.1,
        k_catalysis: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label=label,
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
        self.enzyme = enzyme
        self.substrate = substrate
        self.k_binding = k_binding
        self.k_unbinding = k_unbinding
        self.k_catalysis = k_catalysis

    def _get_species(self) -> dict[str, float]:
        """Return the initial amounts of the enzyme, substrate, complex, and product."""
        return {'E': self.enzyme, 'S': self.substrate, 'C': 0.0, 'P': 0.0}

    def _get_reactions(self) -> ReactionTable:
        """Return the binding, unbinding, and catalysis of the enzyme reaction."""
        return MichaelisMentenSystem._get_enzyme_reactions(self.k_binding, self.k_unbinding, self.k_catalysis)

    def _get_mode(self) -> str:
        """Return the mode of the reactions, the chemical Langevin equation."""
        return 'langevin'


SYSTEM = 'chemical_langevin_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    ChemicalLangevinNetworkSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 0.5, observers=[observer])
)

# %%
# Fluctuations around the rate equations and exact conservation
# -------------------------------------------------------------
# The complex should fluctuate around the solution of the rate equations of `MichaelisMentenSystem`, since the noise has
# mean zero. One increment drives every species of a reaction, so the totals `E + C` and `S + C + P` should stay at 100
# and 300 to rounding error at every frame.

deterministic = MichaelisMentenSystem().prepare().simulate(horizon=np.arange(101) * 0.5)
enzyme = trajectory.get_values('E.x') + trajectory.get_values('C.x')
substrate = trajectory.get_values('S.x') + trajectory.get_values('C.x') + trajectory.get_values('P.x')
fig, (amounts, totals) = plt.subplots(1, 2, figsize=(10, 4))
amounts.plot(trajectory.times, trajectory.get_values('C.x'), label='complex, Langevin')
amounts.plot(
    deterministic.times,
    deterministic.get_values('C.x'),
    color='black',
    linestyle='--',
    label='complex, rate equations',
)
amounts.set_xlabel('time')
amounts.set_ylabel('amount')
amounts.set_title('Noise around the rate equations')
amounts.legend()
totals.plot(trajectory.times, enzyme - 100, label='E + C - 100')
totals.plot(trajectory.times, substrate - 300, label='S + C + P - 300')
totals.set_xlabel('time')
totals.set_ylabel('deviation of the total')
totals.set_title('Totals conserved under the noise')
totals.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the enzyme network under noise keeps `E + C` and
# `S + C + P` at every frame while the complex fluctuates.


check_system(ChemicalLangevinNetworkSystem(random_state=0))

noisy = ChemicalLangevinNetworkSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 0.5)
np.testing.assert_allclose(noisy.get_values('E.x') + noisy.get_values('C.x'), 100.0, rtol=1e-9)
np.testing.assert_allclose(
    noisy.get_values('S.x') + noisy.get_values('C.x') + noisy.get_values('P.x'),
    300.0,
    rtol=1e-9,
)
assert np.std(np.diff(noisy.get_values('C.x'))) > 0
