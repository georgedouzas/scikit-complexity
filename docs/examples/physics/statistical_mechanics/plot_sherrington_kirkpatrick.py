"""
# Sherrington-Kirkpatrick spin glass

Below the glass temperature `T_c = J`, 200 spins with random Gaussian couplings freeze in random directions. The
space-time image shows the spins drawn in a row, one row per frame with the earliest at the top: after a short
transient most columns keep one color, a frozen pattern of both colors with no net magnetization.
"""

# %%
# The example builds `SherringtonKirkpatrickSystem` with 200 spins at `T = 0.3 J`, starting from random spins. One unit
# of time is one attempted flip per spin. The observer saves every frame with the default blueprint, whose primary
# view is the space-time image of the spins.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.fully_connected_spins import (
    CurieWeissSystem,
    FullyConnectedSpinElement,
    GlauberFlipInteraction,
    _get_magnetization,
)
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class SherringtonKirkpatrickSystem(BaseSystem):
    """The Sherrington-Kirkpatrick spin glass with Glauber dynamics.

    The glass freezes below the temperature `T_c = J`.

    The energy is `-sum_{i<j} J_ij s_i s_j - h sum_i s_i` with quenched Gaussian couplings `J_ij` of mean 0 and variance
    `J^2 / N`, drawn once. Above `T_c` the energy per spin is `-J^2 / (2 T)`, and below it the spins freeze in random
    directions, with no magnetization. The spins are drawn in a row, which orders the drawing only. The system has the
    spins `spins.spin`, the coupling matrix of unit scale in the interaction `flips`, and the observable
    `magnetization`.

    Args:
        n_spins:
            The number of spins.

        temperature:
            The temperature, which can change during a run.

        J:
            The standard deviation of the couplings times the square root of the number of spins.

        h:
            The external field.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the couplings and of the random initial spins.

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
        - Sherrington and Kirkpatrick 1975
        - Bertin 2021
        - Mezard, Parisi, and Virasoro 1987
    """

    _topics = ('spin glass', 'disorder', 'mean field', 'spins', 'jump process')

    def __init__(
        self,
        *,
        n_spins: int = 200,
        temperature: float = 0.5,
        J: float = 1.0,
        h: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (_get_magnetization(),),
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
        self.n_spins = n_spins
        self.temperature = temperature
        self.J = J
        self.h = h

    def _build_system(self) -> System:
        """Return the spins and their Glauber flips on quenched Gaussian couplings."""
        rng = check_random_state(self.random_state)
        upper = np.triu(rng.normal(0.0, 1.0 / np.sqrt(self.n_spins), (self.n_spins, self.n_spins)), 1)
        spins = CurieWeissSystem._get_initial_spins(self.n_spins, 'random', rng)
        flips = GlauberFlipInteraction(
            'flips',
            target='spins',
            J=self.J,
            h=self.h,
            temperature=self.temperature,
            couplings=upper + upper.T,
        )
        return System(
            self.label,
            elements=[FullyConnectedSpinElement('spins', spin=spins, space=LatticeSpace(self.n_spins))],
            interactions=[flips],
        )


SYSTEM = 'sherrington_kirkpatrick'

system = SherringtonKirkpatrickSystem(n_spins=200, temperature=0.3, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.5)

# %%
# Energy and freezing against temperature
# ---------------------------------------
# Above `T_c = J` the replica-symmetric theory gives the energy per spin `-J^2 / (2 T)` and no frozen order. Below
# `T_c` the energy bends away from this line toward the ground-state energy of Parisi's solution, about `-0.763 J`,
# and the Edwards-Anderson order parameter `q = mean_i <s_i>^2`, measured from time averages of the spins over the
# second half of each run, rises from near zero. The simulated energies of the same 200-spin sample should follow
# `-J^2 / (2 T)` above `T_c`, and `q` should grow below it.

couplings = system.prepare().system_.interactions[0].couplings
temperatures = np.linspace(0.2, 2.0, 7)
energies, frozen = [], []
for temperature in temperatures:
    sample = SherringtonKirkpatrickSystem(n_spins=200, temperature=temperature, random_state=0)
    spins = sample.prepare().simulate(horizon=np.arange(101.0)).get_values('spins.spin')[50:]
    energies.append(-0.5 * np.einsum('ti,ij,tj->t', spins, couplings, spins).mean() / 200)
    frozen.append(np.mean(spins.mean(axis=0) ** 2))
grid = np.linspace(1.0, 2.1, 50)
fig, (energy, order) = plt.subplots(1, 2, figsize=(10, 4))
energy.plot(temperatures, energies, 'o', label='simulation, N = 200')
energy.plot(grid, -1 / (2 * grid), color='black', label='-J^2 / (2 T) above T_c')
energy.axhline(-0.7633, color='gray', linestyle='--', label='Parisi ground state')
energy.set_xlabel('temperature T / J')
energy.set_ylabel('energy per spin')
energy.set_title('Energy follows -1 / (2 T) above T_c')
energy.legend()
order.plot(temperatures, frozen, 'o-')
order.axvline(1.0, color='black', linestyle='--', label='T_c = J')
order.set_xlabel('temperature T / J')
order.set_ylabel('q = mean of <s_i>^2')
order.set_title('Spins freeze below T_c')
order.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Above `T_c` the energy per spin is `-1 / (2 T)`, and below it
# the spins freeze with no magnetization.

check_system(SherringtonKirkpatrickSystem(n_spins=200, temperature=0.3, random_state=0))
frozen = []
for temperature in (2.0, 0.3):
    sample = SherringtonKirkpatrickSystem(n_spins=200, temperature=temperature, random_state=0).prepare()
    couplings = sample.system_.interactions[0].couplings
    spins = sample.simulate(horizon=np.arange(101.0)).get_values('spins.spin')[50:]
    energy = -0.5 * np.einsum('ti,ij,tj->t', spins, couplings, spins).mean() / 200
    frozen.append(np.mean(spins.mean(axis=0) ** 2))
    if temperature > 1:
        assert abs(energy + 1 / (2 * temperature)) < 0.03
    else:
        assert energy < -0.65
assert frozen[0] < 0.1
assert frozen[1] > 0.6
