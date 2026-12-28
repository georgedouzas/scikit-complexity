"""
# Fully connected branching and annihilation

Above the absorbing transition `kappa = nu`, the number of particles in a volume `V = 100` fluctuates around the active
density `rho_0 = (kappa - nu) / lambda` instead of falling into the empty state, which it would only reach through a
fluctuation that takes a time growing like `exp(V phi(0))`. The time series shows the number of particles.
"""

# %%
# The example builds `AbsorbingBirthDeathSystem` with `kappa = 2`, `nu = lambda = 1`, and `V = 100`, so `rho_0 = 1`.
# The observer saves every frame of the run with the default blueprint, whose primary view is the time series of the
# number of particles. The Numba backend runs the jumps in a compiled loop.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ReactingParticlesElement(Element):
    """Number `n` of particles in a volume.

    Args:
        label:
            The label of the particles.

        n:
            The initial number of particles.
    """

    def __init__(self, label: str, *, n: Annotated[float, NN] = 100.0) -> None:
        super().__init__(label)
        self.n = n


class BranchingAnnihilationInteraction(Interaction):
    """Reactions `A -> 2A`, `A -> 0`, and `2A -> A` of the particles in a volume `V`.

    A particle branches at rate `kappa`, decays at rate `nu`, and every pair annihilates at rate `lambda / V`, so
    `W(n + 1 | n) = kappa n + epsilon delta_n0` and `W(n - 1 | n) = nu n + lambda n (n - 1) / V`. The empty state
    absorbs when `epsilon = 0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose value `n` counts them.

        kappa:
            The branching rate.

        nu:
            The decay rate.

        lam:
            The annihilation rate.

        volume:
            The volume `V`.

        epsilon:
            The rate at which a particle appears in the empty state.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        kappa: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        nu: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        lam: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        volume: Annotated[float, RealSet.open(0, oo)] = 100.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.kappa = kappa
        self.nu = nu
        self.lam = lam
        self.volume = volume
        self.epsilon = epsilon

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the creation and the removal of one particle.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, n = context, context.get_value(f'{self.target}.n')
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': s.get_value('kappa') * n + s.get_value('epsilon') * where(n < 1, 1, 0),
                        'change': {n: 1},
                    },
                },
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': s.get_value('nu') * n + s.get_value('lam') * n * (n - 1) / s.get_value('volume'),
                        'change': {n: -1},
                    },
                },
            ),
        ]


class AbsorbingBirthDeathSystem(BaseSystem):
    """The fully connected branching and annihilation process.

    The process is active above `kappa = nu` until it dies out.

    The deterministic density obeys `d rho / dt = (kappa - nu) rho - lambda rho^2`, with the active fixed point `rho_0 =
    (kappa - nu) / lambda`. With fluctuations the empty state absorbs every run, but above the transition the active
    state is metastable, with relative fluctuations `sigma / rho_0 = (lambda / (kappa - nu)) sqrt(kappa / (lambda V))`
    and a lifetime that grows like `exp(V phi(0)) / nu`. Below the transition the particles die out in a time of order
    `1 / (nu - kappa)`. A small `epsilon` makes the empty state leave, as in exercise 3.3 of Bertin. The system has the
    number of particles `particles.n`.

    Args:
        kappa:
            The branching rate.

        nu:
            The decay rate.

        lam:
            The annihilation rate.

        volume:
            The volume `V`.

        density:
            The initial density, rounded to a whole number of particles.

        epsilon:
            The rate at which a particle appears in the empty state.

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
        - Bertin 2021
        - Hinrichsen 2000
    """

    _topics = ('absorbing state', 'phase transition', 'birth-death process', 'metastability', 'jump process')

    def __init__(
        self,
        *,
        kappa: float = 2.0,
        nu: float = 1.0,
        lam: float = 1.0,
        volume: float = 100.0,
        density: float = 1.0,
        epsilon: float = 0.0,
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
        self.kappa = kappa
        self.nu = nu
        self.lam = lam
        self.volume = volume
        self.density = density
        self.epsilon = epsilon

    def _build_system(self) -> System:
        """Return the particles and their reactions."""
        reactions = BranchingAnnihilationInteraction(
            'reactions',
            target='particles',
            kappa=self.kappa,
            nu=self.nu,
            lam=self.lam,
            volume=self.volume,
            epsilon=self.epsilon,
        )
        particles = ReactingParticlesElement('particles', n=float(round(self.density * self.volume)))
        return System(self.label, components=[particles, reactions])


SYSTEM = 'absorbing_birth_death'

system = AbsorbingBirthDeathSystem(kappa=2.0, volume=100.0, backend=NumbaBackend(), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])

# %%
# Large deviations of the density and the absorbing transition
# -------------------------------------------------------------
# In the metastable active state the density `rho = n / V` has the distribution `exp(-V phi(rho))` of Bertin's
# equation (3.44),
# `phi(rho) = -(rho - rho_0)(1 + ln kappa) + ((nu + lambda rho) ln(nu + lambda rho) - kappa ln kappa) / lambda`.
# The histogram of a long run should match it. Across the transition the time-averaged density of
# runs started at `rho = 1` should follow the mean-field density `max(0, (kappa - nu) / lambda)`, with zero below
# `kappa = nu` where every run is absorbed.


def large_deviation(rho, kappa, nu=1.0, lam=1.0):
    """Return the large deviation function of the density in the metastable active state."""
    rho_0 = (kappa - nu) / lam
    rate = nu + lam * rho
    return -(rho - rho_0) * (1 + np.log(kappa)) + (rate * np.log(rate) - kappa * np.log(kappa)) / lam


long = system.set_params(random_state=1).prepare().simulate(horizon=np.arange(8001) * 0.5)
density = long.get_values('particles.n')[100:] / 100
kappas = np.linspace(0.6, 2.4, 10)
means = []
for kappa in kappas:
    run = (
        AbsorbingBirthDeathSystem(kappa=kappa, backend=NumbaBackend(), random_state=0)
        .prepare()
        .simulate(horizon=np.arange(401) * 0.5)
    )
    means.append((run.get_values('particles.n')[100:] / 100).mean())
grid = np.linspace(0.5, 1.5, 200)
weights = np.exp(-100 * large_deviation(grid, 2.0))
fig, (distribution, transition) = plt.subplots(1, 2, figsize=(10, 4))
distribution.hist(density, bins=np.arange(0.495, 1.5, 0.01), density=True, alpha=0.6, label='simulation')
distribution.plot(grid, weights / np.trapezoid(weights, grid), color='black', label='exp(-V phi(rho))')
distribution.set_xlabel('density rho')
distribution.set_ylabel('probability density')
distribution.set_title('Fluctuations of the active state, V = 100')
distribution.legend()
transition.plot(kappas, means, 'o', label='simulation')
transition.plot(kappas, np.maximum(0, kappas - 1.0), color='black', label='(kappa - nu) / lambda')
transition.set_xlabel('branching rate kappa / nu')
transition.set_ylabel('mean density')
transition.set_title('Absorbing transition at kappa = nu')
transition.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The active state fluctuates around `rho_0` with the width of
# Bertin, and it dies out below `nu`.

check_system(AbsorbingBirthDeathSystem(kappa=2.0, volume=100.0, backend=NumbaBackend(), random_state=0))
active = AbsorbingBirthDeathSystem(kappa=2.0, backend=NumbaBackend(), random_state=0).prepare()
density = active.simulate(horizon=np.arange(2001) * 0.5).get_values('particles.n')[100:] / 100
assert abs(density.mean() - 1.0) < 0.05
assert abs(density.std() / density.mean() - np.sqrt(2.0 / 100)) < 0.02
absorbed = AbsorbingBirthDeathSystem(kappa=0.5, backend=NumbaBackend(), random_state=0).prepare()
assert absorbed.simulate(np.arange(201) * 0.5).get_values('particles.n')[-1] == 0
