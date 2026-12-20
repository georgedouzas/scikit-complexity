"""
# Mattis spin glass

Below the Ising critical temperature the overlap `m_xi = sum_i xi_i s_i / N` of the spins with the hidden random
pattern grows from zero to the Onsager magnetization, while the magnetization `m = sum_i s_i / N` stays near zero. The
time series show both observables during the run.
"""

# %%
# The example builds `MattisSpinGlassSystem` on a 48 x 48 lattice at `T = 1.5 J`, starting from random spins. One
# unit of time is one sweep of Metropolis updates. The observer saves every frame with the default blueprint, whose
# primary view is the time series of the overlap and the magnetization.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.spin_glasses import (
    METROPOLIS_SOLVER,
    BondSamplingInteraction,
    BondSpinElement,
    EdwardsAndersonSystem,
)
from skcomplex.core import systems
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable, PerMember, Role, check_random_state


class MattisSpinElement(BondSpinElement):
    """Spin of the Mattis system, drawn without its states.

    A `MattisSamplingInteraction` holds its quenched pattern `xi` and its couplings `J xi_i xi_j`.
    """

    _visual = ('image', {'states': ()})


class MattisSamplingInteraction(BondSamplingInteraction):
    """Metropolis sweeps of the Mattis spin glass, whose couplings follow a quenched pattern `xi`.

    It holds the pattern of every spin beside the couplings `J xi_i xi_j`, so the overlap of the spins with the
    pattern reads it as `s.<label>.pattern`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the lattice group of spins.

        h:
            The external field.

        temperature:
            The temperature, which a schedule can change during a run.

        J_up:
            The coupling of every spin to its upper neighbour, or one number for all.

        J_left:
            The coupling of every spin to its left neighbour.

        J_right:
            The coupling of every spin to its right neighbour.

        J_down:
            The coupling of every spin to its lower neighbour.

        pattern:
            The quenched pattern `xi` of every spin, 1 or -1.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        h: float = 0.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
        J_up: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        J_left: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        J_right: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        J_down: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        pattern: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            h=h,
            temperature=temperature,
            J_up=J_up,
            J_left=J_left,
            J_right=J_right,
            J_down=J_down,
        )
        self.pattern = pattern


def _get_overlap(member: SimpleNamespace) -> Expression:
    """Return the overlap of a spin with its quenched pattern."""
    return member.spin * member.sampling.pattern


class MattisSpinGlassSystem(systems.BaseSystem):
    """The Mattis spin glass on a periodic square lattice.

    The couplings are `J_ij = J xi_i xi_j` of a pattern `xi`.

    The gauge change `sigma_i = xi_i s_i` maps the system at `h = 0` to the Ising system, so the overlap `m_xi = sum_i
    xi_i s_i / N` orders below the Ising critical temperature `2 J / ln(1 + sqrt 2)` while the magnetization averages to
    zero over the disorder. One unit of time is one sweep of Metropolis updates. The system has the spins `spins.spin`,
    the pattern `sampling.pattern`, and the observables `magnetization` and `overlap`.

    Args:
        shape:
            The side of the square lattice, or its two sides.

        temperature:
            The temperature, which can change during a run.

        J:
            The coupling.

        h:
            The external field.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the pattern and of the random initial spins.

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
        - Mattis 1976
        - Bertin 2021
    """

    _topics = ('spin glass', 'disorder', 'lattice', 'Monte Carlo', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 48,
        temperature: float = 1.5,
        J: float = 1.0,
        h: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('magnetization', group='spins', variable='spin'),
            Observable('overlap', _get_overlap, group='spins'),
        ),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = METROPOLIS_SOLVER,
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
        self.temperature = temperature
        self.J = J
        self.h = h

    def _build_system(self) -> systems.System:
        """Return the Mattis spin glass, whose bonds follow a quenched pattern."""
        shape = EdwardsAndersonSystem._get_square(self.shape)
        rng = check_random_state(self.random_state)
        pattern = rng.choice([-1.0, 1.0], size=shape)
        right = self.J * pattern * np.roll(pattern, -1, axis=1)
        down = self.J * pattern * np.roll(pattern, -1, axis=0)
        spins = rng.choice([-1.0, 1.0], size=shape)
        bonds = {name: np.ravel(value) for name, value in EdwardsAndersonSystem._get_bond_states(right, down).items()}
        group = MattisSpinElement('spins', spin=spins.ravel(), space=LatticeSpace(shape))
        sampling = MattisSamplingInteraction(
            'sampling',
            target='spins',
            h=self.h,
            temperature=self.temperature,
            pattern=pattern.ravel(),
            **bonds,
        )
        return systems.System(self.label, elements=[group], interactions=[sampling])


SYSTEM = 'mattis_spin_glass'

system = MattisSpinGlassSystem(shape=48, temperature=1.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 2)

# %%
# Hidden order and the gauge transformation
# -----------------------------------------
# The gauge variables `sigma_i = xi_i s_i` follow the Ising system, so the overlap should match Onsager's spontaneous
# magnetization `(1 - sinh(2 J / T)^-4)^(1/8)` below `T_c = 2.269 J` and vanish above it, while the magnetization stays
# near zero at every temperature. The left panel shows the spins and the gauge variables at the end of the run above:
# the spins look disordered and the gauge variables form one domain.

lattice = simulation.get_lattice('spins.spin')[-1]
pattern = system.prepare().system_.interactions[0].pattern.reshape(lattice.shape)
temperatures = np.linspace(1.0, 3.5, 11)
overlaps, magnetizations = [], []
for temperature in temperatures:
    trajectory = (
        MattisSpinGlassSystem(shape=32, temperature=temperature, random_state=0)
        .prepare()
        .simulate(horizon=np.arange(101) * 10.0)
    )
    overlaps.append(np.abs(trajectory.get_values('overlap')[-30:]).mean())
    magnetizations.append(np.abs(trajectory.get_values('magnetization')[-30:]).mean())
critical = 2 / np.log(1 + np.sqrt(2))
grid = np.linspace(1.0, critical - 1e-6, 100)
fig, (spins, gauge, curve) = plt.subplots(1, 3, figsize=(13, 4))
spins.imshow(lattice, cmap='gray')
spins.set_title('Spins s_i')
spins.set_xlabel('column')
spins.set_ylabel('row')
gauge.imshow(pattern * lattice, cmap='gray')
gauge.set_title('Gauge variables xi_i s_i')
gauge.set_xlabel('column')
gauge.set_ylabel('row')
curve.plot(grid, (1 - np.sinh(2 / grid) ** -4) ** (1 / 8), color='black', label='Onsager')
curve.plot(temperatures, overlaps, 'o', label='overlap |m_xi|')
curve.plot(temperatures, magnetizations, 's', label='magnetization |m|')
curve.set_xlabel('temperature T / J')
curve.set_ylabel('order parameter')
curve.set_title('The overlap orders like the Ising system')
curve.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Mattis overlap follows the Onsager magnetization below
# `T_c` while the magnetization itself stays zero.

check_system(MattisSpinGlassSystem(shape=48, temperature=1.5, random_state=0))
critical = 2 / np.log(1 + np.sqrt(2))
for temperature in (1.5, 3.5):
    run = MattisSpinGlassSystem(shape=32, temperature=temperature, random_state=0).prepare()
    run = run.simulate(horizon=np.arange(101) * 10)
    overlap = np.abs(run.get_values('overlap')[-30:]).mean()
    assert np.abs(run.get_values('magnetization')[-30:]).mean() < 0.1
    if temperature < critical:
        assert abs(overlap - (1 - np.sinh(2 / temperature) ** -4) ** (1 / 8)) < 0.02
    else:
        assert overlap < 0.15
