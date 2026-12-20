"""
# Potts

Each site of the q-state Potts system takes one of `q` colors and pays an energy `-J` for each neighbour of the same
color. Quenched from random colors below the critical temperature `T_c = J / ln(1 + sqrt q)`, the lattice coarsens
into domains of the `q` colors that meet at junctions of three. The view shows the colors of a 256 x 256 torus with
`q = 5` some sweeps after the quench.
"""

# %%
# The example builds `PottsSystem` with `q = 5` at `T = 0.6 J`, below `T_c = 0.85 J`. One unit of time is
# one sweep of heat-bath updates. The observer saves every frame with the default blueprint, whose primary view is the
# image of the colors.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.spins import ThermalSamplingInteraction
from shared.physics.statistical_mechanics_spins import SAMPLERS, IsingSystem
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import neighbors, where
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MetropolisSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.core.types import Indices, Observable, Role, check_random_state

MIN_STATES = 2


class PottsSpinElement(Element):
    """Spins of the q-state Potts system, each in a state from 0 to `q - 1`.

    A `PottsSamplingInteraction` redraws the states by Monte Carlo sweeps, with the coupling and the temperature of the
    interaction.

    Args:
        label:
            The label of the spin or the lattice of spins.

        color:
            The initial state, or one state per site.

        space:
            The lattice of the spins, or `None` for one spin.
    """

    def __init__(self, label: str, *, color: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.color = color


class PottsSamplingInteraction(ThermalSamplingInteraction):
    """Boltzmann weight of Potts spins in states `0` to `q - 1`, whose local energy is `-J` times the like neighbours.

    The coupling `J` and the temperature are parameters of the interaction, and the `MetropolisSolver` of the system
    proposes states drawn from the `q` states, `MetropolisSolver(moves={'spins.color': 'random-value'},
    values={'spins.color': range(q)})`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of spins.

        q:
            The number of states.

        J:
            The coupling between neighbouring spins.

        temperature:
            The temperature in units of the coupling, which a schedule can change during a run.

        state:
            The name of the state that holds the spin.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        q: int = 3,
        J: float = 1.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
        state: str = 'color',
    ) -> None:
        super().__init__(label, target=target, state=state, energy=self._get_energy, temperature=temperature)
        self.q = q
        self.J = J

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-J` times the number of neighbours in the spin's state."""
        color, other = getattr(namespace.target, self.state), getattr(namespace.target.other, self.state)
        return -namespace.J * neighbors(where(other == color, 1, 0))


class PottsSystem(systems.BaseSystem):
    """The q-state Potts system on a torus.

    The system orders below the critical temperature `1 / ln(1 + sqrt q)`.

    The system has the states `spins.color` and records the observable `energy`, the total energy
    `-J sum delta(s_i, s_j)` over the neighbour pairs of the lattice.

    Args:
        shape:
            The side of the square lattice, or its shape.

        q:
            The number of states.

        temperature:
            The temperature in units of the coupling.

        J:
            The coupling between neighbouring spins.

        sampler:
            The acceptance rule, `'metropolis'`, `'glauber'`, or `'heat-bath'`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the random initial states, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the energy.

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
            The solver of the problem: `'auto'` for the Metropolis sweeps of the sampler, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The shape, the number of states, or the sampler is invalid, named in the message.

    References:
        - Potts 1952
        - Wu 1982
    """

    _topics = ('lattice', 'Monte Carlo', 'phase transition', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 64,
        q: int = 3,
        temperature: float = 1.0,
        J: float = 1.0,
        sampler: str = 'heat-bath',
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
        self.shape = shape
        self.q = q
        self.temperature = temperature
        self.J = J
        self.sampler = sampler

    @staticmethod
    def _get_energy(pairs: Indices, J: float, t: float, values: Mapping[str, object]) -> float:
        """Return the total energy `-J sum delta(s_i, s_j)` of the states."""
        del t
        colors = np.asarray(values['spins.color'], dtype=float)
        first, second = pairs[:, 0], pairs[:, 1]
        return float(-J * (colors[first] == colors[second]).sum())

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The shape, the number of states, or the sampler is invalid, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        IsingSystem._check_shape(owner, self.shape)
        if not isinstance(self.q, int) or self.q < MIN_STATES:
            error_msg = f'The q of {owner} is {self.q!r}. Give a number of states of at least 2.'
            raise ValidationError(error_msg)
        IsingSystem._check_choice(owner, 'sampler', self.sampler, SAMPLERS)

    def _build_system(self) -> systems.System:
        """Return the q-state Potts system on a torus, which orders below the temperature `1 / ln(1 + sqrt q)`."""
        shape = IsingSystem._get_square(self.shape)
        colors = check_random_state(self.random_state).integers(0, self.q, size=shape).astype(float)
        space = LatticeSpace(shape)
        energy = Observable('energy', function=partial(PottsSystem._get_energy, IsingSystem._get_pairs(space), self.J))
        sampling = PottsSamplingInteraction(
            'sampling',
            target='spins',
            q=self.q,
            J=self.J,
            temperature=self.temperature,
        )
        return systems.System(
            self.label,
            elements=[PottsSpinElement('spins', color=colors.ravel(), space=space)],
            interactions=[sampling],
            solver=MetropolisSolver(
                moves={'spins.color': 'random-value'},
                rule=self.sampler,
                values={'spins.color': tuple(float(value) for value in range(self.q))},
            ),
            observables=() if self.observables else (energy,),
        )


SYSTEM = 'potts'

system = PottsSystem(shape=256, q=5, temperature=0.6, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=100)

# %%
# Energy through the transition
# -----------------------------
# The energy per site `e = -J (like neighbour pairs) / N` falls from zero at infinite temperature to `-2 J` in the
# ordered phase. Baxter's exact solution puts it at `e_c = -J (1 + 1 / sqrt q)` at `T_c`, and the transition is
# continuous for `q <= 4` and discontinuous, with a latent heat, above. On a 40 x 40 lattice the energy of `q = 3`
# should bend smoothly through its exact critical value, while that of `q = 8` should jump across it at `T_c`.


def energy(colors, side):
    """Return the energy per site of each frame of the colors on a square torus."""
    grid = colors.reshape(-1, side, side)
    like = (grid == np.roll(grid, 1, axis=1)).sum(axis=(1, 2)) + (grid == np.roll(grid, 1, axis=2)).sum(axis=(1, 2))
    return -like / side**2


ratios = np.linspace(0.8, 1.2, 13)
fig, ax = plt.subplots(figsize=(7, 4))
for q, color in ((3, 'tab:blue'), (8, 'tab:orange')):
    critical = 1 / np.log(1 + np.sqrt(q))
    measured = []
    for ratio in ratios:
        system_q = PottsSystem(shape=40, q=q, temperature=ratio * critical, random_state=1)
        run = system_q.prepare().simulate(horizon=1000)
        measured.append(energy(run.get_values('spins.color')[300:], 40).mean())
    ax.plot(ratios, measured, 'o-', color=color, label=f'q = {q}')
    ax.plot(1.0, -(1 + 1 / np.sqrt(q)), '*', color=color, markersize=14, markeredgecolor='black')
ax.axvline(1.0, color='gray', linestyle='--', label='T_c, stars at the exact e_c')
ax.set_xlabel('temperature T / T_c')
ax.set_ylabel('energy per site e / J')
ax.set_title('Smooth for q = 3, a jump for q = 8')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Potts spins stay within their `q` states and order into one
# state when cold, and the energy counts like neighbours.

check_system(PottsSystem(shape=256, q=5, temperature=0.6, random_state=0))
colors = np.random.default_rng(1).integers(0, 3, (12, 12)).astype(float)
sites = Element('sites', values={'color': colors}, space=LatticeSpace((12, 12)))
heat_bath = MetropolisSolver(
    moves={'sites.color': 'random-value'},
    rule='heat-bath',
    values={'sites.color': (0.0, 1.0, 2.0)},
)
sampling = PottsSamplingInteraction('potts', target='sites', q=3, temperature=0.1)
lattice = System(elements=[sites], interactions=[sampling], solver=heat_bath, random_state=0).prepare()
values = np.asarray(lattice.simulate(horizon=100).get_values('sites.color'))
assert set(np.unique(values)) <= {0.0, 1.0, 2.0}
assert np.bincount(values[-1].astype(int).ravel()).max() > 0.6 * values[-1].size
cold = PottsSystem(shape=16, temperature=0.2, random_state=0)
components = cold.prepare().system_
components = components.set_params(solver=components.solver, random_state=0).prepare()
values = components.simulate(horizon=np.arange(4) * 100.0).states[-1]
assert np.bincount(values.astype(int)).max() > 0.8 * values.size
potts = PottsSystem(shape=6, q=3, J=2.0, random_state=0).prepare().simulate(horizon=0)
colors = potts.get_values('spins.color')[0].reshape(6, 6)
like = sum((colors == np.roll(colors, 1, axis=axis)).sum() for axis in (0, 1))
assert math.isclose(potts.get_values('energy')[0], -2.0 * like, rel_tol=1e-6)
