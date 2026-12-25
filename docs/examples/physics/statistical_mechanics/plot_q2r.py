"""
# Q2R

The Q2R automaton is a deterministic, reversible Ising dynamics: a spin flips only when its four neighbours are split
two against two, so the flip costs no energy, and the two sublattices of the checkerboard take turns. The energy is
conserved exactly, so the automaton samples the microcanonical ensemble of the Ising system. Started from a random
lattice with 10% of the spins up, which has the energy of an ordered Ising magnet, minority spins wander through the
majority as ragged clusters. The view shows the spins of a 128 x 128 torus.
"""

# %%
# The example builds `Q2rSystem` with an initial fraction `up = 0.1` of spins up. One step updates one
# sublattice. The observer saves every step with the default blueprint, whose primary view is the image of the spins.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipk

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class Q2RSpinElement(Element):
    """Sites of the Q2R automaton.

    Every site holds a spin and a phase that says whether the site updates in the current step.

    Args:
        label:
            The label of the site or the lattice of sites.

        spin:
            The initial spin, 1 or -1, or one spin per site.

        phase:
            The initial phase, 1 for updating and 0 for quiescent, or one phase per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        spin: object = 1.0,
        phase: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.spin = spin
        self.phase = phase


class Q2RFlipInteraction(Interaction):
    """Flips of the Q2R automaton.

    The local rule of Q2R flips the spins of the updating sites whose neighbours sum to zero, which leaves the Ising
    energy unchanged, and swaps the phase of every site, so the two sublattices update in turn and the dynamics is
    reversible.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose values are the spins `spin` and the phases `phase`.
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _flip_without_cost(*columns: Array, **kwargs: object) -> tuple[Array, Array]:
        """Return the spins and phases after one Q2R step.

        The step reads the spins and the phases of a centred neighbourhood.
        """
        half = len(columns) // 2
        spin, around, phase = columns[0], columns[1:half], columns[half]
        flips = (phase == 1) & (sum(around) == 0)
        return np.where(flips, -spin, spin), 1 - phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flips of the spins and the swap of the phases.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        sites = context.target
        spin_and_phase = (sites.spin, sites.phase)
        self.laws_ = [
            DynamicLaw(
                target=spin_and_phase,
                update=self._flip_without_cost,
                update_params={'neighborhood': NEAREST},
                label=self.label,
            ),
        ]


class Q2rSystem(BaseSystem):
    """The Q2R automaton.

    It is a reversible, energy-conserving Ising dynamics on a periodic lattice of even sides.

    The spins start uncorrelated with a fraction `up` of spins up, and the sites of even coordinate sum update first.
    The system has the spins `spins.spin` and phases `spins.phase`.

    Args:
        shape:
            The number of sites along each axis, all even.

        up:
            The probability that an initial spin is up.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial spins.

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
        - Vichniac 1984
        - Pomeau 1984
        - Lindgren 2024
    """

    _topics = ('lattice', 'cellular automaton', 'reversible', 'spins')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        up: float = 0.3,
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
        self.up = up

    @staticmethod
    def _get_checkerboard(shape: tuple[int, ...]) -> Array:
        """Return 1 on the sites of even coordinate sum and 0 on the others."""
        return (np.indices(shape).sum(axis=0) % 2 == 0).astype(float)

    def _build_system(self) -> System:
        """Return the spins and phases of the lattice and their flips."""
        shape = tuple(self.shape)
        spins = np.where(check_random_state(self.random_state).random(shape) < self.up, 1.0, -1.0)
        sites = Q2RSpinElement(
            'spins',
            spin=spins.ravel(),
            phase=self._get_checkerboard(shape).ravel(),
            space=LatticeSpace(shape),
        )
        return System(self.label, elements=[sites], interactions=[Q2RFlipInteraction('flip', target='spins')])


SYSTEM = 'q2r'

system = Q2rSystem(shape=(128, 128), up=0.1, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=200)

# %%
# Microcanonical Ising magnetization
# ----------------------------------
# The initial fraction of up spins fixes the conserved energy per site `u = -<s_i s_j>` summed over the two bonds of a
# site. If the automaton is ergodic, its long-time magnetization at that energy should match the spontaneous
# magnetization of the Ising system at the temperature whose Onsager energy is `u`, zero above the critical energy
# `u_c = -sqrt 2`, with the rounding of a finite lattice near `u_c`.


def energy_and_magnetization(up):
    """Return the energy per site and the late mean absolute magnetization of a run of the automaton."""
    run = Q2rSystem(shape=(64, 64), up=up, random_state=1).prepare().simulate(horizon=3000)
    spins = run.get_values('spins.spin').reshape(-1, 64, 64)
    bonds = spins * np.roll(spins, 1, axis=1) + spins * np.roll(spins, 1, axis=2)
    return -bonds.mean(axis=(1, 2))[-1], np.abs(spins[1000:].mean(axis=(1, 2))).mean()


measured = np.array([energy_and_magnetization(up) for up in np.linspace(0.02, 0.3, 12)])
temperatures = np.linspace(0.8, 2 / np.log(1 + np.sqrt(2)) - 1e-6, 300)
coupling = 1 / temperatures
modulus = 2 * np.sinh(2 * coupling) / np.cosh(2 * coupling) ** 2
onsager_energy = -(1 + 2 / np.pi * (2 * np.tanh(2 * coupling) ** 2 - 1) * ellipk(modulus**2)) / np.tanh(2 * coupling)
onsager_magnetization = np.clip(1 - np.sinh(2 * coupling) ** -4, 0, None) ** 0.125
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(measured[:, 0], measured[:, 1], 'o', label='Q2R, 64 x 64')
ax.plot(onsager_energy, onsager_magnetization, color='black', label='Onsager m(u)')
ax.plot([-np.sqrt(2), 0], [0, 0], color='black')
ax.axvline(-np.sqrt(2), color='gray', linestyle='--', label='u_c = -sqrt 2')
ax.set_xlabel('energy per site u')
ax.set_ylabel('mean |m|')
ax.set_title('The automaton orders below the critical energy')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the automaton keeps the Ising energy while the
# magnetisation changes.


def _ising_energy(spins):
    """Return the nearest-neighbour Ising energy of a periodic square lattice."""
    return -(spins * np.roll(spins, 1, axis=0)).sum() - (spins * np.roll(spins, 1, axis=1)).sum()


check_system(Q2rSystem(shape=(128, 128), up=0.1, random_state=0))
spins = Q2rSystem(shape=(32, 32), random_state=0).prepare().simulate(horizon=50).get_lattice('spins.spin')
assert {_ising_energy(frame) for frame in spins} == {_ising_energy(spins[0])}
assert abs(spins[-1].mean()) < abs(spins[0].mean())
