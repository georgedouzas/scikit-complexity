"""
# FHP lattice gas

Particles hop along the six directions of a triangular lattice and collide at the sites, conserving their number and
their momentum. A dense disc in a uniform gas spreads as a ring of sound and then diffuses, so the gas behaves as a
fluid at large scales. The view shows the number of particles of every hexagonal cell at the end of the run.
"""

# %%
# The example builds `FHPLatticeGasSystem` on a periodic 64 x 64 triangular lattice, where every channel is
# occupied with probability 0.2, or 0.6 inside a disc at the centre. The observer saves every step with the default
# blueprint, whose primary view shows the particle number of every cell.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.lattice_gases import (
    CHANNELS,
    DIRECTIONS,
    LatticeGasCollisionInteraction,
    LatticeGasPropagationInteraction,
    ParticleCountInteraction,
)
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class FHPSiteElement(Element):
    """Sites of the FHP-I lattice gas.

    Every site has one boolean channel per direction of the triangular lattice, and the number `density` of its
    particles.

    Args:
        label:
            The label of the site or the lattice of sites.

        n0:
            The initial occupation of the channel at 0 degrees.

        n1:
            The initial occupation of the channel at 60 degrees.

        n2:
            The initial occupation of the channel at 120 degrees.

        n3:
            The initial occupation of the channel at 180 degrees.

        n4:
            The initial occupation of the channel at 240 degrees.

        n5:
            The initial occupation of the channel at 300 degrees.

        density:
            The initial number of particles at the site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        n0: object = 0.0,
        n1: object = 0.0,
        n2: object = 0.0,
        n3: object = 0.0,
        n4: object = 0.0,
        n5: object = 0.0,
        density: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n0 = n0
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.n4 = n4
        self.n5 = n5
        self.density = density


class FHPLatticeGasSystem(BaseSystem):
    """The FHP-I lattice gas on a periodic triangular lattice.

    A dense disc spreads into the gas.

    Every channel of every site is occupied at random with probability `density`, or `bump` inside a disc at the centre
    of the lattice, so the excess density spreads as a sound wave and then diffuses. The system has the channels
    `gas.n0` to `gas.n5` and the particle numbers `gas.density`.

    Args:
        shape:
            The number of rows and columns of the triangular lattice.

        density:
            The occupation probability of a channel outside the disc.

        bump:
            The occupation probability of a channel inside the disc.

        radius:
            The radius of the disc in lattice spacings, or `None` for a sixth of the smaller side.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial occupations.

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
        - Frisch, Hasslacher, and Pomeau 1986
        - Dilão 2023
    """

    _topics = ('lattice', 'lattice gas', 'stochastic', 'conservation')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        density: float = 0.2,
        bump: float = 0.6,
        radius: float | None = None,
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
        self.density = density
        self.bump = bump
        self.radius = radius

    def _build_system(self) -> System:
        """Return the system of the gas, built from its model parameters."""
        space = LatticeSpace(tuple(self.shape), geometry='triangular').prepare()
        positions = space.positions_
        centre = positions.mean(axis=0)
        size = min(space.shape_) / 6 if self.radius is None else self.radius
        inside = np.linalg.norm(positions - centre, axis=1) < size
        probability = np.where(inside, self.bump, self.density)[:, None]
        occupied = (check_random_state(self.random_state).random((space.size_, DIRECTIONS)) < probability).astype(
            float,
        )
        channels = {name: occupied[:, direction] for direction, name in enumerate(CHANNELS)}
        gas = FHPSiteElement('gas', density=occupied.sum(axis=1), space=space, **channels)
        return System(
            self.label,
            elements=[gas],
            interactions=[
                LatticeGasCollisionInteraction('collision', target='gas', geometry='triangular'),
                LatticeGasPropagationInteraction('propagation', target='gas', geometry='triangular'),
                ParticleCountInteraction('count', target='gas', channels=CHANNELS),
            ],
        )


SYSTEM = 'fhp_lattice_gas'

system = FHPLatticeGasSystem(shape=(64, 64), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=120)

# %%
# Conservation and the spreading disc
# -----------------------------------
# Collisions keep the number of particles and the momentum `sum_k n_k c_k` of every site, and propagation only moves
# them, so both totals should stay at their initial values at every step. The excess density of the disc should leave
# the centre and spread over the lattice, so the mean particle number within the disc should fall towards the mean of
# the whole gas.

channels = np.stack([trajectory.get_values(f'gas.n{direction}').astype(float) for direction in range(6)])
angles = np.arange(6) * np.pi / 3
totals = channels.sum(axis=2)
momentum = np.stack([np.cos(angles) @ totals, np.sin(angles) @ totals])
positions = LatticeSpace((64, 64), geometry='triangular').prepare().positions_
disc = np.linalg.norm(positions - positions.mean(axis=0), axis=1) < 64 / 6
density = trajectory.get_values('gas.density')

fig, (conserved, spread) = plt.subplots(1, 2, figsize=(10, 4))
conserved.plot(trajectory.times, totals.sum(axis=0) - totals.sum(axis=0)[0], label='particle number')
conserved.plot(trajectory.times, momentum[0] - momentum[0, 0], label='momentum x')
conserved.plot(trajectory.times, momentum[1] - momentum[1, 0], '--', label='momentum y')
conserved.set_xlabel('time step')
conserved.set_ylabel('change from the start')
conserved.set_title('Mass and momentum are conserved')
conserved.legend()
spread.plot(trajectory.times, density[:, disc].mean(axis=1), label='inside the disc')
spread.plot(trajectory.times, density[:, ~disc].mean(axis=1), label='outside the disc')
spread.axhline(density[0].mean(), color='black', linestyle='--', label='mean of the gas')
spread.set_xlabel('time step')
spread.set_ylabel('particles per cell')
spread.set_title('The dense disc spreads into the gas')
spread.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the FHP gas on a periodic 64 x 64 lattice keeps its
# particle number and momentum for 500 steps.

check_system(FHPLatticeGasSystem(shape=(64, 64), random_state=0))
gas = FHPLatticeGasSystem(shape=(64, 64), random_state=0).prepare().simulate(horizon=500)
occupations = np.stack([gas.get_values(f'gas.n{direction}').astype(float).sum(axis=1) for direction in range(6)])
angles = np.arange(6) * np.pi / 3
momentum = np.stack([np.cos(angles) @ occupations, np.sin(angles) @ occupations])
assert len(gas.times) == 501
assert np.all(occupations.sum(axis=0) == occupations.sum(axis=0)[0])
assert np.allclose(momentum, momentum[:, :1], rtol=0, atol=1e-9)
assert np.array_equal(gas.get_values('gas.density').sum(axis=1), occupations.sum(axis=0))
