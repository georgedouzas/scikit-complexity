"""Statistical mechanics systems.

The module covers gases, fluids, and spin systems.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.components.interactions import BaseInteraction
from ....core.components.spaces import ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SymplecticSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state
from ...general.elements import PointElement
from ..common.particles import InertiaInteraction, LangevinThermostatInteraction, LennardJonesInteraction


class GasMoleculeElement(PointElement):
    """Molecule of an ideal gas, drawn as a point coloured by its velocity.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import GasMoleculeElement
        >>> GasMoleculeElement('molecule', x=[0.0, 1.0]).x
        [0.0, 1.0]
    """

    _visual = ('points', {'position': 'x', 'color_by': "x'", 'states': ()})


class IdealGasSystem(BaseSystem):
    """An ideal gas of non-interacting molecules in a reflecting box.

    Positions are uniform in the box and velocity components are normal with variance `kT / mass`, with the mean
    velocity removed. The molecules need no law: given their starting velocities `x'`, they keep them between the
    walls, as Newton's first law says. The interaction `inertia` holds their mass, which the forces added to the
    system read as `s.inertia.mass`. The molecules are drawn as points colored by speed.

    `simulate()` runs to time 2 in frames 0.01 apart by default.

    Args:
        n_molecules:
            The number of molecules.

        kT:
            The temperature in energy units.

        size:
            The side of the box.

        n_dim:
            The number of dimensions.

        mass:
            The mass of every molecule.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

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
        - Maxwell 1860

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import IdealGasSystem
        >>> gas = IdealGasSystem(n_molecules=1000, random_state=0).prepare().system_.elements[0]
        >>> gas.label, type(gas).__name__, gas.n_members
        ('gas', 'GasMoleculeElement', 1000)
    """

    _horizon = np.arange(201) * 0.01

    _topics = ('gas', 'ode', 'boundary')

    def __init__(
        self,
        *,
        n_molecules: int = 500,
        kT: float = 1.0,
        size: float = 1.0,
        n_dim: int = 2,
        mass: float = 1.0,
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
        self.n_molecules = n_molecules
        self.kT = kT
        self.size = size
        self.n_dim = n_dim
        self.mass = mass

    def _build_system(self) -> System:
        """Return the molecules at uniform positions with thermal velocities."""
        rng = check_random_state(self.random_state)
        velocities = rng.normal(0.0, np.sqrt(self.kT / self.mass), size=(self.n_molecules, self.n_dim))
        velocities -= velocities.mean(axis=0)
        box = ContinuousSpace(extent=[self.size] * self.n_dim, boundary='reflecting')
        molecules = GasMoleculeElement(
            'gas',
            x=rng.uniform(0.0, self.size, size=(self.n_molecules, self.n_dim)),
            values={"x'": velocities},
            n_members=self.n_molecules,
            space=box,
        )
        inertia = InertiaInteraction('inertia', target='gas', mass=self.mass)
        return System(self.label, elements=[molecules], interactions=[inertia], space=box)


class LennardJonesFluidSystem(BaseSystem):
    """Lennard-Jones particles in a periodic square box.

    A thermostat optionally holds the particles at a temperature.

    The system has the particle group `fluid` in two dimensions, whose mass the interaction `inertia` holds.

    `simulate()` runs to time 0.5 in frames 0.005 apart by default.

    Args:
        n_particles:
            The number of particles.

        density:
            The number of particles per unit area.

        temperature:
            The temperature of the Langevin thermostat, or `None` for constant energy. A thermostat makes the system
            stochastic, so it runs with the Euler-Maruyama solver instead of the default velocity Verlet.

        cutoff:
            The distance beyond which pairs do not interact.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial jitter and velocities.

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
        - Lennard-Jones 1924
        - Verlet 1967

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import LennardJonesFluidSystem
        >>> LennardJonesFluidSystem(n_particles=100).prepare().system_.elements[0].n_members
        100
    """

    _horizon = np.arange(101) * 0.005

    _topics = ('molecular dynamics', 'pair potential', 'ode')

    def __init__(
        self,
        *,
        n_particles: int = 400,
        density: float = 0.5,
        temperature: float | None = None,
        cutoff: float = 2.5,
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
        self.n_particles = n_particles
        self.density = density
        self.temperature = temperature
        self.cutoff = cutoff

    def _build_system(self) -> System:
        """Return the particles on a jittered grid, with an optional thermostat."""
        rng = check_random_state(self.random_state)
        size = float(np.sqrt(self.n_particles / self.density))
        side = int(np.ceil(np.sqrt(self.n_particles)))
        spacing = size / side
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[: self.n_particles]
        positions = np.mod((grid + 0.5) * spacing + rng.normal(0, 0.02 * spacing, (self.n_particles, 2)), size)
        velocities = rng.normal(0, np.sqrt(self.temperature or 1.0), (self.n_particles, 2))
        velocities -= velocities.mean(axis=0)
        interactions: list[BaseInteraction] = [
            InertiaInteraction('inertia', target='fluid'),
            LennardJonesInteraction('lj', target='fluid', cutoff=self.cutoff),
        ]
        if self.temperature is not None:
            interactions.append(
                LangevinThermostatInteraction('thermostat', target='fluid', temperature=self.temperature),
            )
        box = ContinuousSpace(extent=(size, size), boundary='periodic')
        fluid = PointElement('fluid', x=positions, values={"x'": velocities}, n_members=self.n_particles, space=box)
        solver = SymplecticSolver() if self.temperature is None else 'auto'
        return System(self.label, elements=[fluid], interactions=interactions, space=box, solver=solver)
