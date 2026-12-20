"""
# XY system

Planar spins on a square lattice prefer to point like their neighbours. Quenched from random angles to a low
temperature, they align over large smooth domains, but the alignment winds around isolated points, vortices and
antivortices, which the spins cannot unwind locally and which annihilate only in pairs. Above the
Kosterlitz-Thouless temperature, near 0.89, free vortices proliferate.
"""

# %%
# A 64 x 64 lattice starts from random angles at the temperature 0.3. The default blueprint colors the angle of every
# spin around a cyclic palette, so a vortex is a point where all the colors meet.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.spins import ThermalSamplingInteraction
from shared.physics.statistical_mechanics_spins import IsingSystem
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MetropolisSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import System
from skcomplex.core.types import Indices, Observable, Period, Role, check_random_state


class XYSpinElement(Element):
    """Planar spin of the XY system, an angle `theta`.

    An `XYSamplingInteraction` rotates the angles by Monte Carlo sweeps, with the coupling and the temperature of the
    interaction.

    Args:
        label:
            The label of the spin or the lattice group.

        theta:
            The initial angle.

        space:
            The lattice of the spins, or `None` for one spin.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.theta = theta


class XYSamplingInteraction(ThermalSamplingInteraction):
    """Boltzmann weight of planar spins at angles `theta`, whose local energy is `-J sum_j cos(theta - theta_j)`.

    The coupling `J` and the temperature are parameters of the interaction, and the `MetropolisSolver` of the system
    rotates the angles by a uniform number in `[-width, width]`, `MetropolisSolver(moves={'spins.theta': 'rotate'},
    width=1.0)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of spins.

        J:
            The coupling between neighbouring spins.

        temperature:
            The temperature in units of the coupling, which a schedule can change during a run.

        state:
            The name of the state that holds the angle.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        J: float = 1.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 0.5,
        state: str = 'theta',
    ) -> None:
        super().__init__(label, target=target, state=state, energy=self._get_energy, temperature=temperature)
        self.J = J

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-J sum_j cos(theta - theta_j)` of a spin."""
        angle, other = getattr(namespace.target, self.state), getattr(namespace.target.other, self.state)
        return -namespace.J * neighbors(cos(angle - other))


class XYSystem(systems.BaseSystem):
    """The XY system of planar spins on a torus.

    Its vortices bind below the Kosterlitz-Thouless point.

    The system has the angles `spins.theta` and records the observable `energy`, the total energy
    `-J sum cos(theta_i - theta_j)` over the neighbour pairs of the lattice.

    Args:
        shape:
            The side of the square lattice, or its shape.

        temperature:
            The temperature in units of the coupling.

        J:
            The coupling between neighbouring spins.

        width:
            The largest change of a proposed rotation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the random initial angles, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for the Metropolis rotations of `width`, the name of a solver, or a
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
            The shape is invalid, named in the message.

    References:
        - Kosterlitz and Thouless 1973
        - Jensen 2023
    """

    _topics = ('lattice', 'Monte Carlo', 'vortices', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 64,
        temperature: float = 0.5,
        J: float = 1.0,
        width: float = 1.0,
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
        self.temperature = temperature
        self.J = J
        self.width = width

    @staticmethod
    def _get_energy(pairs: Indices, J: float, t: float, values: Mapping[str, object]) -> float:
        """Return the total energy `-J sum cos(theta_i - theta_j)` of the angles."""
        del t
        angles = np.asarray(values['spins.theta'], dtype=float)
        first, second = pairs[:, 0], pairs[:, 1]
        return float(-J * np.cos(angles[first] - angles[second]).sum())

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The shape is invalid, named in the message.
        """
        super()._check()
        IsingSystem._check_shape(self._get_owner(), self.shape)

    def _build_system(self) -> systems.System:
        """Return the planar spins of a torus at random angles."""
        shape = IsingSystem._get_square(self.shape)
        angles = check_random_state(self.random_state).uniform(0, 2 * np.pi, size=shape)
        space = LatticeSpace(shape)
        energy = Observable('energy', function=partial(XYSystem._get_energy, IsingSystem._get_pairs(space), self.J))
        return systems.System(
            self.label,
            elements=[XYSpinElement('spins', theta=angles.ravel(), space=space)],
            interactions=[XYSamplingInteraction('sampling', target='spins', J=self.J, temperature=self.temperature)],
            solver=MetropolisSolver(moves={'spins.theta': 'rotate'}, width=self.width),
            observables=() if self.observables else (energy,),
        )


SYSTEM = 'xy'


def wrap_angle(angles):
    """Return angles in `(-pi, pi]`."""
    return np.angle(np.exp(1j * np.asarray(angles)))


system = XYSystem(shape=64, temperature=0.3, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# Vortices and energy against temperature
# ---------------------------------------
# A vortex is a plaquette around which the angle differences, wrapped into `(-π, π]`, add up to a full turn. Their
# density should be small below the Kosterlitz-Thouless point and rise steeply above it. At low temperature the energy
# per spin should follow the spin-wave line `-2 J + T / 2`, one half of `T` per quadratic mode, and rise above it once
# vortices appear.


def measure(temperature):
    """Return the vortex density and the energy per spin over the last 100 of 400 sweeps from random angles."""
    run = XYSystem(shape=32, temperature=temperature, random_state=1).prepare().simulate(horizon=400)
    theta = np.asarray(run.get_lattice('spins.theta'))[-100:]
    right, down = np.roll(theta, -1, axis=-1), np.roll(theta, -1, axis=-2)
    energy = -(np.cos(theta - right) + np.cos(theta - down)).mean()
    winding = wrap_angle(right - theta) + wrap_angle(np.roll(right, -1, -2) - right)
    winding += wrap_angle(down - np.roll(right, -1, -2)) + wrap_angle(theta - down)
    return np.mean(np.abs(winding) > np.pi), energy


temperatures = np.array([0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
density, energy = np.array([measure(temperature) for temperature in temperatures]).T
fig, (vortices, energies) = plt.subplots(1, 2, figsize=(11, 4))
vortices.plot(temperatures, density, 'o-')
vortices.axvline(0.89, color='grey', linestyle=':', label='Kosterlitz-Thouless')
vortices.set_xlabel('temperature')
vortices.set_ylabel('vortices per plaquette')
vortices.set_title('Free vortices appear near the transition')
vortices.legend()
energies.plot(temperatures, energy, 'o', label='simulated')
energies.plot(temperatures, -2 + temperatures / 2, '--', color='black', label='spin waves, -2J + T/2')
energies.set_xlabel('temperature')
energies.set_ylabel('energy per spin')
energies.set_title('Spin waves at low temperature')
energies.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Aligned planar spins stay aligned when cold, a cold lattice
# orders, and the energy sums the cosines of neighbours.

check_system(XYSystem(shape=64, temperature=0.3, random_state=0))
sites = Element('sites', values={'theta': 0.0}, space=LatticeSpace((12, 12)))
rotate = MetropolisSolver(moves={'sites.theta': 'rotate'}, width=0.5)
sampling = XYSamplingInteraction('xy', target='sites', temperature=0.1)
lattice = System(elements=[sites], interactions=[sampling], solver=rotate, random_state=0).prepare()
angles = np.asarray(lattice.simulate(horizon=100).get_values('sites.theta'))
assert np.abs(np.exp(1j * angles[-1]).mean()) > 0.9
cold = XYSystem(shape=16, temperature=0.2, random_state=0)
components = cold.prepare().system_
components = components.set_params(solver=components.solver, random_state=0).prepare()
values = components.simulate(horizon=np.arange(4) * 100.0).states[-1]
assert np.abs(np.exp(1j * values).mean()) > 0.8
xy = XYSystem(shape=6, random_state=0).prepare().simulate(horizon=0)
angles = xy.get_values('spins.theta')[0].reshape(6, 6)
cosines = sum(np.cos(angles - np.roll(angles, 1, axis=axis)).sum() for axis in (0, 1))
assert math.isclose(xy.get_values('energy')[0], -cosines, rel_tol=1e-6)
