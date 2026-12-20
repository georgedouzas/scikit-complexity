"""
# Hypercycles

Self-replicating molecules that catalyse each other in a ring keep every member alive, although some replicate faster
than others. With five or more molecules and equal or nearly equal growth rates the concentrations chase each other
round the ring: each molecule in turn dominates the soup, boosts the next one, and gives way to it. Growth rates that
differ strongly break the ring instead, so some molecules die out and the others settle at a fixed point.
"""

# %%
# The example builds `HypercyclesSystem` as a ring of six molecules whose own growth rates differ only slightly,
# `alpha = 0.01`, so that catalysis dominates. The observer saves every frame with the default blueprint, whose primary
# view is the time series of the concentrations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import ReplicatorInteraction
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role


class MoleculeElement(Element):
    """Self-replicating molecule of a prebiotic soup.

    It has its concentration `x`, which `CatalysisInteraction` grows at a rate of its own.

    Args:
        label:
            The label of the molecule or of the group of molecules.

        x:
            The initial concentration.

        n_members:
            The number of molecules, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class CatalysisInteraction(ReplicatorInteraction):
    """Catalysed replication of the molecules of a group.

    A common outflow keeps the total at 1.

    Molecule `i` replicates at the rate `f_i = lambda_i + omega sum_j T_ij x_j`, with its own growth `lambda_i` and the
    0 or 1 topology `T` of the catalytic links read as the weights of a total over the molecules. The outflow is the
    total replication, so the concentrations follow the replicator equation `dx_i/dt = x_i (f_i - sum_j x_j f_j)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of molecules.

        omega:
            The catalytic rate of a link.

        topology:
            The catalytic links, 1 where molecule `j` catalyses molecule `i`.

        growth:
            The rate of replication without catalysis of every molecule.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        topology: Sequence[Sequence[float]] = ((0.0, 1.0), (1.0, 0.0)),
        growth: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label, target=target)
        self.omega = omega
        self.topology = topology
        self.growth = growth

    def _check_fitness(self) -> None:
        """Leave the fitness unchecked, since the catalysis derives it from its topology."""

    def _get_fitness(self, namespace: SimpleNamespace) -> Expression:
        """Return the catalysed growth `lambda_i + omega sum_j T_ij x_j` of a molecule.

        Args:
            namespace:
                The namespace of the symbols the fitness can use, with the namespace of the target.

        Returns:
            fitness:
                The fitness of the molecule.
        """
        molecule = namespace.target
        fitness: Expression = namespace.growth + namespace.omega * reduction(
            molecule.x,
            weights=np.asarray(self.topology, dtype=float),
        )
        return fitness


class HypercyclesSystem(BaseSystem):
    """A hypercycle of self-replicating molecules.

    The catalysis of the network keeps a set of them alive.

    The growth rates rise as `lambda_i = alpha i`. In a `'cycle'`, every molecule catalyses the next one. Up to four
    molecules the interior fixed point is stable. From five, with equal rates (`alpha = 0`), the interior fixed point
    `x_i = 1 / n` is a saddle whose leading eigenvalue has real part `omega cos(2 pi / n) / n`, and all molecules
    oscillate on a stable limit cycle without dying out. Rates that differ (`alpha > 0`) can break the cycle: with
    `alpha = 0.1` five molecules lose one member and the others settle at a fixed point, while six with `alpha = 0.01`
    keep oscillating. In a `'complete'` network every molecule catalyses every other, and about `sqrt(2 omega / alpha)`
    of the fastest replicators survive while the others die out. The system has the concentrations `soup.x` of the
    molecules, members of the group `soup`.

    Args:
        molecules:
            The number of molecules.

        alpha:
            The step of the autocatalytic growth rates.

        omega:
            The catalytic rate of a link.

        topology:
            `'cycle'` or `'complete'`.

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

    Raises:
        ValidationError:
            The topology is unknown.

    References:
        - Eigen and Schuster 1977
        - Gros 2015
    """

    _topics = ('hypercycle', 'autocatalysis', 'prebiotic', 'ode')

    def __init__(
        self,
        *,
        molecules: int = 4,
        alpha: float = 0.1,
        omega: float = 1.0,
        topology: str = 'cycle',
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
        self.molecules = molecules
        self.alpha = alpha
        self.omega = omega
        self.topology = topology

    def _build_system(self) -> System:
        """Return the system of a hypercycle of self-replicating molecules."""
        if self.topology == 'cycle':
            links = np.roll(np.eye(self.molecules), 1, axis=0)
        elif self.topology == 'complete':
            links = 1 - np.eye(self.molecules)
        else:
            error_msg = f'Unknown topology {self.topology!r}. Use cycle or complete.'
            raise ValidationError(error_msg)
        soup = MoleculeElement(
            'soup',
            x=[1 / self.molecules] * self.molecules,
            n_members=self.molecules,
        )
        catalysis = CatalysisInteraction(
            'catalysis',
            target='soup',
            omega=self.omega,
            topology=tuple(tuple(float(value) for value in row) for row in links),
            growth=[float(self.alpha * index) for index in range(1, self.molecules + 1)],
        )
        return System(self.label, elements=[soup], interactions=[catalysis])


SYSTEM = 'hypercycles'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    HypercyclesSystem(molecules=6, alpha=0.01, topology='cycle')
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(291.0))
)

# %%
# Cycle against complete network
# ------------------------------
# In the ring every molecule should keep coming back, so on a logarithmic scale each concentration should rise and
# fall periodically without dying out. When every molecule catalyses every other, the fastest replicators should take
# over instead: about `sqrt(2 omega / alpha) ≈ 4.5` of them survive for `alpha = 0.1` and the slowest die out.

ring = trajectory
complete = (
    HypercyclesSystem(molecules=10, topology='complete')
    .prepare()
    .simulate(horizon=np.arange(401) * 0.5)
    .get_values('soup.x')
)
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.semilogy(ring.times, ring.get_values('soup.x'))
left.set_ylim(1e-5, 1)
left.set_xlabel('time')
left.set_ylabel('concentration (log scale)')
left.set_title('Ring of six: the molecules take turns')
right.bar(np.arange(1, 11), complete[-1])
right.set_xlabel('molecule (faster replicators to the right)')
right.set_ylabel('final concentration')
right.set_title(f'Complete network of ten: {np.sum(complete[-1] > 1e-3)} survive')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; a hypercycle keeps the simplex and every molecule, a complete
# network selects, and five molecules oscillate with equal rates and lose a member with unequal ones.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with a solver and a seed it does not hold, if given."""
    if solver is not None:
        system.set_params(solver=solver)
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


PRECISE = ScipyODESolver(method='DOP853', rtol=1e-12, atol=1e-14)


check_system(HypercyclesSystem(molecules=6, alpha=0.01, topology='cycle'))
assert '\nReferences:\n' in str(HypercyclesSystem.__doc__)
system = HypercyclesSystem(molecules=4).prepare().system_
assert system.elements[0].n_members == 4
concentrations = _run_until(system, 1500, dt=10.0, solver=PRECISE).get_values('soup.x')
assert np.abs(concentrations.sum(axis=1) - 1).max() < 1e-10
assert concentrations[-1].min() > 0.01
assert np.abs(concentrations[-1] - concentrations[-2]).max() < 1e-4
complete = _run_until(HypercyclesSystem(molecules=20, alpha=1.0, omega=50.0, topology='complete'), 50, dt=1.0)
assert abs(np.sum(complete.get_values('soup.x')[-1] > 1e-3) - 10) <= 1

start = {'soup.x': [0.22, 0.18, 0.2, 0.2, 0.2]}
frames = np.arange(6001) * 0.5
equal = HypercyclesSystem(molecules=5, alpha=0.0, omega=1.0).prepare(start).simulate(horizon=frames)
half = equal.get_values('soup.x')[len(equal.times) // 2 :]
assert half.min(axis=0).min() > 1e-4
assert (half.max(axis=0) - half.min(axis=0)).min() > 0.5
unequal = HypercyclesSystem(molecules=5, alpha=0.1, omega=1.0).prepare(start).simulate(horizon=frames)
concentrations = unequal.get_values('soup.x')
tenth = concentrations[-len(unequal.times) // 10 :]
assert concentrations[-1].min() < 1e-3
assert (tenth.max(axis=0) - tenth.min(axis=0)).max() < 1e-6
