"""Evolution systems: quasispecies and hypercycles.

Quasispecies evolve under mutation and selection, and hypercycles are made of catalytic molecules.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role
from ..common.populations import ReplicatorInteraction


class GenotypeClassElement(Element):
    """Share of a population some number of point mutations from the master sequence.

    Args:
        label:
            The label of the class.

        x:
            The initial share.

    Examples:
        >>> from skcomplex.systems.biology.evolution import GenotypeClassElement
        >>> GenotypeClassElement('k1', x=0.1).x
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x


class MasterSequenceElement(GenotypeClassElement):
    """Share of the population with the fittest genome, in a sharp-peak landscape.

    In the landscape every other genome is less fit.

    The master sequence has fitness 1 and every other genome `1 - sigma`. A genome mutates at one locus with
    probability `u` per generation. The maps of every class hold these parameters of the landscape and read the share
    of the master sequence.

    Args:
        label:
            The label of the class.

        x:
            The initial share.

    Examples:
        >>> from skcomplex.systems.biology.evolution import MasterSequenceElement
        >>> MasterSequenceElement('master', x=1.0).x
        1.0
    """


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

    Examples:
        >>> from skcomplex.systems.biology.evolution import MoleculeElement
        >>> MoleculeElement('molecule', x=0.1).x
        0.1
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

    Examples:
        >>> from skcomplex.systems.biology.evolution import CatalysisInteraction
        >>> CatalysisInteraction('catalysis', target='soup', topology=((0, 1), (1, 0))).topology
        ((0, 1), (1, 0))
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


class EigenQuasispeciesSystem(BaseSystem):
    """The linear chain system of a population around a master sequence.

    It holds the shares of a population at every number of mutations from the master sequence.

    Below the error threshold, `u < sigma`, a quasispecies forms around the master sequence, whose share settles at `x0
    = 1 - u / sigma`. Above it the master sequence is lost, the error catastrophe. Back mutations and multiple mutations
    are neglected, so the chain holds only forward mutations, and the last class collects the far mutants. The system
    has the shares `master.x` and `k1.x` to `k<classes>.x`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        classes:
            The number of classes of mutants after the master sequence.

        u:
            The mutation rate per genome and generation.

        sigma:
            The selective disadvantage of the mutants.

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

    References:
        - Eigen 1971
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.evolution import EigenQuasispeciesSystem
        >>> [element.label for element in EigenQuasispeciesSystem(classes=2).prepare().system_.elements]
        ['master', 'k1', 'k2']
    """

    _horizon = np.arange(101.0)

    _topics = ('quasispecies', 'error threshold', 'discrete map', 'mutation', 'selection')

    def __init__(
        self,
        *,
        classes: int = 12,
        u: float = 0.3,
        sigma: float = 0.5,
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
        self.classes = classes
        self.u = u
        self.sigma = sigma

    @staticmethod
    def _get_mean_fitness(master: SimpleNamespace, sigma: Expression) -> Expression:
        """Return the mean fitness of a population around a master sequence.

        The mean fitness is `x0 + (1 - sigma) (1 - x0)`.
        """
        return master.x + (1 - sigma) * (1 - master.x)

    def _replicate_master(self, s: SimpleNamespace) -> Expression:
        """Return the next share of the master sequence, replicated without mutation.

        The share is `x0 (1 - u) / <W>`.
        """
        master = s.target
        return master.x * (1 - s.u) / self._get_mean_fitness(master, s.sigma)

    def _replicate_mutants(self, s: SimpleNamespace, *, first: bool, last: bool) -> list[BaseLaw]:
        """Return the update of the share of a class of mutants.

        The share is `(u W_{k-1} x_{k-1} + kept (1 - sigma) x_k) / <W>`.

        The sources are the class one mutation closer to the master sequence and the master sequence. The fitness of the
        source is 1 for the first class, whose source is the master sequence, and the last class keeps its own mutants.
        """
        source, master = s.source, s.master
        u, sigma = s.u, s.sigma
        source_fitness = 1 if first else 1 - sigma
        kept = 1 if last else 1 - u
        gained = u * source_fitness * source.x + kept * (1 - sigma) * s.target.x
        return [UpdateLaw(s.target.x, gained / self._get_mean_fitness(master, sigma))]

    def _build_system(self) -> System:
        """Return the system of shares of a population around a master sequence."""
        labels = ['master', *(f'k{k}' for k in range(1, self.classes + 1))]
        landscape = {'u': self.u, 'sigma': self.sigma}
        elements = [
            MasterSequenceElement('master', x=1.0),
            *(GenotypeClassElement(label) for label in labels[1:]),
        ]
        selection = Interaction(
            'selection',
            roles={'target': 'master'},
            laws=lambda s: [UpdateLaw(s.target.x, self._replicate_master(s))],
            params=landscape,
        )
        mutations = [
            Interaction(
                f'mutation_{target}',
                roles={'target': target, 'source': source, 'master': 'master'},
                laws=partial(self._replicate_mutants, first=source == 'master', last=target == labels[-1]),
                params=landscape,
            )
            for source, target in itertools.pairwise(labels)
        ]
        interactions = [selection, *mutations]
        return System(self.label, elements=elements, interactions=interactions)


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

    `simulate()` runs to time 50 in frames 0.5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.evolution import HypercyclesSystem
        >>> HypercyclesSystem(molecules=3).prepare().system_.interactions[0].topology
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    """

    _horizon = np.arange(101) * 0.5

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
