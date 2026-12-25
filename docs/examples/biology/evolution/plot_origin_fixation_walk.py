"""
# Origin-fixation walk

The genome of a monomorphic population of 100 individuals, one column per locus and one row per frame from the oldest
at the top, climbs a landscape of random fields as mutants fix one at a time: from the genome of all `-1`, most loci
switch to their fitter allele, while loci with weak fields keep flipping between the two.
"""

# %%
# The example builds `OriginFixationWalkSystem` with 96 loci, random fields of standard deviation 0.01, no couplings,
# and the per-locus mutation rate 0.01, so mutants of a locus arise at the rate 1. The observer saves every frame with
# the default blueprint, whose primary view is the space-time image of the alleles.

import itertools
import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ, Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex import Tags
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, JumpLaw
from skcomplex.components.laws.utils import reduction, where
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state


class LocusElement(Element):
    """Locus of the genome of a monomorphic population, with an allele of `-1` or `1`.

    Args:
        label:
            The label of the locus or the group of loci.

        s:
            The allele, `-1` or `1`.

        space:
            The lattice whose sites hold one locus each, or `None` for one locus.
    """

    _visual = ('image', {'low': -1.0, 'high': 1.0, 'history': 64})

    def __init__(
        self,
        label: str,
        *,
        s: Annotated[float | Array, ZZ] = -1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.s = s


class SubstitutionInteraction(Interaction):
    """Origin and fixation of mutants that flip one locus of a genome.

    The genome is the one of a monomorphic population.

    Every locus of each of the `N` individuals mutates at the rate `mu`, so mutants of a given locus arise at the rate
    `N mu`. A mutant from the fitness `f` to `f'` fixes with the Moran probability
    `(1 - f / f') / (1 - (f / f')^N)`, so the allele `s` of the locus moves between `-1` and `1` by transitions at the
    product of the two. The fitness is `F0 + sum_i h_i s_i + sum_ij J_ij s_i s_j / 2`, and a flip of locus `i` changes
    it by `-2 s_i (h_i + sum_j J_ij s_j)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of loci.

        N:
            The size of the population.

        mu:
            The rate at which one locus of an individual mutates.

        F0:
            The fitness of a genome without fields and couplings, above the sum of the `|h_i|` and `|J_ij|` so that
            every fitness is positive.

        couplings:
            The symmetric matrix `J` of couplings between loci, with a zero diagonal, or `None` for no couplings.

        state:
            The name of the state of the loci that holds the allele.

        h:
            The random field of every locus, the fitness gained by the allele `1` over the allele `-1`, halved.
    """

    _law_classes = (JumpLaw,)

    def _get_tags(self) -> Tags:
        """Return the tags of the jumps at a rate, the only laws of the interaction."""
        return self._get_variant_tags(self._law_classes)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        N: Annotated[float, RealSet.open(0, oo)] = 100.0,
        mu: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        F0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        couplings: npt.ArrayLike | None = None,
        state: str = 's',
        h: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.N = N
        self.mu = mu
        self.F0 = F0
        self.couplings = couplings
        self.state = state
        self.h = h

    def _get_fitness(self, namespace: SimpleNamespace) -> tuple[Expression, Expression]:
        """Return the local field `h_i + sum_j J_ij s_j` of a locus and the genome fitness."""
        alleles = getattr(namespace.target, self.state)
        if self.couplings is None:
            return namespace.h, namespace.F0 + reduction(namespace.h * alleles)
        couplings = np.asarray(self.couplings, dtype=float)
        return namespace.h + reduction(alleles, weights=couplings), SubstitutionInteraction._get_fitness_of(
            namespace,
            couplings,
        )

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the substitutions of the allele of every locus, from `-1` to `1` and back.

        Args:
            context:
                The namespace of the genome, with `context.target`.
        """
        super()._prepare(context)
        s = context
        alleles = getattr(s.target, self.state)
        local, fitness = self._get_fitness(s)
        ratio = fitness / (fitness - 2 * alleles * local)
        rate = s.N * s.mu * abs((1 - ratio) / (1 - ratio**s.N))
        self.laws_: list[BaseTerm] = [
            DynamicLaw(jumps={'jump': {'frequency': rate * where(alleles == -1.0, 1, 0), 'change': {alleles: 2.0}}}),
            DynamicLaw(jumps={'jump': {'frequency': rate * where(alleles == 1.0, 1, 0), 'change': {alleles: -2.0}}}),
        ]

    @staticmethod
    def _get_fitness_of(namespace: SimpleNamespace, couplings: Array) -> Expression:
        """Return the fitness of the genome of the target group of loci.

        The fitness is `F0 + sum_i h_i s_i + sum_ij J_ij s_i s_j / 2`.
        """
        s = namespace.target.s
        return namespace.F0 + reduction(namespace.h * s) + reduction(s * reduction(s, weights=couplings)) / 2


class OriginFixationWalkSystem(BaseSystem):
    """A monomorphic population that climbs a fitness landscape.

    Mutants arise and fix one at a time.

    Under strong selection and weak mutation the population carries one genome of `loci` alleles `-1` or `1`, and every
    substitution of a mutant moves it to a neighbouring genome. The walk climbs the landscape and settles on the
    stationary distribution `Q ~ f^(N - 1)`, a Boltzmann distribution of the energy `-ln f` at the temperature `1 / (N -
    1)`. Random fields alone, `coupling = 0`, give a landscape with one peak. Couplings `J_ij` of variance `coupling^2 /
    loci` give the rugged landscape of a spin glass, where a small population escapes local peaks. The system has the
    alleles `genome.s` on a one-dimensional lattice of loci, starting from the genome of all `-1`, and the fitness
    `fitness` of the genome.

    Args:
        loci:
            The number of loci of the genome.

        N:
            The size of the population.

        mu:
            The rate at which one locus of an individual mutates.

        field_scale:
            The standard deviation of the random fields `h_i`.

        coupling:
            The scale of the random couplings `J_ij`, or 0 for none.

        F0:
            The fitness of a genome without fields and couplings, above the sum of the `|h_i|` and `|J_ij|` so that
            every fitness is positive.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the fields and couplings.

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
        - Bertin 2021
        - Sella and Hirsh 2005
        - Drossel 2001
    """

    _topics = ('population genetics', 'fitness landscape', 'jump process', 'fixation', 'strong selection weak mutation')

    @staticmethod
    def _get_field_share(s: SimpleNamespace) -> Expression:
        """Return the share `h_i s_i` of one locus in the fitness, with the field `h_i` of the substitution."""
        return s.s * s.substitution.h

    @staticmethod
    def _get_coupling_share(alleles: Array, couplings: Array) -> float:
        """Return the share `sum_ij J_ij s_i s_j / 2` of the couplings in the fitness.

        The couplings are between loci, in the fitness of the genome.
        """
        return float(alleles @ couplings @ alleles / 2)

    @staticmethod
    def _get_genome_fitness(s: SimpleNamespace) -> Expression:
        """Return the fitness of the genome.

        It is the base fitness of the interaction `substitution` and the shares of loci.
        """
        return s.substitution.F0 + s.field_share + s.coupling_share

    @staticmethod
    def _walk_observables(loci: int, couplings: Array | None) -> list[Observable]:
        """Return the shares of the fields and the couplings, and the genome fitness.

        The shares are those in the fitness of the genome, and the fields are those of the substitution.
        """
        matrix = np.zeros((loci, loci)) if couplings is None else np.asarray(couplings)
        return [
            Observable('field_share', OriginFixationWalkSystem._get_field_share, group='genome', kind='sum'),
            Observable(
                'coupling_share',
                group='genome',
                variable='s',
                kind=partial(OriginFixationWalkSystem._get_coupling_share, couplings=matrix),
            ),
            Observable('fitness', OriginFixationWalkSystem._get_genome_fitness),
        ]

    def __init__(
        self,
        *,
        loci: int = 96,
        N: float = 100.0,
        mu: float = 0.01,
        field_scale: float = 0.01,
        coupling: float = 0.0,
        F0: float = 1.0,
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
        self.loci = loci
        self.N = N
        self.mu = mu
        self.field_scale = field_scale
        self.coupling = coupling
        self.F0 = F0

    def _build_system(self) -> System:
        """Return the system of a monomorphic population."""
        rng = check_random_state(self.random_state)
        fields = rng.normal(0.0, self.field_scale, self.loci)
        upper = np.triu(rng.normal(0.0, self.coupling / np.sqrt(self.loci), (self.loci, self.loci)), 1)
        matrix = upper + upper.T
        couplings = matrix if self.coupling else None
        genome = LocusElement('genome', s=-np.ones(self.loci), space=LatticeSpace(self.loci))
        system = System(
            self.label,
            elements=[genome],
            interactions=[
                SubstitutionInteraction(
                    'substitution',
                    target='genome',
                    N=self.N,
                    mu=self.mu,
                    F0=self.F0,
                    couplings=couplings,
                    h=fields,
                ),
            ],
        )
        return system.set_params(observables=tuple(OriginFixationWalkSystem._walk_observables(self.loci, couplings)))


SYSTEM = 'origin_fixation_walk'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    OriginFixationWalkSystem(random_state=0).prepare().simulate(horizon=np.arange(65) * 10, observers=[observer])
)

# %%
# Climbing and the stationary law
# -------------------------------
# Under strong selection and weak mutation the genome visits every genome `sigma` with the probability
# `Q(sigma) ~ f(sigma)^(N - 1)`, the Boltzmann law of the energy `-ln f` at the temperature `1 / (N - 1)`. Without
# couplings the landscape has one peak, of fitness `1 + sum_i |h_i|`. Expanding `ln f` around the mean fitness `f*`
# makes the loci independent, with `<s_i> = tanh((N - 1) h_i / f*)`, so the fitness of the run should climb and then
# fluctuate around the root of `f* = 1 + sum_i h_i tanh((N - 1) h_i / f*)`, below the peak since the drift of a
# population of 100 keeps loci with weak fields mixed. A long run of four loci with couplings, a rugged landscape,
# should spend on each of its 16 genomes the share of time that this law predicts.

fields = OriginFixationWalkSystem(random_state=0).prepare().system_.get_params()['substitution__h']
stationary = 1.0
for _ in range(100):
    stationary = 1 + np.sum(fields * np.tanh(99 * fields / stationary))
small = OriginFixationWalkSystem(loci=4, N=10.0, mu=1.0, field_scale=0.1, coupling=0.3, random_state=1)
alleles = (
    small.set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(5001.0))
    .get_values(
        'genome.s',
    )[100:]
)
visited = np.bincount(((alleles > 0) * 2 ** np.arange(4)).sum(axis=1).astype(int), minlength=16)
genomes = np.array([[2 * bit - 1 for bit in reversed(bits)] for bits in itertools.product((0, 1), repeat=4)])
built = small.prepare().system_
couplings = built.interactions[0].couplings
fitness = (
    1.0 + genomes @ built.get_params()['substitution__h'] + np.einsum('gi,ij,gj->g', genomes, couplings, genomes) / 2
)

fig, (climb, law) = plt.subplots(1, 2, figsize=(10, 4))
climb.plot(trajectory.times, trajectory.get_values('fitness'), label='simulated')
climb.axhline(1 + np.abs(fields).sum(), color='black', linestyle='--', label='peak of the landscape')
climb.axhline(stationary, color='black', linestyle=':', label='stationary f*')
climb.set_xlabel('time')
climb.set_ylabel('fitness f')
climb.set_title('The population climbs the landscape')
climb.legend()
law.bar(np.arange(16), visited / visited.sum(), label='share of time')
law.plot(np.arange(16), fitness**9 / np.sum(fitness**9), 'o', color='black', label='f^(N - 1) / Z')
law.set_xlabel('genome')
law.set_ylabel('probability')
law.set_title('Stationary law of four loci, N = 10')
law.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The time spent on each genome follows the stationary law `f^(N -
# 1)`, a large population climbs to the single peak, and the share of the fields reads the fields of the substitution.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(OriginFixationWalkSystem(random_state=0))
loci, size = 4, 10.0
system = OriginFixationWalkSystem(loci=loci, N=size, mu=1.0, field_scale=0.1, coupling=0.3, random_state=1)
alleles = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(5001.0)).get_values('genome.s')[100:]
visited = np.bincount(((alleles > 0) * 2 ** np.arange(loci)).sum(axis=1).astype(int), minlength=2**loci)
fields = system.system_.get_params()['substitution__h']
couplings = system.system_.interactions[0].couplings
genomes = np.array([[2 * bit - 1 for bit in reversed(bits)] for bits in itertools.product((0, 1), repeat=loci)])
fitness = 1.0 + genomes @ fields + np.einsum('gi,ij,gj->g', genomes, couplings, genomes) / 2
law = fitness ** (size - 1) / np.sum(fitness ** (size - 1))
assert np.abs(visited / visited.sum() - law).max() <= 0.02

system = OriginFixationWalkSystem(loci=16, N=1000.0, mu=0.01, random_state=0)
walk = system.prepare().simulate(horizon=_frames(1000, 10)).get_values('fitness')
fields = system.system_.get_params()['substitution__h']
assert abs(walk[-1] - (1.0 + np.abs(fields).sum())) <= 0.02
assert walk[-1] > walk[0]

system = OriginFixationWalkSystem(loci=6, random_state=0).prepare().system_
fields = system.get_params()['substitution__h']
assert abs(system.prepare().simulate(horizon=0).get_values('field_share')[0] + fields.sum()) <= 1e-6 * abs(fields.sum())
share = system.set_params(substitution__h=2 * fields).prepare().simulate(horizon=0).get_values('field_share')[0]
assert abs(share + 2 * fields.sum()) <= 1e-6 * abs(2 * fields.sum())
