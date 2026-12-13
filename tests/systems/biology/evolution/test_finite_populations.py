"""Test the `_finite_populations` module of `skcomplex.systems.biology.evolution`."""

import itertools
from typing import ClassVar

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems import all_systems
from skcomplex.systems.biology.evolution import (
    AdaptiveClimbingSystem,
    IndividualElement,
    MoranProcessSystem,
    MoranStepInteraction,
    NKLandscapeSystem,
    TangledNatureSystem,
)

from ..conftest import _run_until

ECOLOGY = {
    'CompetitionSystem',
    'MutualismSystem',
    'FoodWebsSystem',
    'RosenzweigMacarthurSystem',
    'NicholsonBaileySystem',
    'LotkaVolterraWithHarvestingSystem',
    'VaryingCapacityLogisticSystem',
    'MangroveSuccessionSystem',
    'AgentBasedLotkaVolterraSystem',
    'StigmergicPredatorPreySystem',
    'MeadowCapacitySystem',
    'NeutralMacroecologySystem',
    'StochasticPredatorPreySystem',
}
EPIDEMIOLOGY = {
    'SISSystem',
    'SIRSSystem',
    'AgentBasedSIRSystem',
    'RandomWalkerEpidemicsSystem',
    'HeterogeneousMeanFieldSISSystem',
    'MetapopulationSystem',
    'DelayedSIRSSystem',
}
EVOLUTION = {
    'ReplicatorDynamicsSystem',
    'MoranProcessSystem',
    'EigenQuasispeciesSystem',
    'HypercyclesSystem',
    'NKLandscapeSystem',
    'TangledNatureSystem',
    'AdaptiveClimbingSystem',
    'RockPaperScissorsSystem',
}
DILEMMA = ((3, 0), (5, 1))
FIXATION_RUNS = 200


class RecordingMoranStepInteraction(MoranStepInteraction):
    """Moran step that records the traits it evaluates and the fitness it returns."""

    records: ClassVar[list[tuple[np.ndarray, np.ndarray]]] = []

    def _evaluate(self, strategies, system):
        """Return the fitness of the traits, and record both."""
        fitness = super()._evaluate(strategies, system)
        RecordingMoranStepInteraction.records.append((np.ravel(strategies).copy(), fitness.copy()))
        return fitness


def _get_payoff_fitness(traits, payoff, w):
    """Return the fitness `1 - w + w pi` of every trait at the count of trait 1."""
    (a, b), (c, d) = payoff
    n, i = len(traits), np.sum(traits == 1)
    mutant = (a * (i - 1) + b * (n - i)) / (n - 1)
    resident = (c * i + d * (n - i - 1)) / (n - 1)
    return np.where(traits == 1, 1 - w + w * mutant, 1 - w + w * resident)


def _get_fixed_share(system, runs, until):
    """Return the share of seeded runs whose last frame holds only mutants."""
    ends = [
        system.set_params(random_state=seed).prepare().simulate(horizon=until).get_values('mutants')[-1]
        for seed in range(runs)
    ]
    return np.mean(np.asarray(ends) == system.n_individuals)


@pytest.mark.parametrize(
    ('field', 'names'),
    [('biology/ecology', ECOLOGY), ('biology/epidemiology', EPIDEMIOLOGY), ('biology/evolution', EVOLUTION)],
)
def test_all_systems_lists_subfield(field, names):
    """Test that `all_systems` lists the systems of a subfield with descriptions and references."""
    systems = dict(all_systems(field=field))
    assert names <= set(systems)
    assert all('\nReferences:\n' in str(systems[name].__doc__) for name in names)


def test_moran_fixation_probability():
    """Test that a fitter mutant fixes with the probability `(1 - 1 / r) / (1 - 1 / r^N)`."""
    fixed = []
    for seed in range(60):
        trajectory = _run_until(MoranProcessSystem(n_individuals=10, selection=0.5), 60, random_state=seed)
        traits = trajectory.get_agents('population', 60).values['trait']
        assert len(np.unique(traits)) == 1
        fixed.append(traits[0] == 1)
    assert np.mean(fixed) == pytest.approx((1 - 1 / 1.5) / (1 - 1 / 1.5**10), abs=0.15)


def test_moran_mutation_diffuses_traits():
    """Test that mutation spreads the traits of a Moran population along the trait axis."""
    trajectory = _run_until(MoranProcessSystem(n_individuals=30, mutants=0, mutation=0.5), 50, random_state=0)
    assert np.ptp(trajectory.get_agents('population', 50).values['trait']) > 0


def test_tangled_nature_population_persists_and_diversifies():
    """Test that the Tangled Nature population persists and mutants spread over several types."""
    trajectory = _run_until(TangledNatureSystem(random_state=1), 20, random_state=0)
    final = trajectory.get_agents('organisms', 20).values['trait']
    assert trajectory.get_values('organisms.count').min() > 0
    assert len(np.unique(final)) > 3


def test_adaptive_climbing_improves_and_small_populations_escape():
    """Test that large populations only climb, and a single always mutating individual escapes to lower fitness."""
    large = _run_until(AdaptiveClimbingSystem(n_individuals=10, u=0.1), 100, random_state=0)
    fitness = [large.get_agents('population', frame).values['fitness'][0] for frame in range(101)]
    assert np.all(np.diff(fitness) >= 0)
    assert fitness[-1] > fitness[0]
    single = _run_until(AdaptiveClimbingSystem(n_individuals=1, u=1.0), 100, random_state=0)
    wandering = [single.get_agents('population', frame).values['fitness'][0] for frame in range(101)]
    assert np.any(np.diff(wandering) < 0)


def test_nk_climbers_never_lose_fitness_and_find_single_peak():
    """Test that NK climbers never lose fitness, and all find the single peak of a landscape without epistasis."""
    rugged = _run_until(NKLandscapeSystem(climbers=20, k=4, random_state=0), 30, random_state=0)
    start, end = (rugged.get_agents('climbers', frame).values['fitness'] for frame in (0, 30))
    assert np.all(end >= start)
    smooth = _run_until(NKLandscapeSystem(climbers=20, k=0, random_state=0), 150, random_state=0)
    assert len(np.unique(smooth.get_agents('climbers', 150).values['fitness'])) == 1


def test_nk_climbing_keeps_its_trajectory():
    """Test that a seeded run of NK climbers ends on the genomes and fitnesses it reached before the landscape moved."""
    system = NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0)
    trajectory = system.prepare().simulate(horizon=30)
    climbers = trajectory.get_agents('climbers', len(trajectory.times) - 1).values
    assert climbers['genome'].tolist() == [932.0, 924.0, 796.0, 796.0, 932.0]
    assert climbers['fitness'] == pytest.approx([0.70849087, 0.70972109, 0.73279096, 0.73279096, 0.70849087])


def test_nk_fitness_is_the_fitness_of_the_climbers():
    """Test that `get_fitness` of the genome of every climber equals its fitness state."""
    system = NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0).prepare()
    climbers = system.simulate(horizon=1).get_agents('climbers', 0).values
    expected = [system.get_fitness(int(genome)) for genome in climbers['genome']]
    assert climbers['fitness'].tolist() == expected


def test_nk_fitness_reads_integers_and_bits_alike():
    """Test that a genome gives the same fitness as an integer and as bits with locus 0 first."""
    system = NKLandscapeSystem(n_bits=10)
    fitness = system.get_fitness(5)
    assert fitness == system.get_fitness([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert 0 <= fitness <= 1


@pytest.mark.parametrize('genome', [-1, 1024, [1, 0, 1], [2, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
def test_nk_fitness_rejects_invalid_genomes(genome):
    """Test that a genome out of range, of another length, or with an entry other than 0 or 1 raises an error."""
    with pytest.raises(ValidationError, match=r'genome of NKLandscapeSystem'):
        NKLandscapeSystem(n_bits=10).get_fitness(genome)


def test_nk_landscape_holds_the_fitness_of_every_genome():
    """Test that the landscape of ten bits equals the fitness of each genome exactly."""
    system = NKLandscapeSystem(n_bits=10, k=2)
    landscape = system.get_landscape()
    assert landscape.shape == (1024,)
    assert landscape.tolist() == [system.get_fitness(genome) for genome in range(1024)]


def test_nk_landscape_rejects_long_genomes():
    """Test that the full landscape of more than 20 bits raises an error that names `n_bits`."""
    system = NKLandscapeSystem(n_bits=21)
    for method in (system.get_landscape, system.get_local_maxima):
        with pytest.raises(ValidationError, match='n_bits'):
            method()


def test_nk_local_maxima_count_the_peaks():
    """Test that a landscape without epistasis has one peak and a random one about `2^n / (n + 1)`."""
    smooth = NKLandscapeSystem(n_bits=10, k=0)
    assert smooth.get_local_maxima().tolist() == [int(np.argmax(smooth.get_landscape()))]
    counts = [len(NKLandscapeSystem(n_bits=10, k=9, landscape_seed=seed).get_local_maxima()) for seed in range(20)]
    assert np.mean(counts) == pytest.approx(2**10 / 11, rel=0.1)


def test_nk_climbers_end_on_local_maxima():
    """Test that climbers that can no longer climb sit on local maxima of the landscape."""
    system = NKLandscapeSystem(climbers=20, n_bits=8, k=3, random_state=0)
    trajectory = system.prepare().simulate(horizon=300)
    genomes = trajectory.get_agents('climbers', len(trajectory.times) - 1).values['genome']
    assert set(genomes.astype(int).tolist()) <= set(system.get_local_maxima().tolist())


def test_moran_payoff_fitness_follows_the_count_after_every_event():
    """Test that every evaluation of a payoff Moran step holds the fitness of the count of trait 1 after the event."""
    RecordingMoranStepInteraction.records.clear()
    interaction = RecordingMoranStepInteraction('moran', target='population', payoff=DILEMMA, w=0.5)
    traits = (np.arange(10) < 5).astype(float)
    population = IndividualElement('population', trait=traits, n_members=10)
    System(elements=[population], interactions=[interaction], random_state=0).prepare().simulate(2)
    records = RecordingMoranStepInteraction.records
    assert len(records) >= 2 * 10
    assert all(len(traits) == 10 for traits, _ in records)
    for traits, fitness in records:
        np.testing.assert_allclose(fitness, _get_payoff_fitness(traits, DILEMMA, 0.5))
    assert all(np.sum(before != after) <= 1 for (before, _), (after, _) in itertools.pairwise(records))


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ({'payoff': ((1, 2, 3), (4, 5, 6))}, 'payoff'),
        ({'payoff': ((1, 2), (3,))}, 'payoff'),
        ({'w': 1.5}, 'w is 1.5'),
        ({'w': -0.1, 'payoff': DILEMMA}, 'w is -0.1'),
        ({'payoff': DILEMMA, 'selection': 0.1}, 'selection'),
        ({'payoff': DILEMMA, 'mutation': 0.1}, 'mutation'),
        ({'payoff': ((-5, 0), (0, 0)), 'w': 1.0}, 'negative fitness'),
        ({'payoff': DILEMMA, 'n_individuals': 1}, 'n_individuals'),
    ],
)
def test_moran_check_rejects_invalid_payoffs(arguments, message):
    """Test that an invalid payoff matrix or intensity of selection is rejected, naming the system and the argument."""
    with pytest.raises(ValidationError, match=f'MoranProcessSystem.*{message}'):
        MoranProcessSystem(**arguments).prepare()


def test_moran_records_the_mutant_count_at_every_frame():
    """Test that a Moran run records the number of mutants at every frame, starting from `mutants`."""
    trajectory = MoranProcessSystem(n_individuals=10, mutants=3, random_state=0).prepare().simulate(horizon=5)
    counts = trajectory.get_values('mutants')
    assert len(counts) == len(trajectory.times)
    assert counts[0] == 3
    assert np.all((counts >= 0) & (counts <= 10) & (counts == np.round(counts)))
    traits = [trajectory.get_agents('population', frame).values['trait'] for frame in range(len(counts))]
    assert counts.tolist() == [float(np.sum(frame == 1)) for frame in traits]


def test_moran_mutant_count_stays_at_absorption():
    """Test that once a run without mutation fixes a type, the count stays at 0 or `n_individuals`."""
    system = MoranProcessSystem(n_individuals=10, mutants=3, selection=0.5, random_state=3)
    counts = system.prepare().simulate(horizon=20).get_values('mutants')
    assert counts[-1] in {0.0, 10.0}
    absorbed = int(np.argmax(np.isin(counts, [0.0, 10.0])))
    assert np.all(counts[absorbed:] == counts[-1])


def test_moran_fixation_probability_of_the_prisoners_dilemma():
    """Test that one cooperator of the prisoner's dilemma of #132 fixes with the probability 0.04315."""
    system = MoranProcessSystem(n_individuals=10, mutants=1, payoff=DILEMMA, w=0.1)
    assert system.get_fixation_probability() == pytest.approx(0.04315, abs=1e-5)


@pytest.mark.parametrize(
    'arguments',
    [{'selection': 0.0}, {'payoff': ((2, 2), (2, 2))}, {'payoff': ((2, 2), (2, 2)), 'w': 0.3}],
)
def test_moran_fixation_probability_of_a_neutral_mutant(arguments):
    """Test that neutral mutants fix with the probability of their share."""
    system = MoranProcessSystem(n_individuals=10, mutants=3, **arguments)
    assert system.get_fixation_probability() == pytest.approx(0.3)


def test_moran_fixation_probability_of_constant_selection():
    """Test that a mutant of constant fitness `r` fixes with the probability `(1 - 1 / r) / (1 - 1 / r^N)`."""
    system = MoranProcessSystem(n_individuals=10, mutants=1, selection=0.5)
    assert system.get_fixation_probability() == pytest.approx((1 - 1 / 1.5) / (1 - 1 / 1.5**10))


def test_moran_fixation_probability_rejects_mutation():
    """Test that a system with mutation has no fixation probability."""
    with pytest.raises(ValidationError, match='mutation'):
        MoranProcessSystem(mutation=0.1).get_fixation_probability()


@pytest.mark.slow
@pytest.mark.parametrize(('payoff', 'w'), [(DILEMMA, 0.1), (((1, 1), (1, 1)), 1.0)])
def test_moran_fixed_share_matches_the_fixation_probability(payoff, w):
    """Test that the share of fixed runs matches the exact fixation probability within three standard errors."""
    system = MoranProcessSystem(n_individuals=10, mutants=1, payoff=payoff, w=w)
    probability = system.get_fixation_probability()
    error = np.sqrt(probability * (1 - probability) / FIXATION_RUNS)
    assert _get_fixed_share(system, FIXATION_RUNS, 200) == pytest.approx(probability, abs=3 * error)


def test_moran_constant_selection_keeps_its_trajectory():
    """Test that a seeded constant fitness Moran run keeps the trajectory it had before the payoff matrix."""
    trajectory = MoranProcessSystem(n_individuals=10, mutants=3, selection=0.5, random_state=1).prepare()
    trajectory = trajectory.simulate(horizon=5)
    assert trajectory.get_values('mutants').tolist() == [3.0, 6.0, 6.0, 6.0, 5.0, 8.0]
    last = trajectory.get_agents('population', 5).values
    assert last['trait'].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    assert last['fitness'].tolist() == [1.5, 1.5, 1.5, 1.5, 1.0, 1.5, 1.5, 1.0, 1.5, 1.5]
