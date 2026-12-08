"""Test the `_finite_populations` module of `skcomplex.systems.biology.evolution`."""

import numpy as np
import pytest

from skcomplex.core.errors import ValidationError
from skcomplex.systems import all_systems
from skcomplex.systems.biology.evolution import (
    AdaptiveClimbingSystem,
    MoranProcessSystem,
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
    system = NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0, until=30)
    trajectory = system.prepare().simulate()
    climbers = trajectory.get_agents('climbers', len(trajectory.times) - 1).values
    assert climbers['genome'].tolist() == [932.0, 924.0, 796.0, 796.0, 932.0]
    assert climbers['fitness'] == pytest.approx([0.70849087, 0.70972109, 0.73279096, 0.73279096, 0.70849087])


def test_nk_fitness_is_the_fitness_of_the_climbers():
    """Test that `get_fitness` of the genome of every climber equals its fitness state."""
    system = NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0).prepare()
    climbers = system.simulate(until=1).get_agents('climbers', 0).values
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
    system = NKLandscapeSystem(climbers=20, n_bits=8, k=3, random_state=0, until=300)
    trajectory = system.prepare().simulate()
    genomes = trajectory.get_agents('climbers', len(trajectory.times) - 1).values['genome']
    assert set(genomes.astype(int).tolist()) <= set(system.get_local_maxima().tolist())
