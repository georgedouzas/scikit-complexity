"""Test the `_optimisers` module of `skcomplex.systems.computer_science.evolutionary_computation`."""

import numpy as np
import numpy.typing as npt
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.solvers import MetropolisSolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.computer_science.evolutionary_computation import (
    AnnealedCandidateElement,
    AnnealingInteraction,
    EvolutionaryOptimisersSystem,
    OptimizationInteraction,
)

PATHS = {
    'differential-evolution': 'search.best',
    'particle-swarm': 'search.best',
    'annealing': 'tracker/record.best',
}


def _best(algorithm: str, landscape: str = 'rastrigin') -> np.ndarray:
    """Return the best value of a run of 100 generations after the initial frame."""
    system = EvolutionaryOptimisersSystem(algorithm=algorithm, landscape=landscape, random_state=1)
    return system.prepare().simulate(horizon=100).get_values(PATHS.get(algorithm, 'search.best'))[1:]


@pytest.mark.extra('optimization')
@pytest.mark.parametrize('algorithm', PATHS)
def test_evolutionary_optimisers_best_never_increases(algorithm: str) -> None:
    """Test that the best value of every algorithm never increases with the same seed."""
    best = _best(algorithm)
    assert np.all(np.diff(best) <= 0)


@pytest.mark.extra('optimization')
def test_evolutionary_optimisers_differential_evolution_reaches_the_minimum() -> None:
    """Test that differential evolution ends below 1e-3 on Rastrigin."""
    assert _best('differential-evolution')[-1] < 1e-3


@pytest.mark.extra('optimization')
@pytest.mark.parametrize('algorithm', ['evolution-strategy', 'covariance-adaptation', 'annealing'])
def test_evolutionary_optimisers_rosenbrock(algorithm: str) -> None:
    """Test that the other algorithms search the Rosenbrock landscape, whose start they improve on."""
    best = _best(algorithm, 'rosenbrock')
    assert best[-1] < best[0] or best[-1] < 1e-3


@pytest.mark.extra('optimization')
def test_evolutionary_optimisers_unknown_names() -> None:
    """Test that an unknown algorithm or landscape is refused."""
    with pytest.raises(ValidationError, match='algorithm'):
        EvolutionaryOptimisersSystem(algorithm='ga', random_state=0).prepare()
    with pytest.raises(ValidationError, match='landscape'):
        EvolutionaryOptimisersSystem(landscape='sphere', random_state=0).prepare()


class CandidateElement(Element):
    """Candidate with a vector state."""

    def __init__(self, label: str, x: npt.ArrayLike = (0.0, 0.0), n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


def _rastrigin(values: np.ndarray) -> np.ndarray:
    """Return the two-dimensional Rastrigin function of every candidate."""
    return 20.0 + (values**2 - 10.0 * np.cos(2.0 * np.pi * values)).sum(axis=1)


def _system(algorithm: object, count: int = 40, algorithm_params: object = None) -> System:
    """Return a population on the Rastrigin function with an algorithm and its settings."""
    start = np.random.default_rng(0).uniform(-5.12, 5.12, (count, 2))
    group = CandidateElement('swarm', x=start, n_members=count)
    search = OptimizationInteraction(
        'search',
        target='swarm',
        state='x',
        objective=_rastrigin,
        bounds=(-5.12, 5.12),
        algorithm=algorithm,
        algorithm_params=algorithm_params,
    )
    return System(elements=[group], interactions=[search])


@pytest.mark.extra('optimization')
def test_run_differential_evolution_on_rastrigin() -> None:
    """Test that the best value is below 1e-3 by step 50 and never increases."""
    trajectory = _system('differential-evolution').set_params(random_state=1).prepare().simulate(horizon=50)
    best = trajectory.get_values('search.best')[1:]
    assert best[-1] < 1e-3
    assert np.all(np.diff(best) <= 0)
    assert np.asarray(trajectory.get_agents('swarm', 50).values['x'].tolist()).shape == (40, 2)


@pytest.mark.extra('optimization')
@pytest.mark.parametrize(
    'algorithm',
    ['differential-evolution', 'particle-swarm', 'evolution-strategy', 'covariance-adaptation'],
)
def test_run_same_seed_identical(algorithm: object) -> None:
    """Test that runs with the same seed are identical and the best value never increases."""
    first, second = (_system(algorithm).set_params(random_state=1).prepare().simulate(horizon=10) for _ in range(2))
    assert np.array_equal(first.get_values('search.best')[1:], second.get_values('search.best')[1:])
    first_final = np.asarray(first.get_agents('swarm', 10).values['x'].tolist())
    second_final = np.asarray(second.get_agents('swarm', 10).values['x'].tolist())
    assert np.array_equal(first_final, second_final)
    assert np.all(np.diff(first.get_values('search.best')[1:]) <= 0)


@pytest.mark.extra('optimization')
def test_run_algorithm_that_converges_keeps_its_population() -> None:
    """Test that the steps after the algorithm stops itself report the same values and keep the candidates."""
    trajectory = _system('covariance-adaptation').set_params(random_state=1).prepare().simulate(horizon=400)
    best = trajectory.get_values('search.best')
    assert best[-1] == best[-2]
    assert np.array_equal(
        trajectory.get_agents('swarm', 399).values['x'].tolist(),
        trajectory.get_agents('swarm', 400).values['x'].tolist(),
    )


def test_check_unknown_algorithm() -> None:
    """Test that an unknown algorithm raises an error that names the interaction and lists the algorithms."""
    with pytest.raises(ValidationError, match=r"algorithm 'ga' of 'search'.*'differential-evolution'"):
        _system('ga').prepare()


@pytest.mark.parametrize(
    ('params', 'match'),
    [
        ({'sigma': 0.2}, r"Unknown key 'sigma' in the algorithm_params of 'search'.*'variant'"),
        ([('weight', 0.5)], r"algorithm_params of 'search' are"),
    ],
)
def test_check_algorithm_params(params: object, match: str) -> None:
    """Test that settings the algorithm does not take, or no dict, raise an error that names the interaction."""
    with pytest.raises(ValidationError, match=match):
        _system('differential-evolution', algorithm_params=params).prepare()


@pytest.mark.extra('optimization')
def test_run_algorithm_params_change_the_search() -> None:
    """Test that the settings of the algorithm reach pymoo, so other settings give another search."""
    default = _system('particle-swarm').set_params(random_state=1).prepare().simulate(horizon=5)
    explicit = (
        _system('particle-swarm', algorithm_params={'inertia': 0.9})
        .set_params(random_state=1)
        .prepare()
        .simulate(horizon=5)
    )
    other = (
        _system('particle-swarm', algorithm_params={'inertia': 0.1})
        .set_params(random_state=1)
        .prepare()
        .simulate(horizon=5)
    )
    assert np.array_equal(default.get_values('search.best')[1:], explicit.get_values('search.best')[1:])
    assert not np.array_equal(
        default.get_agents('swarm', 5).values['x'].tolist(),
        other.get_agents('swarm', 5).values['x'].tolist(),
    )


@pytest.mark.extra('optimization')
def test_evolutionary_optimisers_algorithm_params() -> None:
    """Test that the system hands its settings to the search and refuses settings for annealing."""
    system = EvolutionaryOptimisersSystem(
        algorithm='evolution-strategy',
        algorithm_params={'offspring': 80},
        random_state=0,
    ).prepare()
    assert system.system_.interactions[0].algorithm_params == {'offspring': 80}
    with pytest.raises(ValidationError, match='algorithm_params'):
        EvolutionaryOptimisersSystem(algorithm='annealing', algorithm_params={'sigma': 0.1}, random_state=0).prepare()


def _square(s):
    """Return the energy `x^2` of a candidate."""
    return s.target.x**2


@pytest.mark.parametrize(('generations', 'low', 'high'), [(10.0, 0.0, 0.01), (1e9, 1.0, 5.0)])
def test_annealing_interaction_cools_the_candidates(generations, low, high):
    """Test that candidates in the well `x^2` at temperature 5 gather at 0 only when the temperature falls."""
    candidates = AnnealedCandidateElement('candidates', x=np.zeros(64), space=LatticeSpace((64,)))
    anneal = AnnealingInteraction(
        'anneal',
        target='candidates',
        state='x',
        energy=_square,
        temperature=5.0,
        generations=generations,
    )
    solver = MetropolisSolver(moves={'candidates.x': 'gaussian'}, width=0.5)
    system = System(elements=[candidates], interactions=[anneal], solver=solver, random_state=0).prepare()
    positions = system.simulate(horizon=40).get_values('candidates.x')[-1]
    assert low <= np.var(positions) < high
