"""Test the `_ensemble` module of `skcomplex.experiments`."""

from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, JumpTerm
from skcomplex.components.laws.utils import reduction, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import KineticSolver, ScipyODESolver
from skcomplex.errors import TagError
from skcomplex.experiments import ensemble
from skcomplex.systems import BaseSystem, System
from skcomplex.types import check_random_state

from ..conftest import _sir


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(self, label: str, *, x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.x = x


class EventsInteraction(Interaction):
    """Interaction written without a class whose laws are jumps, which it declares before it is prepared."""

    _law_classes = (JumpTerm,)


class CurieWeissSystem(BaseSystem):
    """Fully connected Ising spins with Glauber flips, whose random initial spins its seed draws when it is built."""

    def __init__(self, *, n_spins: int = 500, temperature: float = 0.5, random_state: int | None = None) -> None:
        super().__init__('system', random_state=random_state)
        self.n_spins = n_spins
        self.temperature = temperature

    def _build_system(self) -> System:
        """Return the spins and their Glauber flips."""
        initial = check_random_state(self.random_state).choice([-1.0, 1.0], size=self.n_spins)
        flips = Interaction(
            'flips',
            roles={'target': 'spins'},
            constants={'temperature': self.temperature},
            laws=_glauber,
        )
        spins = Element('spins', values={'spin': initial}, space=LatticeSpace(self.n_spins))
        return System(self.label, elements=[spins], interactions=[flips])


def _glauber(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the flips of up spins and of down spins at the Glauber rate in the mean field of the other spins."""
    spin = s.target.spin
    field = reduction(spin, kind='mean') - spin / reduction(1, kind='count')
    rate = 1 / (1 + exp(2 * spin * field / s.temperature))
    return [
        DynamicLaw(jumps={'jump': {'frequency': where(spin > 0, rate, 0), 'change': {spin: -2}}}),
        DynamicLaw(jumps={'jump': {'frequency': where(spin < 0, rate, 0), 'change': {spin: 2}}}),
    ]


def _events(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the events that raise every counter by one at the rate one."""
    return [DynamicLaw(jumps={'jump': {'frequency': 1.0, 'change': {s.target.count: 1}}})]


def _ornstein_uhlenbeck(s):
    """Return the drift and the noise of a process that relaxes to zero with white noise."""
    x = s.target.x
    return [DynamicLaw(target=x.diff(s.t), rate=-x), DynamicLaw(target=x, noise=0.5)]


def infected(trajectory):
    """Return the series of the infected."""
    return np.asarray(trajectory.get_values('I.x'), dtype=float)


def peak(trajectory):
    """Return the height of the peak of the infected."""
    return float(np.max(trajectory.get_values('I.x')))


def peak_time(trajectory):
    """Return the time of the peak of the infected."""
    return float(trajectory.times[np.argmax(trajectory.get_values('I.x'))])


@pytest.mark.slow
def test_scores_of_stochastic_sir_replicates():
    """Test that 20 stochastic SIR replicates give one peak and one peak time per run, from the series of that run."""
    scoring = {'peak': peak, 'peak_time': peak_time, 'I': infected}
    result = ensemble(_sir(mode='jump'), replicates=20, scoring=scoring, random_state=7, horizon=50)
    assert result['score_peak'].shape == (20,)
    np.testing.assert_array_equal(result['score_peak'], result['score_I'].max(axis=1))
    assert np.all((result['score_peak_time'] >= 0) & (result['score_peak_time'] <= 50))
    assert len(set(result['score_peak'].tolist())) > 1


@pytest.mark.slow
def test_ensemble_of_ornstein_uhlenbeck_replicates():
    """Test that the ensemble of 200 Ornstein-Uhlenbeck replicates gives one series per replicate with its seed."""
    process = Interaction('process', roles={'target': 'ou'}, laws=_ornstein_uhlenbeck)
    system = System(elements=[Element('ou', values={'x': 1.0})], interactions=[process])
    scoring = {'x': lambda trajectory: trajectory.get_values('ou.x')}
    result = ensemble(system, replicates=200, scoring=scoring, random_state=0, horizon=np.arange(21) * 0.1)
    values = result['score_x']
    assert values.shape == (200, 21)
    assert result['replicate'].tolist() == list(range(200))
    assert len(set(result['random_state'].tolist())) == 200
    assert len({tuple(row) for row in values}) == 200
    assert values[:, -1].mean() == pytest.approx(np.exp(-2.0), abs=0.1)


@pytest.mark.slow
def test_replicates_are_independent_and_reproducible():
    """Test that no two of 20 stochastic replicates are identical, and that the seed reproduces them."""
    first = ensemble(_sir(mode='jump'), replicates=20, scoring={'I': infected}, random_state=7, horizon=50)
    second = ensemble(_sir(mode='jump'), replicates=20, scoring={'I': infected}, random_state=7, horizon=50)
    assert len({tuple(series) for series in first['score_I']}) == 20
    np.testing.assert_array_equal(first['score_I'], second['score_I'])


def test_ensemble_of_a_deterministic_system_names_the_randomness():
    """Test that an ensemble of the deterministic SIR system raises a tag error naming the randomness."""
    with pytest.raises(TagError, match='randomness stochastic'):
        ensemble(_sir(), replicates=2, horizon=5)


def test_ensemble_of_a_deterministic_system_with_a_solver_that_draws():
    """Test that a solver decides an ensemble of a deterministic system by whether it draws, as KineticSolver does."""
    system = System(elements=[AmountElement('stock', x=1.0)], solver=ScipyODESolver())
    assert not ScipyODESolver().get_tags().solver_tags.draws
    assert KineticSolver().get_tags().solver_tags.draws
    with pytest.raises(TagError, match='randomness'):
        ensemble(system, replicates=2, horizon=1)


@pytest.mark.slow
def test_ensemble_prepares_a_seeded_system_once_per_run(monkeypatch):
    """Test that an ensemble of 5 runs of a system with its own seed prepares it with 5 seeds and gives 5 runs."""
    calls = []
    prepare = System._prepare

    def counted(self, context=None):
        calls.append(self.label)
        prepare(self, context)

    monkeypatch.setattr(System, '_prepare', counted)
    events = EventsInteraction('events', roles={'target': 'counters'}, laws=_events)
    counters = System(elements=[Element('counters', values={'count': 0}, n_members=3)], interactions=[events])
    scoring = {'count': lambda trajectory: trajectory.get_values('counters.count')}
    result = ensemble(counters, replicates=5, scoring=scoring, random_state=0, horizon=10)
    assert len(calls) == 5
    assert len({tuple(np.ravel(series)) for series in result['score_count']}) == 5


@pytest.mark.slow
def test_ensemble_gives_every_replicate_its_own_system_seed():
    """Test that Curie-Weiss replicates start from different spins and order with both signs, reproducibly."""
    system = CurieWeissSystem(n_spins=50, temperature=0.5)
    scoring = {'spins': lambda trajectory: trajectory.get_values('spins.spin')}
    result = ensemble(system, replicates=20, scoring=scoring, random_state=3, horizon=20.0)
    again = ensemble(system, replicates=20, scoring=scoring, random_state=3, horizon=20.0)
    starts = [np.asarray(series)[0] for series in result['score_spins']]
    signs = {float(np.sign(np.sum(np.asarray(series)[-1]))) for series in result['score_spins']}
    assert len({tuple(start) for start in starts}) == 20
    assert {-1.0, 1.0} <= signs
    assert result['random_state'].tolist() == again['random_state'].tolist()
    for first, second in zip(result['score_spins'], again['score_spins'], strict=True):
        np.testing.assert_array_equal(first, second)
