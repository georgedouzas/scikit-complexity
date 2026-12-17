"""Test the `GillespieSolver` class."""

import dataclasses
import time
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import NumbaBackend
from skcomplex.core.engine.solvers import GillespieSolver
from skcomplex.core.systems import System
from skcomplex.core.types import Step
from skcomplex.systems.biology.epidemiology import InfectionInteraction, RecoveryInteraction, SIRSystem


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(self, label: str, *, x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.x = x


def test_gillespie_conserves_individuals():
    """Test that recoveries move individuals without creating or destroying them."""
    system = System(
        elements=[AmountElement('I', x=50), AmountElement('R')],
        interactions=[RecoveryInteraction('rec', infected='I', recovered='R', gamma=0.5, mode='jump')],
    )
    problem = system.prepare()._problem
    stepper = GillespieSolver()
    stepper.prepare(dataclasses.replace(problem, random_state=np.random.default_rng(1)))
    state = stepper.apply(Step(0.0, problem.initial_state, problem.initial_parameters, 1.0)).state_
    assert state.sum() == 50
    assert 0 < state[0] < 50
    assert np.all(state == np.round(state))


def _epidemic(backend):
    """Return a stochastic epidemic of 1000 individuals run by Gillespie's method on a backend."""
    return System(
        elements=[AmountElement('S', x=990), AmountElement('I', x=10), AmountElement('R')],
        interactions=[
            InfectionInteraction('infection', susceptible='S', infected='I', beta=0.0003, mode='jump'),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=0.1, mode='jump'),
        ],
        solver=GillespieSolver(),
        backend=backend,
    )


def _gillespie_run(backend):
    """Return the duration and the trajectory of a compiled Gillespie run after a warm-up run."""
    _epidemic(backend).set_params(random_state=0).prepare().simulate(horizon=np.arange(51.0))
    start = time.perf_counter()
    trajectory = _epidemic(backend).set_params(random_state=0).prepare().simulate(horizon=np.arange(51.0))
    return time.perf_counter() - start, trajectory


@pytest.mark.benchmark
def test_compiled_gillespie_runs_serial_kernels():
    """Test that the default Numba backend runs a compiled Gillespie epidemic as fast as a serial one."""
    default, first = _gillespie_run(NumbaBackend())
    serial, second = _gillespie_run(NumbaBackend(parallel=False))
    assert np.array_equal(first.states, second.states)
    assert default <= 1.5 * serial + 0.005


def _sir_firings():
    """Return a recorded Gillespie run of the stochastic SIR system and the law of infection."""
    trajectory = SIRSystem(mode='jump', random_state=1).prepare().simulate(record_draws=True, horizon=60)
    problem = trajectory.problem
    rates = problem.propensities(0.0, problem.initial_state, problem.initial_parameters)
    infection = int(np.argmax(np.isclose(rates, 0.0003 * 990 * 10)))
    return trajectory, infection


def test_gillespie_records_firings_that_rebuild_the_states():
    """Test that the time and law of every firing rebuild the recorded states."""
    trajectory, infection = _sir_firings()
    draws = trajectory.draws
    assert draws.firing_times.size == draws.firing_laws.size > 0
    assert np.all(np.diff(draws.firing_times) >= 0)
    for frame, now in enumerate(trajectory.times):
        fired = draws.firing_laws[draws.firing_times <= now]
        infections, recoveries = np.sum(fired == infection), np.sum(fired != infection)
        assert trajectory.get_values('S.x')[frame] == 990 - infections
        assert trajectory.get_values('I.x')[frame] == 10 + infections - recoveries
        assert trajectory.get_values('R.x')[frame] == recoveries


@pytest.mark.slow
def test_gillespie_replay_gives_the_path_log_likelihood_at_other_rates():
    """Test the replayed log-likelihood against the closed form of a jump process path."""
    trajectory, infection = _sir_firings()
    beta, gamma = 0.0004, 0.15
    replayed = (
        SIRSystem(mode='jump', beta=beta, gamma=gamma, random_state=0).prepare().simulate(replay=trajectory, horizon=60)
    )
    np.testing.assert_array_equal(replayed.states, trajectory.states)
    susceptible, infected, last, expected = 990.0, 10.0, 0.0, 0.0
    for fired_at, law in zip(trajectory.draws.firing_times, trajectory.draws.firing_laws, strict=True):
        rates = {infection: beta * susceptible * infected, 1 - infection: gamma * infected}
        expected += np.log(rates[law]) - sum(rates.values()) * (fired_at - last)
        last = fired_at
        susceptible, infected = (susceptible - 1, infected + 1) if law == infection else (susceptible, infected - 1)
    expected -= (beta * susceptible * infected + gamma * infected) * (60 - last)
    assert replayed.log_probability == pytest.approx(expected)
