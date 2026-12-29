"""Test the `ReductionKernel` class."""

import math
import time
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
import scipy.sparse
from sage.all__sagemath_symbolics import cos, heaviside, sin, tanh

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.problems._reduction_kernel import ReductionKernel
from skcomplex.errors import RoleError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, Period, Role

from ...conftest import _horizon

RNG = np.random.default_rng(0)


def _cosine(member):
    """Return the cosine of a member's phase."""
    return cos(member.theta)


def _sine(member):
    """Return the sine of a member's phase."""
    return sin(member.theta)


class UnitElement(Element):
    """Unit element."""

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


class PhaseElement(Element):
    """Phase element."""

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        omega: object = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.theta = theta
        self.omega = omega


class InhibitorElement(Element):
    """Inhibitor element."""

    def __init__(
        self,
        label: str,
        *,
        z: object = 0.0,
        phi: object = 3.0,
    ) -> None:
        super().__init__(label)
        self.z = z
        self.phi = phi


class DriveInteraction(Interaction):
    """Drive interaction."""

    def __init__(
        self,
        label: str,
        *,
        inhibitor: Role,
        oscillators: Role,
        theta_z: object = 0.5,
    ) -> None:
        super().__init__(label)
        self.inhibitor = inhibitor
        self.oscillators = oscillators
        self.theta_z = theta_z

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the drive interaction."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value('inhibitor').z,
                rate=s.get_value('inhibitor').phi
                * (
                    heaviside(reduction(s.get_value('oscillators').x, kind='max') - s.get_value('theta_z'))
                    - s.get_value('inhibitor').z
                ),
            ),
        ]


class MeanPulseInteraction(Interaction):
    """Mean pulse interaction."""

    def __init__(
        self,
        label: str,
        *,
        neurons: Role,
        kappa: object = 1.5,
    ) -> None:
        super().__init__(label)
        self.neurons = neurons
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the mean pulse interaction."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.neurons}.theta'),
                rate=(1 + cos(s.get_value(f'{self.neurons}.theta')))
                * s.get_value('kappa')
                * reduction(2 / 3 * (1 - cos(s.get_value(f'{self.neurons}.theta'))) ** 2, kind='mean'),
            ),
        ]


class MeanCouplingInteraction(Interaction):
    """Mean field coupling interaction."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        X: Role,
        Y: Role,
        K: object = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.X = X
        self.Y = Y
        self.K = K

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the mean field coupling interaction."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.theta'),
                rate=s.get_value('K')
                * (
                    s.get_value(f'{self.Y}.value') * cos(s.get_value(f'{self.target}.theta'))
                    - s.get_value(f'{self.X}.value') * sin(s.get_value(f'{self.target}.theta'))
                ),
            ),
        ]


class ReaderInteraction(Interaction):
    """Reader interaction."""

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: Role,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the reader interaction."""
        super()._prepare(context)
        s = context
        self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=s.get_value(f'{self.source}.value'))]


def _group_of(laws, size=10, values=None):
    """Return a system of one group of units whose laws, a function of the namespace of the group, read reductions."""
    values = RNG.normal(size=size) if values is None else np.asarray(values, dtype=float)
    interaction = Interaction('laws', laws=lambda s: laws(s.get_value('units')))
    return System(components=[UnitElement('units', x=values, n_members=size), interaction]), values


def _rates(system, backend=NumpyBackend):
    """Return the drift of a system at its initial state."""
    problem = system.set_params(backend=backend()).prepare()._problem
    return problem.drift(0.0, problem.initial_state, problem.initial_constants)


def _rotation():
    """Return the turning of the phases of the oscillators at their frequencies."""
    return Interaction(
        'rotation',
        laws=lambda s: [DynamicLaw(target=s.get_value('oscillators.theta'), rate=s.get_value('oscillators.omega'))],
    )


class MeanFieldInteraction(Interaction):
    """Mean-field coupling of phases through the means of their sines and cosines."""

    def __init__(self, label: str, *, target: Role, K: object = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.K = K

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the coupling of every phase to the mean field."""
        super()._prepare(context)
        s, theta = context, context.get_value(f'{self.target}.theta')
        self.laws_ = [
            DynamicLaw(
                target=theta,
                rate=s.get_value('K')
                * (reduction(sin(theta), kind='mean') * cos(theta) - reduction(cos(theta), kind='mean') * sin(theta)),
            ),
        ]


def _kuramoto(size, *, observables=False):
    """Return a mean-field Kuramoto group, coupled through reductions or through observables."""
    theta, omega = RNG.uniform(0, 2 * math.pi, size), RNG.normal(size=size)
    oscillators = PhaseElement('oscillators', theta=theta, omega=omega, n_members=size)
    coupling = (
        MeanCouplingInteraction('coupling', target='oscillators', X='X', Y='Y', K=2.0)
        if observables
        else MeanFieldInteraction('coupling', target='oscillators', K=2.0)
    )
    return System(components=[oscillators, _rotation(), coupling]), theta, omega


def _all_to_all(theta, omega, K=2.0):
    """Return the Kuramoto drift summed over every pair."""
    return omega + K / theta.size * np.sin(theta[np.newaxis, :] - theta[:, np.newaxis]).sum(axis=1)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_nonlinear_function_of_total(backend):
    """Test that every member reads the hyperbolic tangent of the group total."""
    system, x = _group_of(lambda s: [DynamicLaw(target=s.x, rate=-s.x + tanh(reduction(s.x)))], size=50)
    np.testing.assert_allclose(_rates(system, backend), -x + np.tanh(x.sum()), atol=1e-12)


def test_instantaneous_mean_in_interaction():
    """Test that theta neurons read the mean pulse of all neurons at the current state, with no other state."""
    theta = RNG.uniform(0, 2 * math.pi, 40)

    class NeuronElement(Element):
        """Neuron element."""

        def __init__(self, label: str, *, theta: Annotated[object, Period(2 * math.pi)] = 0.0, n_members=None) -> None:
            super().__init__(label)
            self.n_members = n_members
            self.theta = theta

    system = System(
        components=[
            NeuronElement('neurons', theta=theta, n_members=40),
            MeanPulseInteraction('pulses', neurons='neurons'),
        ],
    )
    problem = system.prepare()._problem
    expected = (1 + np.cos(theta)) * 1.5 * np.mean(2 / 3 * (1 - np.cos(theta)) ** 2)
    np.testing.assert_allclose(
        problem.drift(0.0, problem.initial_state, problem.initial_constants),
        expected,
        atol=1e-12,
    )
    assert problem.states.names == ['neurons.theta']


@pytest.mark.parametrize(('largest', 'drive'), [(0.4, 0.0), (0.6, 1.0)])
def test_maximum_drives_single_element(largest, drive):
    """Test that the inhibitor is driven exactly when some oscillator exceeds the threshold."""
    values = np.linspace(-1.0, largest, 8)
    system = System(
        components=[
            UnitElement('oscillators', x=values, n_members=8),
            InhibitorElement('inhibitor'),
            DriveInteraction('drive', inhibitor='inhibitor', oscillators='oscillators'),
        ],
    )
    problem = system.prepare()._problem
    rates = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    assert rates[problem.states.get_entry('inhibitor.z').start] == pytest.approx(3.0 * drive)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_count_and_mean_with_condition(backend):
    """Test that a count and a mean with a condition read the selected members."""
    values = [0.1, 0.2, 0.9, 0.3, 0.7, 0.0, 0.4, 0.6, 0.2, 0.1]
    system, x = _group_of(
        lambda s: [
            DynamicLaw(
                target=s.x,
                rate=reduction(s.x > 0.5, kind='count') + 10 * reduction(s.x, kind='mean', where=s.x > 0.5),
            ),
        ],
        values=values,
    )
    np.testing.assert_allclose(_rates(system, backend), 3 + 10 * x[x > 0.5].mean(), atol=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_no_selected_members(backend):
    """Test that the reductions of no selected members are 0, the count included."""

    def selected(s):
        return s.x > 10

    system, _ = _group_of(
        lambda s: [
            DynamicLaw(
                target=s.x,
                rate=reduction(s.x, where=selected(s))
                + reduction(s.x, kind='mean', where=selected(s))
                + reduction(s.x, kind='max', where=selected(s))
                + reduction(s.x, kind='min', where=selected(s))
                + reduction(s.x, kind='var', where=selected(s))
                + reduction(selected(s), kind='count'),
            ),
        ],
    )
    np.testing.assert_array_equal(_rates(system, backend), 0.0)


@pytest.mark.parametrize('sparse', [False, True], ids=['dense', 'sparse'])
@pytest.mark.parametrize('backend', [NumpyBackend, pytest.param(NumbaBackend, marks=pytest.mark.slow)])
def test_payoff_matrix(sparse, backend):
    """Test that a weighted total gives every member its row of the payoff matrix times the shares."""
    payoff = RNG.normal(size=(3, 3))
    weights = scipy.sparse.csr_matrix(payoff) if sparse else payoff
    system, x = _group_of(lambda s: [DynamicLaw(target=s.x, rate=reduction(s.x, weights=weights))], size=3)
    np.testing.assert_allclose(_rates(system, backend), payoff @ x, atol=1e-12)


def test_weights_of_wrong_shape():
    """Test that weights whose shape does not match the readers and the members are rejected."""
    system, _ = _group_of(lambda s: [DynamicLaw(target=s.x, rate=reduction(s.x, weights=np.ones((3, 4))))], size=3)
    with pytest.raises(ValidationError, match=r'reduction\(x_units, weights=.*units.*\(3, 4\).*\(3, 3\)'):
        system.prepare()


@pytest.mark.parametrize('backend', [NumpyBackend, pytest.param(NumbaBackend, marks=pytest.mark.slow)])
def test_mean_fitness(backend):
    """Test that nested reductions give the replicator equation, whose rates sum to 0 on the simplex."""
    payoff = RNG.normal(size=(4, 4))
    shares = RNG.uniform(size=4)
    shares /= shares.sum()

    def replicator(s):
        fitness = reduction(s.x, weights=payoff)
        return [DynamicLaw(target=s.x, rate=s.x * (fitness - reduction(s.x * fitness)))]

    system, x = _group_of(replicator, values=shares, size=4)
    rates = _rates(system, backend)
    np.testing.assert_allclose(rates, x * (payoff @ x - x @ payoff @ x), atol=1e-12)
    assert abs(rates.sum()) < 1e-12


def test_two_groups_in_one_reduction():
    """Test that a reduction reading two groups names both and asks for one reduction per group."""

    class PredationInteraction(Interaction):
        """Predation interaction."""

        def __init__(
            self,
            label: str,
            *,
            prey: Role,
            predators: Role,
            target: Role,
        ) -> None:
            super().__init__(label)
            self.prey = prey
            self.predators = predators
            self.target = target

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set the laws of the predation interaction."""
            super()._prepare(context)
            s = context
            prey, predators = s.get_value(f'{self.prey}.x'), s.get_value(f'{self.predators}.x')
            self.laws_ = [DynamicLaw(target=s.get_value(f'{self.target}.x'), rate=reduction(prey * predators))]

    system = System(
        components=[
            UnitElement('prey', n_members=3),
            UnitElement('predators', n_members=3),
            UnitElement('target'),
            PredationInteraction('predation', prey='prey', predators='predators', target='target'),
        ],
    )
    with pytest.raises(RoleError, match=r'reduction\(.*predators and prey.*one reduction per group'):
        system.prepare()


def test_interaction_reads_second_group_through_reductions():
    """Test that an interaction acts on one group and reads another group through a mean."""

    class SourceMeanInteraction(Interaction):
        """Coupling interaction."""

        def __init__(
            self,
            label: str,
            *,
            target: Role,
            source: Role,
        ) -> None:
            super().__init__(label)
            self.target = target
            self.source = source

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set the laws of the coupling interaction."""
            super()._prepare(context)
            s = context
            self.laws_ = [
                DynamicLaw(
                    target=s.get_value(f'{self.target}.x'),
                    rate=reduction(s.get_value(f'{self.source}.x'), kind='mean') - s.get_value(f'{self.target}.x'),
                ),
            ]

    first, second = RNG.normal(size=4), RNG.normal(size=6)
    system = System(
        components=[
            UnitElement('first', x=first, n_members=4),
            UnitElement('second', x=second, n_members=6),
            SourceMeanInteraction('coupling', target='first', source='second'),
            Interaction(
                'still',
                laws=lambda s: [DynamicLaw(target=s.get_value('second.x'), rate=0)],
            ),
        ],
    )
    for backend in (NumpyBackend, NumbaBackend):
        np.testing.assert_allclose(_rates(system, backend), np.r_[second.mean() - first, np.zeros(6)], atol=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_kuramoto_through_observables(backend):
    """Test that laws reading observables of their own partition compile to one ODE at the current state."""
    system, theta, omega = _kuramoto(40, observables=True)
    observables = [
        Observable('X', _cosine, group='oscillators'),
        Observable('Y', _sine, group='oscillators'),
    ]
    problem = system.set_params(backend=backend()).set_params(observables=observables).prepare()._problem
    assert problem.form.name == 'ODE'
    rates = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    np.testing.assert_allclose(rates, _all_to_all(theta, omega), atol=1e-12)


def test_callable_observable_in_same_partition():
    """Test that a law reading a callable observable of its own partition is rejected."""
    system = System(
        components=[
            UnitElement('herd', n_members=3),
            UnitElement('soil'),
            ReaderInteraction('reader', target='soil', source='spread'),
        ],
    )
    with pytest.raises(ValidationError, match=r'spread.*symbolically.*another'):
        system.set_params(observables=[Observable('spread', group='herd', variable='x', kind=np.ptp)]).prepare()


def test_observable_read_in_its_own_partition():
    """Test that the value a law reads equals the recorded observable at every frame."""
    savers = Element(
        'savers',
        states={'W': RNG.uniform(1, 2, 5)},
        constants={'r': RNG.uniform(0, 0.2, 5), 'n_members': 5},
    )
    saving = Interaction(
        'saving',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('savers.W'), rate=s.get_value('savers.r') * s.get_value('savers.W')),
        ],
    )
    system = System(
        components=[
            savers,
            UnitElement('account'),
            saving,
            ReaderInteraction('reader', target='account', source='mean_wealth'),
        ],
    )
    observables = [Observable('mean_wealth', group='savers', variable='W')]
    simulation = system.set_params(observables=observables).prepare().simulate(horizon=_horizon(5, 0.5))
    problem, trajectory = simulation.problem, simulation
    assert not problem.partitions
    index = problem.states.get_entry('account.x').start
    for row, values in enumerate(trajectory.states):
        rate = problem.drift(0.0, values, problem.initial_constants)[index]
        assert rate == pytest.approx(trajectory.get_values('mean_wealth')[row], abs=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_synchronous_map(backend):
    """Test that every member of coupled maps updates from the mean of the values at step n."""
    epsilon = 0.3
    system, x = _group_of(
        lambda s: [
            DynamicLaw(
                target=s.x,
                update=(1 - epsilon) * 4 * s.x * (1 - s.x) + epsilon * reduction(4 * s.x * (1 - s.x), kind='mean'),
            ),
        ],
        values=RNG.uniform(size=10),
    )
    problem = system.set_params(backend=backend()).prepare()._problem
    updated = problem.update(0.0, problem.initial_state, problem.initial_constants)
    logistic = 4 * x * (1 - x)
    np.testing.assert_allclose(updated, (1 - epsilon) * logistic + epsilon * logistic.mean(), atol=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_propensity_after_event(backend):
    """Test that the propensities of mean-field SIS equal those computed from the state after every event."""
    beta, gamma, size = 2.0, 1.0, 30

    def sis(s):
        return [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': beta * (1 - s.x) * reduction(s.x > 0.5, kind='count') / size,
                        'change': {s.x: 1},
                    },
                },
            ),
            DynamicLaw(jumps={'jump': {'frequency': gamma * s.x, 'change': {s.x: -1}}}),
        ]

    system, _ = _group_of(sis, size=size, values=(RNG.uniform(size=size) < 0.3).astype(float))
    problem = system.set_params(backend=backend()).prepare()._problem
    state, p = problem.initial_state.copy(), problem.initial_constants
    for channel in RNG.integers(0, 2 * size, 20):
        infected = state > 0.5
        expected = np.r_[beta * (1 - state) * infected.sum() / size, gamma * state]
        rates = problem.propensities(0.0, state, p)
        np.testing.assert_allclose(rates, expected, atol=1e-12)
        if rates[channel] > 0:
            state = state + problem.stoichiometry[channel]
    trajectory = system.prepare().simulate(horizon=2)
    assert set(np.unique(trajectory.get_values('units.x'))) <= {0.0, 1.0}


def test_backends_agree():
    """Test that NumPy and Numba give the same mean-field Kuramoto drift on 2000 members."""
    system, _, _ = _kuramoto(2000)
    numpy_rates, numba_rates = _rates(system, NumpyBackend), _rates(system, NumbaBackend)
    np.testing.assert_allclose(numba_rates, numpy_rates, rtol=1e-12, atol=1e-12)


@pytest.mark.benchmark
def test_linear_cost():
    """Test that one Numba drift evaluation grows linearly with the size of a mean-field group."""
    durations = []
    for size in (10_000, 100_000):
        problem = _kuramoto(size)[0].set_params(backend=NumbaBackend()).prepare()._problem
        x, p = problem.initial_state, problem.initial_constants
        problem.drift(0.0, x, p)
        samples = []
        for _ in range(15):
            start = time.perf_counter()
            problem.drift(0.0, x, p)
            samples.append(time.perf_counter() - start)
        durations.append(min(samples))
    assert durations[1] <= 15 * durations[0]


@pytest.mark.slow
def test_element_set_reduction():
    """Test that a role bound to an element set applies to each element and reduces over the set."""

    class TotalInteraction(Interaction):
        """Total interaction."""

        def __init__(
            self,
            label: str,
            *,
            units: Role,
        ) -> None:
            super().__init__(label)
            self.units = units

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set the laws of the total interaction."""
            super()._prepare(context)
            s = context
            self.laws_ = [
                DynamicLaw(target=s.get_value(f'{self.units}.x'), rate=reduction(s.get_value(f'{self.units}.x'))),
            ]

    system = System(
        components=[
            *[UnitElement(f'unit_{index}', x=float(index + 1)) for index in range(3)],
            TotalInteraction('total', units=['unit_0', 'unit_1', 'unit_2']),
        ],
    )
    problem = system.prepare()._problem
    assert problem.states.names == ['unit_0.x', 'unit_1.x', 'unit_2.x']
    for backend in (NumpyBackend, NumbaBackend):
        np.testing.assert_allclose(_rates(system, backend), [6.0, 6.0, 6.0])


def _shared(share, values):
    """Return a system of one group whose interaction gives every member a share of a reduction."""

    class ShareInteraction(Interaction):
        """Share interaction."""

        def __init__(
            self,
            label: str,
            *,
            cells: Role,
        ) -> None:
            super().__init__(label)
            self.cells = cells

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set the laws of the share interaction."""
            super()._prepare(context)
            s = context
            self.laws_ = [DynamicLaw(target=s.get_value(f'{self.cells}.x'), rate=share(s))]

    return System(
        components=[UnitElement('units', x=values, n_members=len(values)), ShareInteraction('share', cells='units')],
    )


def test_compiler_divides_by_count_in_interaction():
    """Test that an interaction law may divide a member state by the size of its group."""
    system = _shared(
        lambda s: s.get_value('units.x') / reduction(1, kind='count', over=s.get_value('units')),
        np.arange(1.0, 5.0),
    )
    np.testing.assert_allclose(_rates(system), np.arange(1.0, 5.0) / 4, atol=1e-12)


@pytest.mark.parametrize('backend', [NumpyBackend, pytest.param(NumbaBackend, marks=pytest.mark.slow)])
def test_compiler_divides_by_weighted_total_in_interaction(backend):
    """Test that an interaction law may divide a member state by a weighted total."""
    weights, values = RNG.uniform(0.5, 1.5, size=(4, 4)), np.arange(1.0, 5.0)
    system = _shared(lambda s: s.get_value('units.x') / reduction(s.get_value('units.x'), weights=weights), values)
    np.testing.assert_allclose(_rates(system, backend), values / (weights @ values), atol=1e-12)


def test_element_set_of_mixed_types():
    """Test that a role bound to elements of two types names the role and both types."""

    class OtherElement(Element):
        """Other element."""

        def __init__(
            self,
            label: str,
            *,
            x: object = 0.0,
        ) -> None:
            super().__init__(label)
            self.x = x

    class TotalInteraction(Interaction):
        """Total interaction."""

        def __init__(
            self,
            label: str,
            *,
            units: Role,
        ) -> None:
            super().__init__(label)
            self.units = units

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set the laws of the total interaction."""
            super()._prepare(context)
            s = context
            self.laws_ = [
                DynamicLaw(target=s.get_value(f'{self.units}.x'), rate=reduction(s.get_value(f'{self.units}.x'))),
            ]

    system = System(
        components=[UnitElement('a'), OtherElement('b'), TotalInteraction('total', units=['a', 'b'])],
    )
    with pytest.raises(RoleError, match=r"'units'.*UnitElement and OtherElement"):
        system.prepare()


def test_reduction_kernel_reduce_values():
    """Test `ReductionKernel._reduce_values` on a small case."""
    assert ReductionKernel._reduce_values([1.0, 2.0, 6.0], 'mean') == 3.0
