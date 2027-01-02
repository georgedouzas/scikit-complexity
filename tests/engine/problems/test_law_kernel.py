"""Test the `_law_kernel` module of `skcomplex.engine.problems`."""

from functools import partial

import numpy as np
import pytest
from sage.all__sagemath_symbolics import SR

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import JumpTerm
from skcomplex.components.laws.utils import divergence, draw, reduction, where
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import BackendWarning, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Call, Observable

from ...conftest import _horizon

STEPS = 2000
MATRIX = [[0.9, 0.1], [0.4, 0.6]]
BATCH_SHAPES: list[tuple[int, ...]] = []


def _counts(label, laws, *, n=1.0, r=0.5, size=None):
    """Return an element with one count `n` and one rate `r`, and the interaction whose `laws` change them."""
    return Element(label, states={'n': n}, constants={'r': r, 'n_members': size}), Interaction(
        f'{label}_laws',
        laws=laws,
    )


def _system(label, laws, *, n=1.0, r=0.5, size=None, **settings):
    """Return the system of one element of counts whose interaction `laws` sets the laws of the namespace."""
    element, interaction = _counts(label, laws, n=n, r=r, size=size)
    return System(components=[element, interaction], **settings)


def _relative(label, s):
    """Return the growth of the element `label`, whose rate reads its values by path relative to the interaction."""
    return [
        DynamicLaw(
            target=s.get_value(f'{label}.n'),
            rate=Call(lambda t, values: values[f'{label}.r'] * values[f'{label}.n'], relative=True),
        ),
    ]


def _symbolic(s):
    """Return the symbolic form of the growth."""
    return [DynamicLaw(target=s.get_value('a.n'), rate=s.get_value('a.r') * s.get_value('a.n'))]


def _policy(s):
    """Return the random walk, whose update draws from the stream of the simulation."""
    return [
        DynamicLaw(
            target=s.get_value('a.n'),
            update=Call(lambda t, n, random_state: n + random_state.normal(), (s.get_value('a.n'),), random=True),
        ),
    ]


def _batch(s):
    """Return the growth, whose rate runs once over a whole group and counts its calls."""

    def rate(t, n, r):
        BATCH_SHAPES.append(np.shape(n))
        return r * n

    return [
        DynamicLaw(
            target=s.get_value('herd.n'),
            rate=Call(rate, (s.get_value('herd.n'), s.get_value('herd.r')), vectorized=True),
        ),
    ]


def test_call_rejects_relative_names_next_to_arguments():
    """Test that a relative call takes no arguments."""
    with pytest.raises(ValidationError, match='remove the arguments'):
        Call(lambda t, n: n, (SR(1),), relative=True)._check()


def test_relative_call_reads_its_own_values_under_every_label():
    """Test that one function reads its own states under two labels and in a nested system."""
    reference = _system('a', _symbolic).prepare().simulate(horizon=_horizon(1, 0.01))
    expected = reference.get_values('a.n')[-1]
    c, c_laws = _counts('c', partial(_relative, 'c'))
    inner = System('inner', components=[c, c_laws])
    (a, a_laws), (b, b_laws) = _counts('a', partial(_relative, 'a')), _counts('b', partial(_relative, 'b'), n=1.0)
    system = System(components=[a, b, a_laws, b_laws, inner])
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.01))
    for name in ('a.n', 'b.n', 'inner/c.n'):
        assert trajectory.get_values(name)[-1] == pytest.approx(expected, rel=1e-6)


def test_random_call_repeats_with_one_seed():
    """Test that a function that draws from the stream it receives repeats its run with one seed."""

    def run(seed):
        trajectory = _system('a', _policy).set_params(random_state=seed).prepare().simulate(horizon=50)
        return trajectory.get_values('a.n')

    first, second, other = run(1), run(1), run(2)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_vectorized_call_runs_once_over_the_group():
    """Test that a function declared to run over the whole group gets arrays of all members in one call."""
    BATCH_SHAPES.clear()
    trajectory = _system('herd', _batch, size=1000).prepare().simulate(horizon=_horizon(0.03, 0.01))
    assert set(BATCH_SHAPES) == {(1000,)}
    assert np.asarray(trajectory.get_values('herd.n'))[-1] == pytest.approx(np.full(1000, np.exp(0.015)), rel=1e-4)


def _mean_field(s):
    """Return the relaxation towards the mean, a rate that runs once over a whole group for every member."""
    n = s.get_value('herd.n')
    return [DynamicLaw(target=n, rate=Call(lambda t, n: np.full(n.size, n.mean()) - n, (n,), vectorized=True))]


def test_vectorized_call_reads_every_member_in_the_jacobian_pattern():
    """Test that a call over the whole group may read any member, so its Jacobian pattern couples all members."""
    problem = _system('herd', _mean_field, size=4, backend=NumpyBackend()).prepare()._problem
    assert problem.jacobian.get_pattern().toarray().all()


@pytest.mark.parametrize(
    'value',
    [Call(lambda t, values: values['a.r'] * values['a.n'], relative=True)],
)
def test_call_options_on_numba_run_in_python(value):
    """Test that a call with an option runs on the Numba backend with the warning of the fallback."""
    with pytest.warns(BackendWarning, match='every DynamicLaw rate in Python'):
        problem = (
            _system('a', lambda s: [DynamicLaw(target=s.get_value('a.n'), rate=value)], backend=NumbaBackend())
            .prepare()
            ._problem
        )
    assert problem.backends['RateTerm'] == 'python'


def _jumps(change, backend):
    """Return the system of a count that jumps at the rate `r` by a number or a function."""
    return _system(
        'a',
        lambda s: [
            DynamicLaw(jumps={'jump': {'frequency': s.get_value('a.r'), 'change': {s.get_value('a.n'): change}}}),
        ],
        backend=backend,
    )


def test_jump_change_function_equals_the_number_on_numpy():
    """Test that a jump whose change is a function gives the run of the number that it returns."""
    system, reference = _jumps(lambda t, values: 2.0, NumpyBackend()), _jumps(2.0, NumpyBackend())
    runs = [item.set_params(random_state=3).prepare().simulate(horizon=20.0) for item in (system, reference)]
    assert np.array_equal(runs[0].get_values('a.n'), runs[1].get_values('a.n'))


def test_jump_change_function_reads_the_state_at_each_firing():
    """Test that each firing applies the change the function returns at the state of that firing."""
    change = Call(lambda t, values: values['a.n'], relative=True)
    trajectory = _jumps(change, NumpyBackend()).set_params(random_state=0).prepare().simulate(horizon=20.0)
    counts = np.unique(trajectory.get_values('a.n'))
    assert set(np.log2(counts)) <= set(range(64))
    assert counts.size > 1


def test_jump_change_function_on_numba_runs_in_python():
    """Test that a jump whose change is a function falls back with the warning on the Numba backend."""
    with pytest.warns(BackendWarning, match='every DynamicLaw jump in Python'):
        trajectory = (
            _jumps(lambda t, values: 2.0, NumbaBackend()).set_params(random_state=3).prepare().simulate(horizon=20.0)
        )
    assert np.all(np.asarray(trajectory.get_values('a.n')) % 2 == 1)


def _step(s):
    """Return the step of a two-state chain that draws its next state from the row of `MATRIX` of its state."""
    x = s.get_value('a.x')
    weights = [where(x == 0, MATRIX[0][column], MATRIX[1][column]) for column in range(2)]
    return [DynamicLaw(target=x, update=draw('step', 'categorical', weights=weights))]


def _stepper(seed):
    """Return a function that draws the next state of a two-state chain from the row of `MATRIX` of its state."""
    rng = np.random.default_rng(seed)

    def step(t, values):
        """Return the next state."""
        return float(rng.choice(2, p=MATRIX[int(values['a.x'])]))

    return step


def _chain(step, backend=None):
    """Return the states of a long run of a chain whose step is a law function or a function of the values."""
    laws = step if step is _step else lambda s: [DynamicLaw(target=s.get_value('a.x'), update=step)]
    chain = Interaction('chain', laws=laws)
    system = System(
        components=[Element('a', states={'x': 0}), chain],
        backend=backend or NumpyBackend(),
        random_state=7,
    )
    return np.asarray(system.prepare().simulate(horizon=STEPS).get_values('a.x'), dtype=int)


def test_transition_function_matches_the_frequencies_of_the_symbolic_matrix():
    """Test that a function of the values gives the stationary frequency of the symbolic matrix."""
    symbolic, function = _chain(_step), _chain(_stepper(7))
    assert symbolic.mean() == pytest.approx(0.2, abs=0.05)
    assert function.mean() == pytest.approx(0.2, abs=0.05)


def test_transition_function_on_numba_runs_in_python():
    """Test that a function of the values falls back with the warning on the Numba backend."""
    with pytest.warns(BackendWarning, match='every DynamicLaw update in Python'):
        states = _chain(_stepper(7), NumbaBackend())
    assert states.mean() == pytest.approx(0.2, abs=0.05)


def _renewals(waiting):
    """Return the laws of a count of renewals after waiting times given as a draw or a function."""

    def laws(s):
        """Return the rate and the renewal."""
        n = s.get_value('a.n')
        return [
            DynamicLaw(target=n, rate=0.0),
            DynamicLaw(jumps={'renewal': {'waiting': waiting, 'reset': {n: n + 1}}}),
        ]

    return laws


def _waiting_sampler(rng, size, t, n, r):
    """Return constant waiting times, checking the values it receives."""
    assert np.shape(t) == (size,)
    assert np.ndim(n) in {0, 1}
    return rng.uniform(r, r) * np.ones(size)


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_renewal_sampler_counts_like_its_constant_waiting_time(backend):
    """Test that a waiting time given as a function renews like the constant it returns."""
    system = _system('a', _renewals(_waiting_sampler), n=0.0, solver=RungeKuttaSolver(dt=0.01), backend=backend())
    with_backend = system.set_params(random_state=0).prepare().simulate(horizon=10.2)
    assert with_backend.get_values('a.n')[-1] == pytest.approx(20.0)


def test_jump_rejects_a_function_in_the_reset_of_a_renewal():
    """Test that a renewal says that its reset is symbolic."""
    with pytest.raises(ValidationError, match='takes symbolic values'):
        JumpTerm(waiting=_waiting_sampler, reset={SR.var('n'): lambda t, values: 0.0})._check()


def _sum(s):
    """Return the rate of a member, the sum of its group."""
    return [DynamicLaw(target=s.get_value('herd.n'), rate=reduction(s.get_value('herd.n')))]


def _function_sum(s):
    """Return the rate of a member, the sum of its group through a function."""
    return [DynamicLaw(target=s.get_value('herd.n'), rate=reduction(s.get_value('herd.n'), kind=np.sum))]


def _reduced(laws, backend):
    """Return the final values of a group that grows by a reduction over it."""
    system = _system('herd', laws, n=np.array([1.0, 2.0, 4.0]), size=3, backend=backend)
    trajectory = system.prepare().simulate(horizon=_horizon(0.5, 0.01))
    return np.asarray(trajectory.get_values('herd.n'))[-1]


def test_reduction_function_equals_the_symbolic_reduction():
    """Test that a reduction by a function gives the trajectory of the symbolic reduction."""
    assert _reduced(_function_sum, NumpyBackend()) == pytest.approx(_reduced(_sum, NumpyBackend()), rel=1e-9)


def test_reduction_function_on_numba_runs_in_python():
    """Test that a reduction by a function falls back with the warning on the Numba backend."""
    with pytest.warns(BackendWarning, match='the function reduction'):
        values = _reduced(_function_sum, NumbaBackend())
    assert values == pytest.approx(_reduced(_sum, NumpyBackend()), rel=1e-9)


def _system_output(t, values):
    """Return the value of a system trained elsewhere from the values of a system."""
    return 2.0 * values['a.n'] + t


def test_observable_function_records_its_value_at_every_frame():
    """Test that an observable given as a function gives the expression that it computes at every frame."""
    observables = [Observable('learned', function=_system_output)]
    for backend in (NumpyBackend(), NumbaBackend()):
        system = _system('a', _symbolic, backend=backend).prepare()
        trajectory = system.set_params(observables=observables).prepare().simulate(horizon=_horizon(1, 0.1))
        expected = 2.0 * np.asarray(trajectory.get_values('a.n')) + np.asarray(trajectory.times)
        assert np.asarray(trajectory.get_values('learned')) == pytest.approx(expected)


def _burgers_speed(t, values):
    """Return the wave speed of the Burgers flux."""
    return values['u']


def _burgers(scheme, scheme_params=None):
    """Return the final values of a Burgers field under a finite-volume scheme."""
    n = 40
    centers = (np.arange(n) + 0.5) * 2 * np.pi / n
    space = LatticeSpace(
        n,
        spacing=2 * np.pi / n,
        discretization='finite-volume',
        scheme=scheme,
        scheme_params=scheme_params,
    )
    field = Element('line', states={'u': 1.0 + 0.5 * np.sin(centers)}, space=space)
    flux = Interaction(
        'flux',
        laws=lambda s: [DynamicLaw(target=s.get_value('line.u'), rate=-divergence([s.get_value('line.u') ** 2 / 2]))],
    )
    system = System(components=[field, flux], solver=RungeKuttaSolver(method='ssprk', dt=0.01))
    return np.asarray(system.prepare().simulate(horizon=_horizon(0.5, 0.5)).get_values('line.u'))[-1]


def test_scheme_speed_function_equals_the_eigenvalues():
    """Test that a wave speed given as a function gives the run of the same speed from the Jacobian."""
    assert _burgers('rusanov', {'speed': _burgers_speed}) == pytest.approx(_burgers(None), abs=1e-9)
