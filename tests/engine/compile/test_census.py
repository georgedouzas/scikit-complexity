"""Test the census pass on couplings over the neighbours of fields."""

import importlib
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.laws.utils import laplacian, logistic, neighbors
from skcomplex.components.spaces import CellComplexSpace, LatticeSpace, Neighborhood, NetworkSpace
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import MetropolisSolver, RungeKuttaSolver, ScipyODESolver
from skcomplex.errors import IncompatibleLawsError, ValidationError
from skcomplex.systems import Element, Interaction, System

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'})


def _rate(field, function=None, *, reduce='sum', backend=NumpyBackend, D=0.0, size=None, space=None):
    """Return the rate of the state `u` of a field at its initial values.

    The rate is `D` times the Laplacian of `u`, plus the reduction of a function of both ends over the neighbours.
    """

    def laws(s):
        u = s.target.u
        rate = s.target.D * laplacian(u) if D else 0 * u
        if function is not None:
            rate = rate + neighbors(
                function(SimpleNamespace(member=s.target, other=s.target.other)),
                kind=reduce,
                neighborhood=NEAREST if isinstance(space, LatticeSpace) else None,
            )
        return [DynamicLaw(target=u, rate=rate)]

    element = Element('m', values={'u': field, 'D': D}, n_members=size, space=space)
    rule = Interaction('c', roles={'target': 'm'}, laws=laws)
    problem = System(components=[element, rule], backend=backend()).prepare()._problem
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    return np.ravel(problem.states.read(drift, 'm.u'))


def _logistic(s):
    """Return a smooth step of the other member's state."""
    return logistic(s.other.u - 0.4, 0, 0.1)


def _neighbor_sum(padded):
    """Return the sum over the four nearest sites of a smooth step of a padded 2D field."""
    step = 1 / (1 + np.exp(-(padded - 0.4) / 0.1))
    return step[:-2, 1:-1] + step[2:, 1:-1] + step[1:-1, :-2] + step[1:-1, 2:]


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_declared_laws_sum_a_function_of_both_ends_over_the_lattice_neighbours(backend):
    """Test that a coupling on a periodic lattice field equals the direct sum over the four nearest sites."""
    field = np.random.default_rng(0).random((6, 5))
    rate = _rate(field, _logistic, backend=backend, space=LatticeSpace((6, 5)))
    expected = _neighbor_sum(np.pad(field, 1, mode='wrap'))
    assert np.abs(rate - np.ravel(expected)).max() < 1e-12


def test_declared_laws_read_the_fixed_value_beyond_fixed_edges():
    """Test that a coupling on a field with a fixed boundary reads the fixed value beyond the edges."""
    field = np.random.default_rng(1).random((6, 5))
    space = LatticeSpace((6, 5), boundary={'u': ('fixed', 0.5)})
    expected = _neighbor_sum(np.pad(field, 1, constant_values=0.5))
    assert np.abs(_rate(field, _logistic, space=space) - np.ravel(expected)).max() < 1e-12


def test_declared_laws_agree_with_the_edge_kernel_away_from_fixed_edges():
    """Test that a coupling on a field with fixed edges matches the edge kernel of a group at the interior sites."""
    field = np.random.default_rng(2).random((7, 6))
    lowered = _rate(field, _logistic, space=LatticeSpace((7, 6), boundary={'u': ('fixed', 0.0)}))
    edges = _rate(np.ravel(field), _logistic, size=42, space=LatticeSpace((7, 6)))
    difference = np.reshape(lowered - edges, (7, 6))
    assert np.abs(difference[1:-1, 1:-1]).max() < 1e-12
    assert np.abs(difference).max() > 1e-3


def test_declared_laws_lower_a_linear_exchange_on_a_network():
    """Test that a coupling on a network field sums `g (x_j - x_i) + xi x_j` as `g L x + xi A x`."""
    graph = nx.connected_watts_strogatz_graph(20, 4, 0.3, seed=0)
    field = np.random.default_rng(3).random(20)
    rate = _rate(field, lambda s: 0.3 * (s.other.u - s.member.u) + 0.05 * s.other.u, space=NetworkSpace(graph))
    adjacency = nx.to_numpy_array(graph)
    laplacian_matrix = adjacency - np.diag(adjacency.sum(axis=1))
    expected = 0.3 * laplacian_matrix @ field + 0.05 * adjacency @ field
    assert np.abs(rate - expected).max() < 1e-12


def test_declared_laws_lower_a_diffusive_coupling_to_the_spectral_laplacian():
    """Test that a coupling `D (x_j - x_i)` on a spectral field is `D` times the field's Fourier Laplacian."""
    positions = np.arange(32) * 2 * np.pi / 32
    field = np.sin(3 * positions)
    space = LatticeSpace(32, spacing=2 * np.pi / 32, discretization='spectral')
    rate = _rate(field, lambda s: 0.7 * (s.other.u - s.member.u), space=space)
    expected = -0.7 * (2 * np.pi / 32) ** 2 * 9 * field
    assert np.abs(rate - expected).max() < 1e-12


@pytest.mark.extra('finite-elements')
def test_declared_laws_lower_a_diffusive_coupling_to_the_finite_element_laplacian():
    """Test that a coupling `D (x_j - x_i)` on a mesh field is `D` times the finite element Laplacian."""
    mesh = importlib.import_module('skfem').MeshTri.init_sqsymmetric().refined(2)
    field = np.sin(np.pi * mesh.p[0]) * mesh.p[1]
    space = CellComplexSpace(points=mesh.p, cells=mesh.t)
    coupled = _rate(field, lambda s: 0.7 * (s.other.u - s.member.u), space=space)
    assert np.abs(coupled - _rate(field, D=0.7, space=space)).max() < 1e-12


def test_declared_laws_divide_the_mean_by_the_lattice_neighbours():
    """Test that the mean of a coupling on a periodic lattice field divides the sum by the four nearest sites."""
    field = np.random.default_rng(4).random((5, 5))
    expected = _neighbor_sum(np.pad(field, 1, mode='wrap')) / 4
    assert np.abs(_rate(field, _logistic, reduce='mean', space=LatticeSpace((5, 5))) - np.ravel(expected)).max() < 1e-12


def _get_plant(laws, **values):
    """Return the prepared system of a plant whose program a rule sets."""
    plant = Element('plant', values={'v': 0.0, 'w': 0.0, **values})
    return System(components=[plant, Interaction('lp', roles={'target': 'plant'}, laws=laws)]).prepare()


def _get_dispatch(s):
    """Return the dispatch of two plants of a capacity at the least cost, the greatest output."""
    v, w = s.target.v, s.target.w
    bounds = [StaticLaw(constraint=v >= 0), StaticLaw(constraint=w >= 0), StaticLaw(constraint=v <= 3)]
    return [StaticLaw(objective=-(2 * v + w), over=[v, w]), StaticLaw(constraint=v + w <= s.target.cap), *bounds]


def test_linear_objective_with_its_constraints_is_solved_as_a_linear_program():
    """Test that a linear objective with linear inequalities sets its targets to the optimum of a linear program."""
    system = _get_plant(_get_dispatch, cap=5.0)
    trajectory = system.simulate(horizon=0.0)
    assert [float(trajectory.get_values(name)[0]) for name in ('plant.v', 'plant.w')] == [3.0, 2.0]
    assert float(trajectory.get_values('plant.objective_0')[0]) == -8.0
    assert system.constants_ == ('plant.cap',)


def test_linear_program_records_the_duals_of_its_constraints():
    """Test that `duals=True` records the change of the optimum with the right side of each constraint."""

    def laws(s):
        v, w = s.target.v, s.target.w
        bounds = [StaticLaw(constraint=v >= 0), StaticLaw(constraint=w >= 0), StaticLaw(constraint=v <= 3)]
        return [
            StaticLaw(objective=-(2 * v + w), over=[v, w], objective_params={'duals': True}),
            StaticLaw(constraint=v + w <= s.target.cap),
            *bounds,
        ]

    trajectory = _get_plant(laws, cap=5.0).simulate(horizon=0.0)
    duals = [float(trajectory.get_values(f'plant.dual_{index}')[0]) for index in range(4)]
    assert duals == pytest.approx([-1.0, 0.0, 0.0, -1.0])


def test_linear_program_is_solved_at_every_time_of_a_run():
    """Test that a program whose capacity grows in time sets its targets at every time."""
    plant = Element('plant', values={'v': 0.0, 'w': 0.0, 'cap': 1.0})
    grow = Interaction(
        'grow',
        roles={'target': 'plant'},
        laws=lambda s: [DynamicLaw(target=s.get_value('plant.cap').diff(s.get_value('time')), rate=1.0)],
    )
    program = Interaction('lp', roles={'target': 'plant'}, laws=_get_dispatch)
    trajectory = System(components=[plant, program, grow]).prepare().simulate(horizon=np.arange(3.0))
    assert trajectory.get_values('plant.v').tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert trajectory.get_values('plant.w').tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_sequence_of_objectives_is_minimised_in_order():
    """Test that the second objective is minimised while the first one keeps its optimum."""

    def laws(s):
        v, w = s.target.v, s.target.w
        bounds = [
            StaticLaw(constraint=v >= 0),
            StaticLaw(constraint=w >= 0),
            StaticLaw(constraint=w <= 3),
            StaticLaw(constraint=v + w <= 4),
        ]
        return [StaticLaw(objective=[-(v + w), abs(v)], over=[v, w]), *bounds]

    trajectory = _get_plant(laws).simulate(horizon=0.0)
    assert [float(trajectory.get_values(name)[0]) for name in ('plant.v', 'plant.w')] == pytest.approx([1.0, 3.0])
    assert float(trajectory.get_values('plant.objective_1')[0]) == pytest.approx(1.0)


def test_objective_is_sought_only_where_it_is_active():
    """Test that an inactive program sets its targets to zero, and an infeasible one to zero with the policy."""

    def laws(s):
        v = s.target.v
        active = s.target.switch > 0
        return [
            StaticLaw(objective=-v, over=[v], active=active, objective_params={'infeasible': 'zero'}),
            StaticLaw(constraint=v <= 2),
            StaticLaw(constraint=v >= 1),
        ]

    assert float(_get_plant(laws, switch=1.0).simulate(horizon=0.0).get_values('plant.v')[0]) == 2.0
    assert float(_get_plant(laws, switch=0.0).simulate(horizon=0.0).get_values('plant.v')[0]) == 0.0

    def infeasible(s):
        v = s.target.v
        return [
            StaticLaw(objective=-v, over=[v], objective_params={'infeasible': 'zero'}),
            StaticLaw(constraint=v <= 1),
            StaticLaw(constraint=v >= 2),
        ]

    assert float(_get_plant(infeasible).simulate(horizon=0.0).get_values('plant.v')[0]) == 0.0


def test_inequality_of_another_interaction_joins_the_program_of_its_target():
    """Test that a bound set by another interaction on a target of a program constrains the program."""
    plant = Element('plant', values={'v': 0.0, 'w': 0.0, 'cap': 5.0})
    program = Interaction('lp', roles={'target': 'plant'}, laws=_get_dispatch)
    limit = Interaction(
        'limit',
        roles={'target': 'plant'},
        laws=lambda s: [StaticLaw(constraint=s.get_value('plant.v') <= 1, over=s.get_value('plant.v'))],
    )
    trajectory = System(components=[plant, program, limit]).prepare().simulate(horizon=0.0)
    assert [float(trajectory.get_values(name)[0]) for name in ('plant.v', 'plant.w')] == [1.0, 4.0]


def test_inequality_outside_a_program_names_its_target():
    """Test that an inequality of an interaction without an objective and without a target is refused."""
    limit = Interaction(
        'limit',
        roles={'target': 'plant'},
        laws=lambda s: [StaticLaw(constraint=s.get_value('plant.v') <= 1)],
    )
    with pytest.raises(ValidationError, match='in `over`'):
        System(components=[Element('plant', values={'v': 0.0}), limit]).prepare()


def test_nonlinear_objective_stays_a_minimum():
    """Test that an objective that is not linear in its targets is minimised, not solved as a linear program."""
    system = _get_plant(lambda s: [StaticLaw(objective=(s.target.v - 2) ** 2, over=s.target.v)])
    assert float(system.simulate(horizon=0.0).get_values('plant.v')[0]) == pytest.approx(2.0, abs=1e-6)


def test_nonlinear_sequence_of_objectives_is_refused():
    """Test that a sequence of objectives that is not linear in its targets raises an error."""
    with pytest.raises(ValidationError, match='sequence of values'):
        _get_plant(lambda s: [StaticLaw(objective=[s.target.v**2, s.target.w], over=[s.target.v, s.target.w])])


def _reflected(s):
    """Return a drift and noise of a walker with a wall at zero that reflects it."""
    x = s.get_value('walker.x')
    return [
        DynamicLaw(target=x.diff(s.get_value('time')), rate=-0.5),
        DynamicLaw(target=x, noise=1.0),
        DynamicLaw(target=x, update=abs(x)),
    ]


@pytest.mark.slow
def test_update_law_beside_rate_laws_corrects_the_state_after_each_step():
    """Test that `UpdateTerm(x, abs(x))` beside rate laws reflects a walker at a wall after each step."""
    walker = Element('walker', values={'x': 0.1})
    wall = Interaction('wall', roles={'target': 'walker'}, laws=_reflected)
    system = System(components=[walker, wall], random_state=1).prepare()
    positions = np.ravel(system.simulate(horizon=20.0).get_values('walker.x'))
    assert system.form_ == 'stochastic differential equations'
    assert positions.min() >= 0.0


@pytest.mark.parametrize(
    'update',
    [
        lambda x: DynamicLaw(target=x, increment=1.0),
        lambda x: UpdateTerm(x, x + 1.0, schedule='sequential', schedule_params={'order': 0}),
    ],
)
def test_update_law_that_steps_a_state_rates_change_is_rejected(update):
    """Test that a step of a state that a rate also changes, which is no correction, is a conflict of law kinds."""
    clash = Interaction(
        'clash',
        roles={'target': 'node'},
        laws=lambda s: [DynamicLaw(target=s.get_value('node.x'), rate=1.0), update(s.get_value('node.x'))],
    )
    system = System(components=[Element('node', values={'x': 0.0}), clash])
    with pytest.raises(IncompatibleLawsError, match=r'DynamicLaw rate: node; DynamicLaw update: node.*\[laws-mixed\]'):
        system.prepare()


def test_update_law_of_a_discrete_child_stays_a_map():
    """Test that an update law of a nested system that steps stays a map beside a continuous parent."""
    decay = Interaction(
        'decay',
        roles={'target': 'tank'},
        laws=lambda s: [
            DynamicLaw(target=s.get_value('tank.v').diff(s.get_value('time')), rate=-0.1 * s.get_value('tank.v')),
        ],
    )
    double = Interaction(
        'double',
        roles={'target': 'count'},
        laws=lambda s: [DynamicLaw(target=s.get_value('count.n'), update=2 * s.get_value('count.n'))],
    )
    child = System('counter', components=[Element('count', values={'n': 1.0}), double])
    system = System(components=[Element('tank', values={'v': 1.0}), decay, child]).prepare()
    counts = np.ravel(system.simulate(horizon=3.0).get_values('counter/count.n'))
    assert counts[-1] == 8.0


def test_census_takes_the_solver_of_the_system_when_the_compiler_has_none():
    """Test that an objective of spins is sampled by the Metropolis solver of its system, not read as a program."""

    def laws(s):
        return [StaticLaw(objective=-s.target.s * neighbors(s.target.other.s) / s.target.T, over=s.target.s)]

    ring = Element('ring', values={'s': np.ones(8), 'T': 1.0}, space=LatticeSpace(8))
    ising = Interaction('ising', roles={'target': 'ring'}, laws=laws)
    system = System(components=[ring, ising], solver=MetropolisSolver(moves={'ring.s': 'flip'}))
    assert PassCompiler().prepare(system).report_.issues == ()


def test_census_corrects_after_each_step_an_input_of_an_element_that_equations_move():
    """Test that an update of the force on a mass whose equation of motion is a constraint runs after every step."""
    mass = Element('mass', values={'x': 1.0, 'force': 0.0})
    motion = Interaction(
        'motion',
        roles={'target': 'mass'},
        laws=lambda s: [
            StaticLaw(constraint=s.get_value('mass.x').diff(s.get_value('time'), 2) == s.get_value('mass.force')),
        ],
    )
    feedback = Interaction(
        'feedback',
        roles={'target': 'mass'},
        laws=lambda s: [DynamicLaw(target=s.get_value('mass.force'), update=-s.get_value('mass.x'))],
    )
    system = System(components=[mass, motion, feedback], solver=RungeKuttaSolver(dt=0.01))
    trajectory = system.prepare().simulate(horizon=1.0)
    assert abs(trajectory.get_values('mass.x')[-1] - np.cos(1.0)) < 1e-2


def test_a_named_jump_of_three_stocks_runs_as_its_mean():
    """Test that a named jump that joins two stocks into a third runs as the rates of its mean with an ODE solver."""
    bind = Interaction(
        'bind',
        roles={'a': 'A', 'b': 'B', 'c': 'C'},
        laws=lambda s: [
            DynamicLaw(
                jumps={
                    'bind': {
                        'frequency': 0.01 * s.get_value('A.n'),
                        'change': {s.get_value('A.n'): -1, s.get_value('B.n'): -1, s.get_value('C.n'): 1},
                    },
                },
            ),
        ],
    )
    molecules = [Element(name, values={'n': n}) for name, n in (('A', 100.0), ('B', 80.0), ('C', 0.0))]
    trajectory = System(components=[*molecules, bind], solver=ScipyODESolver()).prepare().simulate(1.0)
    assert trajectory.get_values('C.n')[-1] == pytest.approx(100 * (1 - np.exp(-0.01)), rel=1e-4)
    assert trajectory.get_values('B.n')[-1] == pytest.approx(80 - 100 * (1 - np.exp(-0.01)), rel=1e-4)
