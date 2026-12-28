"""Test the `_laws` module of `skcomplex.engine.compile`."""

import itertools
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import var

from skcomplex.analysis import loops, symbolic
from skcomplex.components.laws.terms import NoiseTerm, RateTerm, UpdateTerm
from skcomplex.components.laws.utils import bilinear, shift_member, where
from skcomplex.components.spaces import BaseNeighborhood, BaseSpace, CellComplexSpace, LatticeSpace, Neighborhood
from skcomplex.engine.compile._laws import (
    LinearRule,
    LocalRuleLaw,
    OuterTotalisticRule,
    TableRule,
    TotalisticRule,
    _ArrayUpdateLaw,
    _BilinearLaw,
    _FlowTermLaw,
    _LinearObjective,
    _LinearProgramLaw,
    _RuleLaw,
    _SampleLaw,
    _SiteObjective,
)
from skcomplex.engine.problems._monte_carlo_kernel import _Move, _Sampler
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.errors import ConservationError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import MatrixGroup, Quantity, Role

U1 = MatrixGroup('U', 1)
F, G, H, MU, Q = var('f g h mu q')
V, W = var('v w')
SPIN = var('spin')
ENERGY = _SiteObjective(-SPIN, Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}))
ROW = LatticeSpace(5)
AROUND = Neighborhood('radius', {'radius': 1, 'center': True})
LIFE = OuterTotalisticRule({(0, 3): 1, (1, 2): 1, (1, 3): 1})
alive, dead, d = var('alive dead d')


class Wolfram:
    """Elementary cellular automaton by its Wolfram number, which a local rule reads through `get_table()`."""

    def __init__(self, number: int) -> None:
        self.number = number

    def get_table(self) -> dict[tuple[int, ...], int]:
        """Return the next value of every pattern of the left, centre, and right cells."""
        patterns = itertools.product((0, 1), repeat=3)
        return {pattern: (self.number >> (4 * pattern[0] + 2 * pattern[1] + pattern[2])) & 1 for pattern in patterns}


class CyclicMemoryNeighborhood(BaseNeighborhood):
    """Memory set of a cyclic group, the powers `k` of its generator that a cell at `g` reads at `g a^k`."""

    def __init__(self, powers: Sequence[int], *, label: str = 'neighborhood') -> None:
        super().__init__(label)
        self.powers = powers

    def _get_centered(self) -> BaseNeighborhood:
        """Return the memory set with the identity, the cell itself, first."""
        return CyclicMemoryNeighborhood((0, *self.powers))


class CyclicTranslationNeighborhood(BaseNeighborhood):
    """Memory set of a cyclic group that moves with the group element each cell holds."""

    def __init__(self, powers: Sequence[int] = (0,), *, label: str = 'neighborhood') -> None:
        super().__init__(label)
        self.powers = powers

    def _is_translated(self) -> bool:
        """Check whether the sites read move with the values of the cells, which they do."""
        return True


class CyclicSpace(LatticeSpace):
    """Sites of a cyclic group of an order, one per power of its generator, those outside them reading the fill."""

    def __init__(self, powers: Sequence[int], *, order: int, fill: float = 0.0) -> None:
        super().__init__(len(powers), fill=fill)
        self.powers = powers
        self.order = order

    def _get_site_of(self, powers: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
        """Return the site of every power, `size_` for a power of no site."""
        sites = {power % self.order: site for site, power in enumerate(self.powers)}
        return np.vectorize(lambda power: sites.get(int(power) % self.order, len(self.powers)))(powers).astype(np.intp)

    def _get_index_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site `g a^k` of every site `g` and power `k` of a memory set."""
        if not isinstance(neighborhood, CyclicMemoryNeighborhood):
            return super()._get_index_table(neighborhood)
        return self._get_site_of(np.add.outer(np.asarray(self.powers), np.asarray(neighborhood.powers)))

    def _get_translation_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site of `g h a^k` for every site `g`, site `h`, and power `k`."""
        products = np.add.outer(np.add.outer(np.asarray(self.powers), np.asarray(self.powers)), neighborhood.powers)
        return self._get_site_of(products)


def lower(target, form):
    """Return the bilinear law of a rate law with a bilinear form."""
    return _BilinearLaw._get_lowered(RateTerm(target, form))


def test_drive_targets_its_lattice_state():
    """Test that a drive targets the one lattice state it changes."""
    height = var('height')
    assert _ArrayUpdateLaw(height, lambda values, **kwargs: values + 1)._get_targets() == (height,)


def test_drive_needs_a_callable_function():
    """Test that a drive rejects a function that cannot be called."""
    with pytest.raises(ValidationError, match='callable'):
        _ArrayUpdateLaw(var('height'), 1.0)._check()


class ReplayInteraction(Interaction):
    """Drive that sets a chain to one member of an ensemble per step."""

    def __init__(self, label, *, target: Role, ensemble=None):
        super().__init__(label)
        self.target = target
        self.ensemble = ensemble

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the replay."""
        super()._prepare(context)
        self.laws_ = [UpdateTerm(context.get_value(f'{self.target}.x'), self._replay, arrays=True)]

    def _replay(self, values, *, time, **kwargs):
        """Return the member of the frame the step ends at, or the last member after the ensemble ends."""
        return self.ensemble[min(int(time) + 1, len(self.ensemble) - 1)]


def test_drive_replays_an_ensemble_by_the_time_of_the_step():
    """Test that positions at frame 10 are member 10, and positions at frame 40 are member 37 of 38 members."""
    ensemble = np.random.default_rng(0).normal(size=(38, 20, 3))
    chain = Element('chain', values={'x': ensemble[0]}, space=LatticeSpace((20, 3), boundary='fixed'))
    replay = ReplayInteraction('replay', target='chain', ensemble=ensemble)
    system = System(components=[chain, replay], random_state=0).prepare()
    frames = system.simulate(horizon=40).get_lattice('chain.x')
    assert frames[10] == pytest.approx(ensemble[10])
    assert frames[40] == pytest.approx(ensemble[37])


@pytest.mark.parametrize('stochastic', [False, True])
def test_drive_receives_the_keywords_of_every_rule(stochastic):
    """Test that a drive receives the keywords of every rule.

    The keywords are the start time of its step, space, degree, and random, and the generator if stochastic.
    """
    seen = {}

    def drive(values, **keywords):
        seen.update(keywords)
        return values

    space = LatticeSpace((2, 3), boundary='fixed')
    chain = Element('chain', values={'x': 0.0}, space=space)
    interaction = _DriveInteraction('drive', target='chain', function=drive, stochastic=stochastic)
    System(components=[chain, interaction], random_state=0).prepare().simulate(horizon=1)
    assert set(seen) == {'time', 'space', 'degree', 'random'}
    assert (seen['time'], seen['space'], seen['degree']) == (0.0, space, None)
    assert isinstance(seen['random'], np.random.Generator) if stochastic else seen['random'] is None


class _DriveInteraction(Interaction):
    """Interaction with one drive of a given function."""

    def __init__(self, label, *, target: Role, function=None, stochastic=False):
        super().__init__(label)
        self.target = target
        self.function = function
        self.stochastic = stochastic

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive."""
        super()._prepare(context)
        self.laws_ = [
            UpdateTerm(context.get_value(f'{self.target}.x'), self.function, arrays=True, stochastic=self.stochastic),
        ]


class PairElement(Element):
    """Links with a matrix of U(1), two real components."""

    def __init__(
        self,
        label,
        *,
        U: Annotated[object, U1] = (1.0, 0.0),
        space: BaseSpace | None = None,
        on: str | None = None,
    ):
        super().__init__(label, space=space, on=on)
        self.U = U


class RotationInteraction(Interaction):
    """Drive that rotates the phase of every link by its number of faces."""

    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rotation."""
        super()._prepare(context)
        self.laws_ = [UpdateTerm(context.get_value(f'{self.target}.U'), self._rotate, arrays=True)]

    def _rotate(self, values, *, space, **kwargs):
        """Return the components rotated by the number of faces of every link."""
        turns = np.exp(1j * (space.cofaces_[1] < space.boundaries_.shape[0]).sum(axis=1))
        return U1.get_components_of(turns[:, None, None] * U1.get_matrices_of(values))


def test_drive_of_a_matrix_state_receives_the_components_on_a_last_axis_and_the_space():
    """Test that a drive changes all components of every link, read with the space of the group."""
    space = CellComplexSpace(LatticeSpace((3, 3), boundary='fixed'))
    links = PairElement('links', U=np.tile((1.0, 0.0), (12, 1)), space=space, on='edges')
    system = System(
        components=[links, RotationInteraction('turn', target='links')],
        random_state=0,
    ).prepare()
    values = system.simulate(horizon=1).get_values('links.U')
    faces = (space.cofaces_[1] < space.boundaries_.shape[0]).sum(axis=1)
    assert values.shape == (2, 12, 2)
    assert np.allclose(values[1, :, 0] + 1j * values[1, :, 1], np.exp(1j * faces))


class PartialInteraction(Interaction):
    """Drive that targets one component of a matrix state."""

    def __init__(self, label, *, target: Role):
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set a drive of the first component."""
        super()._prepare(context)
        self.laws_ = [
            UpdateTerm(context.get_value(f'{self.target}.U')[0], lambda values, **kwargs: values, arrays=True),
        ]


def test_drive_of_one_component_of_a_matrix_state_raises_an_error():
    """Test that a drive that targets one of the components of a matrix state names the whole state."""
    links = PairElement(
        'links',
        U=np.tile((1.0, 0.0), (18, 1)),
        space=CellComplexSpace(LatticeSpace((3, 3))),
        on='edges',
    )
    system = System(components=[links, PartialInteraction('part', target='links')])
    with pytest.raises(ValidationError, match='Target the whole state'):
        system.prepare().simulate(horizon=0)


def test_lowered_law_runs_into_its_signed_rate_and_outcomes():
    """Test that the lowered law runs into its signed rate and its outcomes at the values of its constants."""
    assert lower(F, bilinear(0.5, None, F, G))._get_value({}) == (0.5, None)
    assert lower(F, bilinear(-2 * MU, None, F, G))._get_value({'mu': 0.1})[0] == pytest.approx(-0.2)
    rate, outcomes = lower(G, bilinear(0.5, np.ones((1, 1, 1)), F, G))._get_value({})
    assert (rate, outcomes) == (0.5, [[[1.0]]])


def test_lowered_law_targets_the_first_density_and_the_target():
    """Test that the lowered law targets the first density, and a target other than it."""
    assert lower(F, bilinear(0.5, None, F, G))._get_targets() == (F,)
    assert lower(H, bilinear(0.5, np.ones((1, 1, 1)), F, G))._get_targets() == (F, H)


def test_lowered_law_evaluates_constant_tables():
    """Test that a table with a constant is evaluated at the value of the constant, which the law reads."""
    law = lower(F, bilinear(Q, [[[Q, 1 - Q]], [[0.5, 0.5]]], F, F, conserved=True))
    rate, outcomes = law._get_value({'q': 0.25})
    assert rate == 0.25
    assert outcomes[0][0] == [0.25, 0.75]
    assert law._get_reads() == {F, Q}


def test_lowered_law_needs_continuous_time_on_class_lattices():
    """Test that the lowered law runs in continuous time on lattices of classes."""
    tags = lower(F, bilinear(1.0, np.full((2, 2, 2), 0.5), F, G, conserved=True))._get_law_tags()
    assert (tags.form, tags.time) == ('bilinear', {'continuous'})
    assert tags.space == {'lattice', 'phase space'}


def test_other_laws_are_kept():
    """Test that a rate without a bilinear form and other laws are kept as they are."""
    rate, noise = RateTerm(F, -F), NoiseTerm(F, 1.0)
    assert _BilinearLaw._get_lowered(rate) is rate
    assert _BilinearLaw._get_lowered(noise) is noise


def test_bilinear_form_is_the_whole_rate():
    """Test that a bilinear form next to other terms of a rate is rejected."""
    with pytest.raises(ValidationError, match='next to other terms'):
        lower(F, bilinear(1.0, None, F, G) - F)


def test_conserved_form_targets_its_first_density():
    """Test that a conserved form changes its first density, whose loss it takes."""
    with pytest.raises(ValidationError, match='Target the first density'):
        lower(H, bilinear(1.0, np.full((2, 2, 2), 0.5), F, G, conserved=True))


def test_get_tags_takes_continuous_discrete_or_static_time():
    """Test that the law is a constraint of the linear program form in continuous, discrete, or static time."""
    tags = _LinearProgramLaw([V], [V <= 1])._get_law_tags()
    assert (tags.kind, tags.form, tags.time) == ('constraint', 'linear program', {'continuous', 'discrete', 'static'})


def test_prepare_targets_the_variables():
    """Test that the targets of the law are its variables."""
    assert _LinearProgramLaw([V, W], [V + W <= 1])._get_targets() == (V, W)


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        (([], []), 'at least one variable'),
        (([V], [V + 1]), 'Sage relation'),
        (([V], [V < 1]), 'Sage relation'),
    ],
)
def test_check_rejects_a_malformed_program(arguments, message):
    """Test that a program without variables, a malformed constraint, or a malformed objective is rejected."""
    with pytest.raises(ValidationError, match=message):
        _LinearProgramLaw(*arguments)._check()


def test_check_rejects_an_unknown_policy_and_sense():
    """Test that an unknown choice for constraints that cannot all hold and an unknown sense are rejected."""
    with pytest.raises(ValidationError, match='raise, zero, hold'):
        _LinearProgramLaw([V], [V <= 1], infeasible='stop')._check()
    with pytest.raises(ValidationError, match='max, min'):
        _LinearProgramLaw([V], [V <= 1], [_LinearObjective(V, sense='most')])._check()


def test_sample_targets_the_state_of_its_move():
    """Test that a Monte Carlo sample targets the moved state, with or without a sampler."""
    assert _SampleLaw(ENERGY, _Move(SPIN), _Sampler('glauber', 2.0))._get_targets() == (SPIN,)
    assert _SampleLaw(ENERGY, _Move(SPIN, 'random-value', values=(0.0, 1.0)))._get_targets() == (SPIN,)


@pytest.mark.parametrize(
    ('move', 'sampler', 'message'),
    [
        (_Move(SPIN, 'swap'), None, 'Unknown move'),
        (_Move(SPIN, 'function'), None, 'callable function'),
        (_Move(SPIN), _Sampler('other'), 'Unknown sampler'),
        (_Move(SPIN), _Sampler(schedule='parallel'), 'Unknown Monte Carlo schedule'),
    ],
)
def test_sample_checks_its_move_and_sampler(move, sampler, message):
    """Test that a Monte Carlo sample checks its move and its sampler."""
    with pytest.raises(ValidationError, match=message):
        _SampleLaw(ENERGY, move, sampler)._check()


@pytest.mark.parametrize(
    ('value', 'rule', 'expected'),
    [
        (lambda total: total % 2, 'totalistic', [0, 1, 1, 1, 0]),
        ({(0, 1): 1}, 'outer-totalistic', [0, 1, 0, 1, 0]),
        (lambda center, left, right, **kwargs: left, None, [0, 0, 0, 1, 0]),
    ],
)
def test_update_with_a_neighborhood_runs_a_local_rule(value, rule, expected):
    """Test that an update with a neighbourhood sets every cell from the ordered values of its neighbours."""
    x = var('x')
    law = UpdateTerm(x, value, neighborhood=AROUND, rule=rule)
    assert LocalRuleLaw._get_local_rule_of(law)._get_value({'space': ROW, 'x': [0, 0, 1, 0, 0]}).tolist() == expected


def test_update_with_a_neighborhood_becomes_a_local_rule():
    """Test that a local rule keeps the settings of its law, `stochastic` among them."""
    a, b = var('a b')

    def flip(*values, random, **kwargs):
        """Return the first value flipped."""
        return 1 - values[0]

    law = UpdateTerm(
        (a, b),
        flip,
        neighborhood=AROUND,
        reads=[b],
        schedule='checkerboard',
        label='flip',
        stochastic=True,
    )
    rule = LocalRuleLaw._get_local_rule_of(law)
    assert (rule.targets, rule.over, rule.rule, rule.reads, rule.schedule, rule.stochastic, rule.label) == (
        (a, b),
        AROUND,
        flip,
        (b,),
        'checkerboard',
        True,
        'flip',
    )
    assert law._get_targets() == (a, b)
    assert not LocalRuleLaw._get_local_rule_of(UpdateTerm(a, flip, neighborhood=AROUND)).stochastic


def test_update_rule_params_set_the_default_and_the_states():
    """Test that the settings of a table give the next value of the patterns a mapping leaves out."""
    x = var('x')
    law = UpdateTerm(
        x,
        {(1,): 2},
        neighborhood=Neighborhood('lattice', {'offsets': ((1,),)}),
        rule='table',
        rule_params={'default': 1},
    )
    assert LocalRuleLaw._get_local_rule_of(law)._get_value({'space': ROW, 'x': [0, 1, 0, 0, 0]}).tolist() == [
        2,
        1,
        1,
        1,
        1,
    ]


def test_local_rule_targets_one_state_or_several_together():
    """Test that a local rule targets one lattice state, or a tuple of them that it updates together."""
    height, grains = var('height grains')
    assert LocalRuleLaw(
        height,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        TotalisticRule({2: 1}),
    )._get_targets() == (height,)
    together = LocalRuleLaw(
        (height, grains),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        lambda z, *n: (z, z),
    )
    assert together._get_targets() == (height, grains)


def test_local_rule_requires_discrete_time_on_sites():
    """Test that a local rule runs in discrete time on a lattice, a network, or another space with sites."""
    tags = LocalRuleLaw(
        var('cell'),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        TotalisticRule({2: 1}),
    )._get_law_tags()
    assert (tags.kind, tags.form, tags.time, tags.sites) == ('update', 'lattice', {'discrete'}, True)
    assert 'lattice' in tags.space
    assert "continuous" not in tags.time


def test_local_rule_rejects_an_unknown_schedule():
    """Test that a local rule rejects a schedule it does not know."""
    with pytest.raises(ValidationError, match='Unknown schedule'):
        LocalRuleLaw(
            var('cell'),
            Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
            TotalisticRule({2: 1}),
            schedule='parallel',
        )._check()


def _run(rule, neighborhood, space, configuration):
    """Return one step of a local rule on a space."""
    law = LocalRuleLaw(var('alive'), neighborhood, rule)
    return law._get_value({'space': space, 'alive': configuration})


def _local_map(rule, neighborhood, space, site, states=2):
    """Return the next value at a site of every pattern of the cells it reads, by one run on every configuration."""
    size = space.prepare().size_
    patterns = list(itertools.product(range(states), repeat=size))
    return _run(rule, neighborhood, space, np.asarray(patterns))[:, site]


def test_run_shift_moves_every_cell_one_site():
    """Test that the shift reads the right neighbour, so every step rolls the ring to the left."""
    configuration = np.array([1, 0, 0, 1, 1, 0])
    image = _run(TableRule({(1,): 1}), Neighborhood('lattice', {'offsets': ((1,),)}), LatticeSpace(6), configuration)
    np.testing.assert_array_equal(image, np.roll(configuration, -1))


def test_run_reads_a_rule_code_through_its_table():
    """Test that a Wolfram code gives rule 90, the sum of the two neighbours modulo 2."""
    image = _run(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(7),
        [0, 0, 0, 1, 0, 0, 0],
    )
    np.testing.assert_array_equal(image, [0, 0, 1, 0, 1, 0, 0])


def test_run_outer_totalistic_rule_reads_the_cell_first():
    """Test that Life turns a blinker and keeps the recorded steps of a glider."""
    space, around = LatticeSpace((5, 5)), Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
    blinker = np.zeros((5, 5), dtype=int)
    blinker[2, 1:4] = 1
    np.testing.assert_array_equal(_run(LIFE, around, space, blinker.ravel()).reshape(5, 5), blinker.T)
    glider = np.zeros((5, 5), dtype=int)
    glider[[0, 1, 2, 2, 2], [1, 2, 0, 1, 2]] = 1
    current = glider.ravel()
    assert np.flatnonzero(_run(LIFE, around, space, current)).tolist() == [5, 7, 11, 12, 16]
    for _ in range(4):
        current = _run(LIFE, around, space, current)
    assert np.flatnonzero(current).tolist() == [7, 13, 16, 17, 18]


def test_run_keeps_the_values_of_elementary_rules():
    """Test that rules 90 and 30 keep their recorded runs and local maps, on one row and on a batch of rows."""
    space = LatticeSpace(11)
    current = np.eye(11, dtype=int)[5]
    rows = [current]
    for _ in range(4):
        current = _run(Wolfram(90), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), space, current)
        rows.append(current)
    assert [np.flatnonzero(row).tolist() for row in rows] == [[5], [4, 6], [3, 7], [2, 4, 6, 8], [1, 9]]
    assert _local_map(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(3),
        1,
    ).tolist() == [
        0,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
    ]
    batch = _run(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        space,
        np.eye(11, dtype=int)[:2],
    )
    assert [np.flatnonzero(row).tolist() for row in batch] == [[1, 10], [0, 2]]
    assert _local_map(
        Wolfram(30),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(3),
        1,
    ).tolist() == [
        0,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
    ]
    current = np.eye(41, dtype=int)[20]
    for _ in range(10):
        current = _run(
            Wolfram(30),
            Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
            LatticeSpace(41),
            current,
        )
    assert np.flatnonzero(current).tolist() == [10, 11, 14, 19, 21, 22, 23, 24, 26, 27, 30]


def test_run_keeps_the_values_of_other_rules():
    """Test that fixed edges with a fill, totalistic, function, and three-state rules keep their recorded steps."""
    fixed = LatticeSpace(5, boundary='fixed', fill=1)
    assert _run(
        Wolfram(90),
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        fixed,
        [0, 0, 1, 0, 0],
    ).tolist() == [
        1,
        1,
        0,
        1,
        1,
    ]
    parity = TotalisticRule(lambda total: total % 2)
    assert _run(
        parity,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 0, 1, 0, 0],
    ).tolist() == [
        0,
        1,
        1,
        1,
        0,
    ]

    def outer_sum(left, _, right):
        """Return the sum of the outer neighbours modulo 2."""
        return (left + right) % 2

    assert _run(
        outer_sum,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 0, 1, 0, 0],
    ).tolist() == [
        0,
        1,
        0,
        1,
        0,
    ]
    three = TotalisticRule(lambda total: total % 3, states=3)
    assert _run(
        three,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 2, 1, 0, 0],
    ).tolist() == [
        2,
        0,
        0,
        1,
        0,
    ]
    pair = Neighborhood('lattice', {'offsets': ((0,), (1,))})
    assert _local_map(three, pair, LatticeSpace(2), 0, states=3).tolist() == [0, 1, 2, 1, 2, 0, 2, 0, 1]
    mapping = TotalisticRule({1: 1}, default=0)
    assert _run(
        mapping,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [0, 0, 1, 0, 0],
    ).tolist() == [
        0,
        1,
        1,
        1,
        0,
    ]
    outer = OuterTotalisticRule(lambda center, total: (center + total) % 2)
    assert _run(outer, Neighborhood('lattice', {'offsets': ((1,),)}), LatticeSpace(3), [1, 0, 0]).tolist() == [1, 0, 1]


def test_run_keeps_the_values_of_linear_rules():
    """Test that linear rules keep their recorded steps over a prime field and the rationals."""
    around = Neighborhood('lattice', {'offsets': ((-1,), (1,))})
    rule90 = LinearRule((1, 1), 'GF(2)')
    assert _run(rule90, around, LatticeSpace(6), [0, 0, 1, 0, 0, 0]).tolist() == [0, 1, 0, 1, 0, 0]
    assert _run(rule90, around, LatticeSpace(6), [1, 0, 1, 1, 0, 0]).tolist() == [0, 0, 1, 1, 1, 1]
    laplacian = LinearRule((1, -2, 1), 'QQ')
    assert _run(
        laplacian,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [1, 0, 0, 1, 0],
    ).tolist() == [
        -2,
        1,
        1,
        -2,
        2,
    ]
    fractions = LinearRule((0.5, 0.25), 'QQ')
    pair = Neighborhood('lattice', {'offsets': ((0,), (1,))})
    assert _run(fractions, pair, LatticeSpace(3), [1, 2, 4]).tolist() == [1.0, 2.0, 2.25]
    modular = LinearRule((1, -2, 1), 'GF(3)')
    assert _run(
        modular,
        Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}),
        LatticeSpace(5),
        [1, 0, 0, 2, 0],
    ).tolist() == [
        1,
        1,
        2,
        2,
        0,
    ]


def test_run_function_rule_reads_keywords_and_sets_several_targets():
    """Test that a function rule reads the keywords of the input, and returns one array per target."""
    height, grains = var('height grains')
    own = Neighborhood('lattice', {'offsets': ((0,),)})
    reading = LocalRuleLaw((height, grains), own, lambda x, y: (x + y, x - y), reads=(height, grains))
    first, second = reading._get_value({'space': LatticeSpace(2), 'height': [1, 2], 'grains': [3, 5]})
    assert first.tolist() == [4, 7]
    assert second.tolist() == [-2, -3]
    scaled = LocalRuleLaw(var('cell'), Neighborhood('lattice', {'offsets': ((0,),)}), lambda x, *, scale: x * scale)
    assert scaled._get_value({'space': LatticeSpace(2), 'cell': [1, 2], 'scale': 0.5}).tolist() == [0.5, 1.0]


def test_run_rejects_invalid_inputs_and_rules():
    """Test that a run without the space or a state, or with an unknown rule or coefficients, raises an error."""
    law = LocalRuleLaw(var('cell'), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), Wolfram(90))
    with pytest.raises(ValidationError, match='reads a mapping'):
        law._get_value({'cell': [0, 1, 0]})
    with pytest.raises(ValidationError, match='reads a mapping'):
        law._get_value({'space': LatticeSpace(3)})
    with pytest.raises(ValidationError, match='is not a table'):
        _run(object(), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), LatticeSpace(3), [0, 1, 0])
    with pytest.raises(ValidationError, match='not a linear rule of 3 neighbours'):
        _run(LinearRule((1,)), Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))}), LatticeSpace(3), [0, 1, 0])
    graph = Neighborhood('adjacency')
    with pytest.raises(ValidationError, match='gives no fixed places'):
        _run(LIFE, graph, LatticeSpace(3), [0, 1, 0])


def test_run_outer_rule_on_a_memory_set_reads_the_identity_first():
    """Test that an outer totalistic rule on a group space reads the site itself before its memory."""
    space = CyclicSpace((0, 1, 2), order=3)
    rule = OuterTotalisticRule({(1, 0): 1, (0, 1): 1})
    assert sorted(_run(rule, CyclicMemoryNeighborhood((1,)), space, [1, 0, 0]).tolist()) == [0, 1, 1]


def test_run_translated_memory_reads_the_product_of_a_site_and_its_value():
    """Test that `x(g · x(g))` reads the product of every site and its value, row by row of configurations."""
    space = CyclicSpace((0, 1, 2, 3, 4, 5), order=6).prepare()
    products = space._get_translation_table(CyclicTranslationNeighborhood())[:, :, 0]
    configurations = np.random.default_rng(0).integers(0, space.size_, (4, space.size_))
    images = _run(lambda value: value, CyclicTranslationNeighborhood(), space, configurations)
    sites = np.arange(space.size_)
    for configuration, image in zip(configurations, images, strict=True):
        np.testing.assert_array_equal(image, configuration[products[sites, configuration]])


def test_run_translated_memory_reads_the_fill_outside_a_ball_or_for_no_element():
    """Test that a product outside a ball, or a value that names no site, reads the fill value."""
    space = CyclicSpace((0, 1, -1), order=6, fill=-1).prepare()
    image = _run(lambda value: value, CyclicTranslationNeighborhood(), space, [1, 1, -1])
    assert image.tolist() == [1, -1, -1]


def test_linear_rule_characteristic_reads_the_field():
    """Test that the characteristic is the prime of a finite field and 0 for the rationals."""
    assert LinearRule((1, 1), 'GF(3)').characteristic == 3
    assert LinearRule((1, 1), 'GF( 5 )').characteristic == 5
    assert LinearRule((1, 1), 'QQ').characteristic == 0


def test_rule_runs_its_function_on_the_agent_and_the_system():
    """Test that a rule of an element receives the agent and the system, and a rule of an interaction the system."""
    moved, world = [], object()
    _RuleLaw(lambda agent, system: moved.append((agent, system)))._get_value(('walker', world))
    _RuleLaw(moved.append)._get_value(world)
    assert moved == [('walker', world), world]


def test_rule_changes_no_state_and_needs_discrete_time():
    """Test that a rule targets no state, since it changes agents in place, and runs in discrete time."""
    law = _RuleLaw(lambda system: None, phase='trade')
    assert (law._get_targets(), law.phase) == ((), 'trade')
    assert (law._get_law_tags().form, law._get_law_tags().time) == ('agent', {'discrete'})


def test_rule_needs_a_callable_function():
    """Test that a rule rejects a function that cannot be called."""
    with pytest.raises(ValidationError, match='callable'):
        _RuleLaw('move')._check()


@pytest.mark.parametrize('members', ['', 3])
def test_rule_members_name_a_role(members):
    """Test that the members of a rule must name a role."""
    with pytest.raises(ValidationError, match='the name of a role'):
        _RuleLaw(lambda agent, system: None, members=members)._check()


def test_a_flow_splits_into_one_term_per_stock_with_its_sign():
    """Test that a flow gives `-f` with the sign -1 on the stock it leaves and `f` with +1 on the one it enters."""
    terms = _FlowTermLaw._get_terms(RateTerm({alive: -1, dead: +1}, d * alive, label='deaths'), 'mortality')
    assert [(term.target, term.value, term.sign, term.label) for term in terms] == [
        (alive, -d * alive, -1, 'deaths'),
        (dead, d * alive, 1, 'deaths'),
    ]


def test_a_rate_of_one_state_is_kept():
    """Test that a rate law whose target is no mapping is returned as it is."""
    law = RateTerm(alive, -d * alive)
    assert _FlowTermLaw._get_terms(law, 'mortality') == [law]


@pytest.mark.parametrize(
    ('law', 'match'),
    [
        (RateTerm({alive: -1, dead: +1}, d * alive), 'no label'),
        (RateTerm({alive: -1, dead: -1}, d * alive, label='deaths'), 'signs'),
        (RateTerm({alive: 2}, d * alive, label='deaths'), 'signs'),
        (RateTerm({}, d * alive, label='deaths'), 'signs'),
    ],
)
def test_a_flow_without_label_or_with_wrong_signs_is_rejected(law, match):
    """Test that a flow needs a label and leaves at most one stock and enters at most one."""
    with pytest.raises(ValidationError, match=match):
        _FlowTermLaw._get_terms(law, 'mortality')


def test_get_terms_of_an_increment_flow_are_increments():
    """Test that an increment update that maps stocks to signs gives one increment term per stock."""
    full, empty = var('full empty')
    flow = UpdateTerm({full: -1, empty: +1}, 0.5 * full, increment=True, label='pour')
    terms = _FlowTermLaw._get_terms(flow, 'pouring')
    assert [(term.target, term.value, term.sign, term.increment) for term in terms] == [
        (full, -0.5 * full, -1, True),
        (empty, 0.5 * full, 1, True),
    ]


def test_get_terms_refuses_an_update_flow_that_is_no_increment():
    """Test that an update law that maps stocks but sets the next value asks for an increment."""
    full = var('full')
    with pytest.raises(ValidationError, match='increment=f'):
        _FlowTermLaw._get_terms(UpdateTerm({full: -1}, 0.5 * full, label='drain'), 'draining')


def test_increment_flow_steps_in_discrete_time_and_records_its_amount():
    """Test that a tank drained by half its level every step halves and records the amount it lost."""
    drain = Interaction(
        'drain',
        roles={'target': 'tank'},
        laws=lambda s: [
            UpdateTerm({s.get_value('tank.level'): -1}, s.get_value('tank.level') / 2, increment=True, label='drain'),
        ],
    )
    system = System(components=[Element('tank', values={'level': 8.0}), drain]).prepare()
    trajectory = system.simulate(horizon=3)
    assert system.form_ == 'discrete map'
    np.testing.assert_allclose(trajectory.get_values('tank.level'), [8.0, 4.0, 2.0, 1.0])
    np.testing.assert_allclose(trajectory.get_values('tank.drain'), [4.0, 2.0, 1.0, 0.5])


@pytest.mark.parametrize(('boundary', 'expected'), [('periodic', [3.0, 2.0, 1.0]), ('fixed', [0.0, 2.0, 4.0])])
def test_increment_flow_to_the_next_member_moves_every_amount_along_the_group(boundary, expected):
    """Test that `{s.n: -1, shift_member(s.n, 1): +1}` moves each site's amount to the next, none past a fixed end."""

    def laws(s):
        n = s.target.n
        return [UpdateTerm({n: -1, shift_member(n, 1, boundary=boundary): +1}, n, increment=True, label='hops')]

    hops = Interaction('hops', roles={'target': 'sites'}, laws=laws)
    sites = Element('sites', values={'n': np.array([2.0, 1.0, 3.0])}, space=LatticeSpace(3, boundary=boundary))
    trajectory = System(components=[sites, hops]).prepare().simulate(horizon=1)
    np.testing.assert_allclose(trajectory.get_values('sites.n')[-1], expected)
    assert np.sum(trajectory.get_values('sites.hops')[0]) == pytest.approx(6.0 if boundary == 'periodic' else 3.0)


class Switch(Element):
    """Switch whose state `lit` is off or on."""

    def __init__(self, label: str, *, lit: Annotated[int, {0, 1}] = 0) -> None:
        super().__init__(label)
        self.lit = lit


def test_increment_flow_moves_a_value_of_a_finite_set():
    """Test that a flow in discrete time moves a value allowed only 0 and 1, since it adds no rate."""
    flip = Interaction(
        'flip',
        roles={'off': 'off', 'on': 'on'},
        laws=lambda s: [
            UpdateTerm(
                {s.get_value('off.lit'): -1, s.get_value('on.lit'): 1},
                s.get_value('off.lit'),
                increment=True,
                label='flip',
            ),
        ],
    )
    trajectory = System(components=[Switch('off', lit=1), Switch('on'), flip]).prepare().simulate(horizon=1)
    assert [trajectory.get_values('off.lit')[-1], trajectory.get_values('on.lit')[-1]] == [0, 1]


class LedgerElement(Element):
    """Two accounts of money and a counter of steps."""

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[float, Quantity('money')] = 10.0,
        b: Annotated[float, Quantity('money')] = 0.0,
        c: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.a = a
        self.b = b
        self.c = c


def _book(s):
    """Return a payment of a tenth of `a` to `b`, a loan of 1 into `a`, and a counter, once per step."""
    e = s.get_value('ledger')
    return [
        UpdateTerm({e.a: -1, e.b: +1}, 0.1 * e.a, increment=True, label='pay'),
        UpdateTerm({e.a: +1}, 1.0, increment=True, label='lend'),
        UpdateTerm(e.c, e.c + 1),
    ]


def test_discrete_flows_are_per_step_and_join_the_updates():
    """Test that in a discrete map a flow moves its amount once per step and money changes only by lending."""
    book = Interaction('book', roles={'target': 'ledger'}, laws=_book)
    trajectory = System(components=[LedgerElement('ledger'), book]).prepare().simulate(horizon=np.arange(6.0))
    assert trajectory.get_values('ledger.a').tolist() == pytest.approx([10.0] * 6)
    assert trajectory.get_values('ledger.b').tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert trajectory.get_values('__boundary.money')[-1] == pytest.approx(5.0)
    assert trajectory.get_values('ledger.c')[-1] == pytest.approx(5.0)


class PeopleElement(Element):
    """Population of people with a birth rate `b` and a death rate `d`."""

    def __init__(
        self,
        label: str,
        *,
        n: Annotated[float, Quantity('people')] = 10.0,
        b: float = 0.03,
        d: float = 0.01,
    ) -> None:
        super().__init__(label)
        self.n = n
        self.b = b
        self.d = d


def _life(s):
    """Return births and deaths in proportion to the population."""
    e = s.get_value('pop')
    return [RateTerm({e.n: +1}, e.b * e.n, label='births'), RateTerm({e.n: -1}, e.d * e.n, label='deaths')]


def test_population_births_dominate_and_set_the_net_inflow():
    """Test that births dominate deaths, and that the net inflow of people is births minus deaths."""
    system = System(
        components=[PeopleElement('pop'), Interaction('life', roles={'target': 'pop'}, laws=_life)],
    )
    dominance = loops(system.prepare().simulate(horizon=np.arange(6.0)), kind='dominance')
    assert dominance.gains[-1] == pytest.approx([0.03, -0.01])
    assert dominance.polarities[int(dominance.dominant[-1])] == 'reinforcing'
    assert str(symbolic(system, kind='conservation').inflows['people']) == 'b_pop*n_pop - d_pop*n_pop'


class TubElement(Element):
    """Tub of water, a quantity that only flows."""

    def __init__(self, label: str, *, water: Annotated[float, Quantity('water')] = 0.0) -> None:
        super().__init__(label)
        self.water = water


def _clipped(s):
    """Return an inflow and an update that clips the level at 2, which destroys water."""
    water = s.get_value('tub.water')
    return [RateTerm({water: +1}, 1.0, label='faucet'), UpdateTerm(water, where(water > 2, 2, water))]


@pytest.mark.slow
def test_conservation_observer_detects_drift_beyond_the_flows():
    """Test that clipping a stock outside its flows destroys water, which the conservation observer reports."""
    clip = Interaction('clip', roles={'target': 'tub'}, laws=_clipped)
    system = System(components=[TubElement('tub'), clip]).prepare()
    with pytest.raises(ConservationError, match="'water' drifted"):
        system.simulate(observers=[ConservationObserver()], horizon=np.arange(6.0))
