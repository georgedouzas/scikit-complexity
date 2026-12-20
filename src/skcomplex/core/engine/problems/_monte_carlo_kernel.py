"""Monte Carlo sampling of a lattice state."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse

from ...errors import SolverError
from ...types import Array, Indices
from ._base import BaseKernel
from ._expression_printer import ExpressionPrinter
from ._rule_kernel import _Arguments, _LatticeState
from ._run_state import RunState


@dataclass(frozen=True)
class _Move:
    """The change a Monte Carlo sweep proposes for the value of a site.

    The kind is a `MoveKind`, `values` are what a random-value move draws from, `width` is the largest change of a
    rotation or the standard deviation of a Gaussian move, and `function(values, random)` proposes the values of a
    function move.
    """

    target: object
    kind: str = 'flip'
    values: tuple[float, ...] = ()
    width: float = 0.0
    function: Callable[..., object] | None = None


@dataclass(frozen=True)
class _Sampler:
    """The rule that keeps or rejects the moves of a Monte Carlo sweep.

    It decides at an intensity, in the order of a schedule. The kind is a `SamplerKind` and the schedule one of `SWEEPS`
    of the `ScheduleKind` vocabulary.
    """

    kind: str = 'metropolis'
    intensity: object = 1.0
    schedule: str = 'checkerboard'


class MonteCarloKernel(BaseKernel):
    """A kernel of Monte Carlo moves on a lattice, accepted by the change they cause.

    At every step it proposes moves of the sites, such as flipping a spin, computes the change of the local objective
    each move would cause, and accepts it with a probability that falls with that change, by the Metropolis, heat bath,
    or cluster rules, on all sites at once in a checkerboard pattern or one by one. It samples the spins of a magnet,
    the opinions of a society, and the alleles of a population.

    Read more in the user guide, under Solvers.

    Args:
        owner:
            The path of the component that declares the objective.

        target:
            The lattice state the move changes.

        table:
            The member index of every neighbour of every site.

        delta:
            The objective change `delta(value, *neighbours, proposal, **arguments)` over arrays of sites.

        arguments:
            The parameters and states the objective and the intensity read.

        intensity:
            The intensity of the acceptance as a function of the arguments.

        move:
            The move.

        sampler:
            The acceptance rule and the schedule.

        classes:
            The sites of every class of the colored or checkerboard schedule.

        masked:
            Whether the objective change reads the mask of the real neighbours of a neighbour sum.

        bond:
            For cluster moves, the half change `bond(value, neighbour, **arguments)` of the objective of a site with one
            neighbour when the value of the site flips and then the value of the neighbour flips, or `None`.

        boundary:
            For a local objective over cofaces, the incidence of the cells of the state and their cofaces, or `None`.

        signs:
            For a local objective over cofaces, the sign of every coface of every cell, which `table` then lists.

    See Also:
        RuleKernel: Runs a local rule of a lattice.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import ObjectiveLaw
        >>> from skcomplex.core.components.laws.utils import neighbors
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.engine.solvers import MetropolisSolver
        >>> from skcomplex.core.systems import System
        >>> sampling = Interaction('sampling', roles={'target': 'spins'},
        ...     laws=lambda s: [ObjectiveLaw(-s.target.spin * neighbors(s.target.other.spin), s.target.spin)])
        >>> spins = Element('spins', values={'spin': [1.0] * 16}, space=LatticeSpace((4, 4)))
        >>> solver = MetropolisSolver(moves={'spins.spin': 'flip'})
        >>> system = System(elements=[spins], interactions=[sampling], solver=solver)
        >>> kernel = system.prepare().simulate(horizon=0).problem.lattice[0]
        >>> kernel.sampler.kind, kernel.move.kind
        ('metropolis', 'flip')
    """

    values_: None

    def __init__(
        self,
        owner: str,
        target: _LatticeState,
        table: Indices,
        delta: Callable[..., object],
        arguments: _Arguments,
        *,
        intensity: Callable[..., object],
        move: _Move,
        sampler: _Sampler,
        classes: tuple[Indices, ...] = (),
        masked: bool = False,
        bond: Callable[..., object] | None = None,
        boundary: scipy.sparse.csr_array | None = None,
        signs: Array | None = None,
    ) -> None:
        self.owner = owner
        self.target = target
        self.table = table
        self.delta = delta
        self.arguments = arguments
        self.intensity = intensity
        self.move = move
        self.sampler = sampler
        self.classes = classes
        self.masked = masked
        self.bond = bond
        self.boundary = boundary
        self.signs = signs

    def _get_objective_change(
        self,
        x: Array,
        values: Array,
        sites: Indices,
        proposal: Array,
        keywords: Mapping[str, object],
    ) -> Array:
        """Return the objective change of moving some sites to proposed values."""
        rows = self.table[sites]
        if self.boundary is None or self.signs is None:
            neighbours = np.append(x[self.target.sites], self.target.space.fill)[rows]
            masks = (rows != self.target.size).astype(float).T if self.masked else ()
        else:
            signs = self.signs[sites]
            around = np.append(self.boundary @ x[self.target.sites], 0.0)[rows] - signs * values[:, None]
            neighbours = np.hstack([around, signs])
            masks = (rows != self.boundary.shape[0]).astype(float).T
        change = ExpressionPrinter._get_values_of(
            self.delta(self.time_, values, *neighbours.T, proposal, *masks, *keywords.values()),
        )[0]
        return np.broadcast_to(np.asarray(change, dtype=float), values.shape)

    def _propose(self, values: Array, rng: np.random.Generator) -> Array:
        """Return proposed values for some sites."""
        if self.move.kind == 'flip':
            return -values
        if self.move.kind == 'random-value':
            return np.asarray(self.move.values)[rng.integers(len(self.move.values), size=values.size)]
        if self.move.kind == 'gaussian':
            return values + rng.normal(0.0, self.move.width, size=values.size)
        if self.move.kind == 'function' and self.move.function is not None:
            return np.broadcast_to(np.asarray(self.move.function(values.copy(), rng), dtype=float), values.shape)
        return values + rng.uniform(-self.move.width, self.move.width, size=values.size)

    def _get_intensity_of(self, keywords: Mapping[str, object]) -> Array:
        """Return the intensity at some sites after checking it is positive."""
        arguments = [np.asarray(value, dtype=float) for value in keywords.values()]
        with np.errstate(divide='ignore'):
            value = ExpressionPrinter._get_values_of(self.intensity(self.time_, *arguments))[0]
        intensity = np.asarray(value, dtype=float)
        if np.any(intensity <= 0):
            error_msg = f'The intensity of {self.owner} is {intensity}, but it must be positive.'
            raise SolverError(error_msg)
        return intensity

    @staticmethod
    def _get_scaled(change: Array, intensity: Array) -> Array:
        """Return a change of the objective times the intensity."""
        return np.where(change == 0.0, 0.0, change * np.where(change == 0.0, 1.0, intensity))

    def _grow(self, x: Array, p: Array, values: Array, sites: Indices, rng: np.random.Generator) -> Indices:
        """Return the neighbours that bonds add to a cluster from its newest sites."""
        rows = self.table[sites]
        keywords = {
            name: value[:, None] if isinstance(value, np.ndarray) else value
            for name, value in self.arguments.get_values(x, p, sites).items()
        }
        intensity = self._get_intensity_of(keywords)
        neighbours = np.append(values, self.target.space.fill)[rows]
        if self.bond is None:
            error_msg = f'The Monte Carlo laws of {self.owner} make cluster moves without the objective of a bond.'
            raise SolverError(error_msg)
        bond = ExpressionPrinter._get_values_of(
            self.bond(self.time_, values[sites][:, None], neighbours, *keywords.values()),
        )[0]
        bonds = np.broadcast_to(np.asarray(bond, dtype=float), rows.shape)
        with np.errstate(over='ignore'):
            probability = 1.0 - np.exp(np.minimum(self._get_scaled(bonds, intensity), 0.0))
        added = (rows != self.target.size) & (rng.random(rows.shape) < probability)
        return np.unique(rows[added])

    def _flip_cluster(self, x: Array, p: Array, rng: np.random.Generator) -> int:
        """Flip the values of a cluster and return its size."""
        start, size = self.target.start, self.target.size
        values = x[start : start + size].copy()
        inside = np.zeros(size, dtype=bool)
        newest = rng.integers(size, size=1)
        inside[newest] = True
        while newest.size:
            found = self._grow(x, p, values, newest, rng)
            newest = found[~inside[found]]
            inside[newest] = True
        x[start + np.flatnonzero(inside)] = -values[inside]
        return int(inside.sum())

    def _update(self, x: Array, p: Array, sites: Indices, rng: np.random.Generator) -> None:
        """Propose and accept moves at sites that do not neighbour each other."""
        keywords = self.arguments.get_values(x, p, sites)
        intensity = self._get_intensity_of(keywords)
        values = x[self.target.start + sites]
        if self.sampler.kind == 'heat-bath':
            candidates = (
                np.unique(np.concatenate([values, -values]))
                if self.move.kind == 'flip'
                else np.asarray(self.move.values)
            )
            objectives = np.stack(
                [
                    self._get_objective_change(x, values, sites, np.full(values.shape, value), keywords)
                    for value in candidates
                ],
            )
            weights = np.exp(-self._get_scaled(objectives - objectives.min(axis=0), intensity))
            cumulative = np.cumsum(weights / weights.sum(axis=0), axis=0)
            chosen = (rng.random(values.size) > cumulative).sum(axis=0)
            x[self.target.start + sites] = candidates[np.minimum(chosen, candidates.size - 1)]
            return
        proposal = self._propose(values, rng)
        change = self._get_objective_change(x, values, sites, proposal, keywords)
        with np.errstate(over='ignore'):
            if self.sampler.kind == 'metropolis':
                probability = np.exp(-self._get_scaled(np.maximum(change, 0.0), intensity))
            else:
                probability = 1.0 / (1.0 + np.exp(self._get_scaled(change, intensity)))
        accepted = rng.random(values.size) < probability
        x[self.target.start + sites[accepted]] = proposal[accepted]

    @property
    def targets(self) -> tuple[_LatticeState, ...]:
        """Lattice state the move changes, as the one target of the step."""
        return (self.target,)

    def _apply(self, inputs: RunState | None) -> None:
        """Update the state vector of the state in place by one sweep of the lattice."""
        self.values_ = None
        state = self._get_state_of(inputs)
        x, p, rng = state.x, state.p, self._get_generator_of(state)
        self.time_ = state.t
        size = self.target.size
        if self.move.kind == 'cluster':
            flipped = 0
            while flipped < size:
                flipped += self._flip_cluster(x, p, rng)
            return
        if self.sampler.schedule in {'checkerboard', 'colored'}:
            for sites in self.classes:
                self._update(x, p, sites, rng)
            return
        for site in rng.permutation(size):
            self._update(x, p, np.asarray([site]), rng)
