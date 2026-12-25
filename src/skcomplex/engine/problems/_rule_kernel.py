"""Local rule compiled for a lattice, with its neighbour table and its evaluation."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numba
import numpy as np
import numpy.typing as npt
import scipy.sparse

from ...components.spaces import BaseSpace
from ...errors import SolverError, ValidationError
from ...types import Array, Indices
from ._base import BaseKernel
from ._run_state import RunState

LOOKUP_KINDS = {'table': 0, 'totalistic': 1, 'outer': 2}


@dataclass(frozen=True)
class _Arguments:
    """A record of the parameters and states a lattice law reads besides neighbours.

    They are given by name.

    Args:
        names:
            The keyword or symbol names.

        vectors:
            Whether every argument is read from the state vector rather than the parameter vector.

        starts:
            The index of the first component of every argument.

        sizes:
            The number of components of every argument, the number of sites for per-site values or 1 for shared ones.
    """

    names: tuple[str, ...] = ()
    vectors: tuple[bool, ...] = ()
    starts: tuple[int, ...] = ()
    sizes: tuple[int, ...] = ()

    def get_values(self, x: Array, p: Array, sites: Indices | None = None) -> dict[str, Array | float]:
        """Return the values of the arguments, per-site values restricted to some sites.

        Args:
            x:
                The state vector.

            p:
                The parameter vector.

            sites:
                The sites to keep, or `None` for all.

        Returns:
            values:
                The value of every argument by name.
        """
        found: dict[str, Array | float] = {}
        for name, is_state, start, size in zip(self.names, self.vectors, self.starts, self.sizes, strict=True):
            source = x if is_state else p
            if size == 1:
                found[name] = float(source[start])
                continue
            values = source[start : start + size]
            found[name] = values if sites is None else values[sites]
        return found


NO_ARGUMENTS = _Arguments()


@dataclass(frozen=True)
class _LatticeState:
    """A record of the place of a state of a lattice group in the state vector.

    Args:
        name:
            The dotted name of the state.

        start:
            The index of its first component.

        space:
            The lattice of the group, or the network whose nodes are its sites.

        part:
            The part of the space with one member each, `'sites'`, `'edges'`, or `'hyperedges'`.

        rows:
            The number of members on a part other than the sites, or `None` for one member per site.

        components:
            The number of components of the state of one member, such as the real components of a matrix.

        parameter:
            Whether the values lie in the parameter vector, as those of a parameter per member of an interaction, such
            as the potential of every state of a master equation.
    """

    name: str
    start: int
    space: BaseSpace
    part: str = 'sites'
    rows: int | None = None
    components: int = 1
    parameter: bool = False

    @functools.cached_property
    def shape(self) -> tuple[int, ...]:
        """Shape of the sites of the group.

        On a part other than the sites, it is the number of its members.
        """
        return self.space.shape_ if self.rows is None else (self.rows,)

    @functools.cached_property
    def size(self) -> int:
        """Number of sites of the group."""
        return int(np.prod(self.shape)) if self.rows is None else self.rows

    @functools.cached_property
    def sites(self) -> slice:
        """Slice of the group's components in the state vector, member after member."""
        return slice(self.start, self.start + self.size * self.components)


@dataclass(frozen=True)
class _Lookup:
    """A record of the lookup array of a table or totalistic rule.

    Args:
        kind:
            `'table'`, `'totalistic'`, or `'outer'`.

        base:
            The number of state values.

        values:
            The next value by pattern code, by sum, or by cell value and sum in row-major order.

        columns:
            The number of sums of an outer totalistic rule.
    """

    kind: str
    base: int
    values: Array
    columns: int = 1


@numba.njit(cache=True)
def _fused_lookup(
    values: Array,
    centers: Array,
    fill: float,
    table: Indices,
    kind: int,
    *,
    base: int,
    lookup: Array,
    columns: int,
) -> Array:
    """Return the next values of a lookup rule at every site in one compiled loop."""
    n_sites, n_offsets = table.shape
    following = np.empty(n_sites)
    for site in range(n_sites):
        code = 0
        total = 0.0
        for offset in range(n_offsets):
            neighbour = table[site, offset]
            value = values[neighbour] if neighbour < n_sites else fill
            code = code * base + int(value)
            total += value
        if kind == 0:
            following[site] = lookup[code]
        elif kind == 1:
            following[site] = lookup[int(total)]
        else:
            following[site] = lookup[int(centers[site]) * columns + int(total)]
    return following


class RuleKernel(BaseKernel):
    """A kernel of a local rule on a lattice, with the neighbours of every site.

    A local rule sets the next value of every site from the values of its neighbours, such as a cell of the Game of Life
    that lives with three live neighbours. The rule is a Python function or a lookup table, and it updates all sites at
    once, in a checkerboard pattern, or one by one, with random numbers when it draws. It runs the Game of Life, the
    spread of a forest fire, and the votes of neighbours on a grid.

    Read more in the user guide, under Extend the library.

    Args:
        owner:
            The path of the component that declares the rule.

        targets:
            The lattice states the rule updates.

        reads:
            The lattice states and parameters per member whose neighbourhoods the rule reads.

        table:
            The member index of every neighbour of every site, with the number of sites for the fill value.

        rule:
            The function rule, or `None` for a lookup rule.

        lookup:
            The lookup array of a table or totalistic rule, or `None` for a function rule.

        schedule:
            The update schedule.

        stochastic:
            Whether a function rule draws numbers, so that it receives a uniform number per site as `random`.

        arguments:
            The parameters a function rule receives by keyword.

        fused:
            Whether a synchronous lookup rule runs as one compiled loop.

        degrees:
            The number of real neighbours of every site, which a function rule receives as `degree`, or `None` for a
            memory translated by the values of a state.

        classes:
            The sites of every class of the colored or checkerboard schedule.

        translations:
            The site of `g h s` for every site `g`, group element `h`, and word `s` of a memory set translated by the
            value of the first read state, or `None` for the fixed table. With it, every step reads the table at the
            values of that state, and a value that names no site reads the fill value.

        name:
            The name of the rule that the equations of a system show, such as `life`.

    See Also:
        MonteCarloKernel: Accepts random moves of a lattice by the change they cause.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.spaces import LatticeSpace, Neighborhood
        >>> from skcomplex.systems import System
        >>> moore = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
        >>> life = {(0, 3): 1, (1, 2): 1, (1, 3): 1}
        >>> rule = Interaction('rule', roles={'target': 'cells'}, laws=lambda s: [DynamicLaw(target=s.target.alive,
        ...     update=life, update_params={'neighborhood': moore, 'rule': 'outer-totalistic'})])
        >>> cells = Element('cells', values={'alive': [0, 1, 0] * 3}, space=LatticeSpace((3, 3)))
        >>> system = System(elements=[cells], interactions=[rule])
        >>> kernel = system.prepare().simulate(horizon=0).problem.lattice[0]
        >>> kernel.schedule, kernel.fused
        ('synchronous', False)
    """

    values_: None

    def __init__(
        self,
        owner: str,
        targets: tuple[_LatticeState, ...],
        reads: tuple[_LatticeState, ...],
        table: Indices,
        rule: Callable[..., object] | None,
        *,
        lookup: _Lookup | None,
        schedule: str,
        stochastic: bool,
        arguments: _Arguments = NO_ARGUMENTS,
        fused: bool = False,
        degrees: Array | None = None,
        classes: tuple[Indices, ...] = (),
        translations: Indices | None = None,
        name: str = '',
    ) -> None:
        self.owner = owner
        self.targets = targets
        self.reads = reads
        self.table = table
        self.rule = rule
        self.lookup = lookup
        self.schedule = schedule
        self.stochastic = stochastic
        self.arguments = arguments
        self.fused = fused
        self.degrees = degrees
        self.classes = classes
        self.translations = translations
        self.name = name

    @property
    def space(self) -> BaseSpace:
        """Lattice or network of the rule."""
        return self.targets[0].space

    @functools.cached_property
    def reading(self) -> scipy.sparse.csr_matrix:
        """Sparse matrix whose entry `(i, j)` is 1 when site `i` reads site `j`."""
        size = self.table.shape[0]
        rows = np.repeat(np.arange(size), self.table.shape[1])
        columns = self.table.ravel()
        real = columns < size
        ones = np.ones(int(real.sum()))
        return scipy.sparse.csr_matrix((ones, (rows[real], columns[real])), shape=(size, size))

    def _get_table_of(self, x: Array, sites: Indices | None) -> Indices:
        """Return the neighbour table of some sites."""
        if self.translations is None:
            return self.table if sites is None else self.table[sites]
        size = self.translations.shape[0]
        rows = np.arange(size) if sites is None else sites
        values = np.rint(x[self.reads[0].sites][rows])
        named = (values >= 0) & (values < size)
        table = self.translations[rows, np.where(named, values, 0).astype(np.intp)]
        return np.where(named[:, None], table, size)

    def _gather(self, x: Array, p: Array, state: _LatticeState, table: Indices) -> list[Array]:
        """Return the values of a state or a parameter per member at every neighbour."""
        values = (p if state.parameter else x)[state.sites].reshape(-1, state.components)
        padded = np.vstack([values, np.full((1, state.components), self.space.fill)])[table]
        return [
            padded[:, column, 0] if state.components == 1 else padded[:, column] for column in range(table.shape[1])
        ]

    def _get_next(self, t: float, x: Array, p: Array, sites: Indices | None, rng: np.random.Generator) -> list[Array]:
        """Return the next values of the targets at some sites."""
        space = self.space
        table = self._get_table_of(x, sites)
        if self.lookup is not None:
            values = x[self.reads[0].sites]
            if self.fused and sites is None and self.translations is None:
                centers = x[self.targets[0].sites]
                lookup = self.lookup
                following = _fused_lookup(
                    np.ascontiguousarray(values),
                    np.ascontiguousarray(centers),
                    float(space.fill),
                    table,
                    LOOKUP_KINDS[lookup.kind],
                    base=lookup.base,
                    lookup=lookup.values,
                    columns=lookup.columns,
                )
                return [following]
            gathered = np.append(values, space.fill)[table].astype(np.intp)
            lookup = self.lookup
            if lookup.kind == 'table':
                codes = np.ravel_multi_index(tuple(gathered.T), (lookup.base,) * gathered.shape[1])
                return [lookup.values[codes]]
            totals = gathered.sum(axis=1)
            if lookup.kind == 'totalistic':
                return [lookup.values[totals]]
            centers = x[self.targets[0].sites].astype(np.intp)
            return [lookup.values[(centers if sites is None else centers[sites]) * lookup.columns + totals]]
        columns = [column for state in self.reads for column in self._gather(x, p, state, table)]
        keywords: dict[str, object] = {
            **self.arguments.get_values(x, p, sites),
            'time': t,
            'space': space,
            'degree': self.degrees if self.degrees is None or sites is None else self.degrees[sites],
            'random': rng.random(table.shape[0]) if self.stochastic else None,
        }
        if self.rule is None:
            error_msg = f'The local rule of {self.owner} has neither a function nor a lookup.'
            raise ValidationError(error_msg)
        result = self.rule(*columns, **keywords)
        several = len(self.targets) > 1
        results = list(result) if several and isinstance(result, Iterable) else [result]
        if len(results) != len(self.targets):
            error_msg = (
                f'The local rule of {self.owner} returned {len(results)} arrays for {len(self.targets)} targets.'
            )
            raise SolverError(error_msg)
        return [
            np.broadcast_to(
                np.asarray(item, dtype=float),
                (table.shape[0],) if state.components == 1 else (table.shape[0], state.components),
            )
            for state, item in zip(self.targets, results, strict=True)
        ]

    def _assign(self, x: Array, values: list[Array], sites: Indices | None) -> None:
        """Write the next values of the targets at some sites."""
        for state, value in zip(self.targets, values, strict=True):
            if sites is None:
                x[state.sites] = np.ravel(value)
            else:
                components = state.components
                indices = state.start + components * sites[:, None] + np.arange(components)
                x[indices.ravel()] = np.ravel(value)

    def _run_near(self, inputs: RunState, active: npt.NDArray[np.bool_]) -> None:
        """Update the state in place, synchronously, near the active sites."""
        x, p, rng = inputs.x, inputs.p, self._get_generator_of(inputs)
        readers = active | (self.reading @ active.astype(np.float64) > 0)
        sites = np.flatnonzero(readers)
        if sites.size:
            self._assign(x, self._get_next(inputs.t, x, p, sites, rng), sites)

    def _apply(self, inputs: RunState | None) -> None:
        """Update the state vector of the state in place by one application of the rule.

        The rule applies on its schedule.
        """
        self.values_ = None
        state = self._get_state_of(inputs)
        x, p, rng = state.x, state.p, self._get_generator_of(state)
        size = self.targets[0].size
        if self.schedule == 'synchronous':
            self._assign(x, self._get_next(state.t, x, p, None, rng), None)
            return
        if self.schedule in {'checkerboard', 'colored'}:
            for sites in self.classes:
                self._assign(x, self._get_next(state.t, x, p, sites, rng), sites)
            return
        order = rng.permutation(size) if self.schedule == 'random-sequential' else rng.integers(size, size=size)
        for site in order:
            sites = np.asarray([site])
            self._assign(x, self._get_next(state.t, x, p, sites, rng), sites)
