"""Substitution system of one patch."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from shared.general.rewriting import _patch
from shared.general.rewriting._base_structure import BaseStructure
from shared.general.rewriting._errors import RewritingError
from shared.general.rewriting._patch_structure import PatchStructure
from shared.general.rewriting._substitution import SubstitutionLaw
from shared.general.rewriting._word_kernel import IDENTIFIER, _Parameters
from shared.general.rewriting.types import Placement
from skcomplex.core.engine.problems import BaseKernel, RunState


class PatchKernel(BaseKernel):
    """A kernel of the substitution system of one patch.

    It is compiled to batched products of affine matrices.

    Unlike `WordKernel`, which rewrites a string, it replaces placed tiles by placed pieces. Choose it when the
    structure is a tiling.

    It appears in many fields. It grows the Cantor set and the Sierpinski triangle of mathematics and the
    substitution tilings of quasicrystals.

    Args:
        path:
            The path of the patch.

        patch:
            The patch element.

        substitutions:
            The substitutions that target it.

        parameters:
            The parameter symbols of the system.

    Attributes:
        values_:
            The current tiles, set by `prepare` and rewritten by `apply`.

        names_:
            The names of the prototiles, whose positions are their codes.

        counted_:
            The prototiles whose counts are states, in the order of the states.
    """

    values_: PatchStructure

    def __init__(
        self,
        path: str,
        patch: _patch.PatchElement,
        substitutions: Sequence[SubstitutionLaw],
        parameters: _Parameters,
    ) -> None:
        self.path = path
        self.patch = patch
        self.substitutions = substitutions
        self.parameters = parameters

    def _compile(self) -> None:
        """Compile the prototiles, the tiles, and the substitutions.

        Every name is checked to be a prototile.

        Raises:
            RewritingError:
                The patch has no prototiles, a name is not a prototile, or a prototile has two substitutions.
        """
        path, patch, substitutions = self.path, self.patch, self.substitutions
        self.max_size_ = int(patch.max_size)
        self.prototiles_ = tuple((patch.prototiles or {}).items())
        if not self.prototiles_:
            error_msg = f'Patch {path!r} has no prototiles. Give at least one.'
            raise RewritingError(error_msg)
        self.names_ = tuple(name for name, _ in self.prototiles_)
        self.counted_ = tuple(name for name in dict.fromkeys(self.names_) if IDENTIFIER.match(name))
        tiles = patch.tiles if patch.tiles is not None else [(self.names_[0], None)]
        self.codes_ = np.array([self._get_code(name, 'the tiles') for name, _ in tiles], dtype=np.int64)
        self.placements_ = [placement for _, placement in tiles]
        self.pieces_: dict[int, list[tuple[int, Placement]]] = {}
        for substitution in substitutions:
            where = f'The substitution of {substitution.prototile!r}'
            code = self._get_code(substitution.prototile, where)
            if code in self.pieces_:
                error_msg = f'Patch {path!r} has two substitutions of {substitution.prototile!r}. Keep one.'
                raise RewritingError(error_msg)
            self.pieces_[code] = [(self._get_code(name, where), placement) for name, placement in substitution.pieces]

    def _get_code(self, name: str, where: str) -> int:
        """Return the code of a prototile by name."""
        if name not in self.names_:
            error_msg = (
                f'{where} of patch {self.path!r} names the prototile {name!r}, which is not one of {self.names_}.'
            )
            raise RewritingError(error_msg)
        return self.names_.index(name)

    def _get_values(self, values: npt.NDArray[np.float64]) -> dict[Expression, float]:
        """Return the parameter values by symbol."""
        return dict(zip(self.parameters.symbols, values.tolist(), strict=True))

    def _prepare(self, context: object) -> None:
        """Compile and check the structure, and start it at generation 0 as `values_`.

        Args:
            context:
                The initial parameter values of the run.
        """
        if not isinstance(context, np.ndarray):
            error_msg = f'Patch {self.path!r} starts from the initial parameter values of a run, but got {context!r}.'
            raise RewritingError(error_msg)
        self._compile()
        self.values_ = self._get_initial(context)

    def _apply(self, inputs: RunState | None) -> None:
        """Rewrite the current structure once, in parallel.

        The rewrite reads the parameters of the state.
        """
        if inputs is None:
            error_msg = f'Patch {self.path!r} rewrites at a state, but got none.'
            raise RewritingError(error_msg)
        self.values_ = self._rewrite(self.values_, inputs.p)

    def _get_initial(self, values: npt.NDArray[np.float64]) -> PatchStructure:
        """Return the patch at generation 0.

        Args:
            values:
                The parameter values.

        Returns:
            patch:
                The initial tiles.
        """
        by_symbol = self._get_values(values)
        matrices = [
            np.eye(3) if item is None else PatchStructure._get_matrix_at(item, by_symbol) for item in self.placements_
        ]
        return PatchStructure(
            self.prototiles_,
            BaseStructure._get_frozen(self.codes_, np.int64),
            BaseStructure._get_frozen(np.reshape(matrices, (-1, 3, 3)), np.float64),
            0,
        )

    def get_counts(self, patch: PatchStructure) -> list[float]:
        """Return the count of every prototile and the number of tiles.

        Args:
            patch:
                The patch.

        Returns:
            counts:
                The counts, in the order of the states.
        """
        return [float(patch.count(name)) for name in self.counted_] + [float(patch.parts)]

    def _rewrite(
        self,
        patch: PatchStructure,
        values: npt.NDArray[np.float64],
    ) -> PatchStructure:
        """Return the patch of the next generation.

        Every tile is replaced by its pieces in parallel.

        Args:
            patch:
                The patch.

            values:
                The parameter values.

        Returns:
            patch:
                The next patch.

        Raises:
            RewritingError:
                The next patch would exceed the maximum size.
        """
        by_symbol = self._get_values(values)
        codes, matrices = patch.codes, patch.matrices
        children = np.ones(len(self.prototiles_), dtype=np.int64)
        for code, pieces in self.pieces_.items():
            children[code] = len(pieces)
        lengths = children[codes]
        size = int(lengths.sum())
        if size > self.max_size_:
            error_msg = (
                f'Patch {self.path!r} would reach {size} tiles at generation {patch.generation + 1}, above its maximum '
                f'size {self.max_size_}. Raise max_size or run fewer generations.'
            )
            raise RewritingError(error_msg)
        offsets = np.cumsum(lengths) - lengths
        new_codes = np.empty(size, dtype=np.int64)
        new_matrices = np.empty((size, 3, 3))
        kept = np.flatnonzero(~np.isin(codes, list(self.pieces_)))
        new_codes[offsets[kept]] = codes[kept]
        new_matrices[offsets[kept]] = matrices[kept]
        for code, pieces in self.pieces_.items():
            rows = np.flatnonzero(codes == code)
            if not len(rows):
                continue
            maps = np.stack([PatchStructure._get_matrix_at(placement, by_symbol) for _, placement in pieces])
            places = offsets[rows][:, None] + np.arange(len(pieces))
            new_matrices[places] = np.einsum('tij,pjk->tpik', matrices[rows], maps)
            new_codes[places] = [piece for piece, _ in pieces]
        return PatchStructure(
            self.prototiles_,
            BaseStructure._get_frozen(new_codes, np.int64),
            BaseStructure._get_frozen(new_matrices, np.float64),
            patch.generation + 1,
        )
