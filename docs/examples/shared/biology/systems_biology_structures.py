"""The protein structures that the folding scripts of systems biology share.

They cover the structure of a chain, its reading and writing in the standard formats, and its backbone geometry.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import gzip
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

import numpy as np
import numpy.typing as npt

from skcomplex.core.base import BaseConfig
from skcomplex.core.errors import ValidationError
from skcomplex.core.extras import load_extra
from skcomplex.core.types import Array

VECTOR_WARNING = "'where' used without 'out'"


VECTOR_MODULE = r'Bio\.PDB\.vectors'


COORDINATE_DIMENSIONS = 3


@dataclass(frozen=True)
class Structure:
    """A molecular structure, every system of an ensemble with the same atoms.

    Args:
        coordinates:
            The positions in ångström, systems by atoms by 3.

        atom_names:
            The name of every atom.

        residue_names:
            The name of the residue of every atom.

        residue_numbers:
            The number of the residue of every atom in its chain.

        chain_names:
            The name of the chain of every atom.

    Raises:
        ValidationError:
            The coordinates are not systems by atoms by 3, or the names do not hold one entry per atom.
    """

    coordinates: Array
    atom_names: tuple[str, ...]
    residue_names: tuple[str, ...]
    residue_numbers: tuple[int, ...]
    chain_names: tuple[str, ...]

    def _check(self) -> None:
        """Raise an error for invalid coordinates or names.

        They are invalid when the coordinates have another shape, or the names do not hold one entry per atom.

        Raises:
            ValidationError:
                The coordinates are not systems by atoms by 3, or the names do not hold one entry per atom.
        """
        shape = np.shape(self.coordinates)
        if len(shape) != COORDINATE_DIMENSIONS or shape[-1] != COORDINATE_DIMENSIONS:
            error_msg = f'The coordinates of a structure are systems by atoms by 3, not the shape {shape}.'
            raise ValidationError(error_msg)
        lengths = {len(self.atom_names), len(self.residue_names), len(self.residue_numbers), len(self.chain_names)}
        if lengths != {shape[1]}:
            error_msg = f'The names of a structure hold one entry for each of {shape[1]} atoms, not {sorted(lengths)}.'
            raise ValidationError(error_msg)

    @property
    def residues(self) -> tuple[tuple[str, int, str], ...]:
        """Chain, number, and name of every residue, in the order of the atoms."""
        found = zip(self.chain_names, self.residue_numbers, self.residue_names, strict=True)
        return tuple(dict.fromkeys(found))

    @property
    def effective_atoms(self) -> Array:
        """Mean atom of every residue, systems by residues by 3."""
        keys = list(zip(self.chain_names, self.residue_numbers, self.residue_names, strict=True))
        order = {key: index for index, key in enumerate(dict.fromkeys(keys))}
        members = np.array([order[key] for key in keys])
        return np.stack([self.coordinates[:, members == index].mean(axis=1) for index in range(len(order))], axis=1)


STRUCTURE_SYSTEMS = 'fuzzy_oil_drop or early_stage_folding_intermediate'


POLYMER = ' '


FULL_NAME = 4


class InternalCoordinatesProtocol(Protocol):
    """Internal coordinates of a residue in Biopython.

    The extra `biology-structures` holds Biopython.
    """

    def get_angle(self, name: str) -> float | None:
        """Return the angle of a name in degrees, or `None` when the residue has none.

        Args:
            name:
                The name of the angle.

        Returns:
            angle:
                The angle in degrees, or `None`.
        """

    def set_angle(self, name: str, value: float) -> None:
        """Write the angle of a name in degrees.

        Args:
            name:
                The name of the angle.

            value:
                The angle.
        """


class ResidueProtocol(Protocol):
    """Residue of a chain in Biopython.

    The extra `biology-structures` holds Biopython.
    """

    internal_coord: InternalCoordinatesProtocol


class AtomProtocol(Protocol):
    """Atom of a chain in Biopython.

    The extra `biology-structures` holds Biopython.
    """

    coord: npt.NDArray[np.floating]


class ChainProtocol(Protocol):
    """Chain of a structure in Biopython.

    The extra `biology-structures` holds Biopython. Its `atom_to_internal_coordinates` reads the internal coordinates of
    the positions of the atoms, and its `internal_to_atom_coordinates` writes the positions of the atoms from them.
    """

    atom_to_internal_coordinates: Callable[[], None]
    internal_to_atom_coordinates: Callable[[], None]

    def get_residues(self) -> Iterator[ResidueProtocol]:
        """Return the residues of the chain."""

    def get_atoms(self) -> Iterator[AtomProtocol]:
        """Return the atoms of the chain."""


class BiopythonStructureProtocol(Protocol):
    """Structure in Biopython.

    The extra `biology-structures` holds Biopython.
    """

    def get_chains(self) -> Iterator[ChainProtocol]:
        """Return the chains of the systems of the structure."""


def read_biopython_structure(
    structure: Structure,
    systems: tuple[int, ...] | None = None,
) -> BiopythonStructureProtocol:
    """Return a structure as an object of Biopython.

    Args:
        structure:
            The structure.

        systems:
            The indices of the systems to keep, or `None` for every system.

    Returns:
        object:
            The `Bio.PDB.Structure` of the atoms in their order.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.
    """
    pdb = load_extra('Bio.PDB', 'biology-structures', f'The system {STRUCTURE_SYSTEMS}')
    builder = pdb.StructureBuilder.StructureBuilder()
    builder.init_structure('structure')
    chosen = range(len(structure.coordinates)) if systems is None else systems
    for serial, index in enumerate(chosen):
        builder.init_model(serial, serial + 1)
        chain, number = None, None
        builder.init_seg(' ')
        for atom, (name, residue, position, owner) in enumerate(
            zip(
                structure.atom_names,
                structure.residue_names,
                structure.residue_numbers,
                structure.chain_names,
                strict=True,
            ),
        ):
            if owner != chain:
                chain, number = owner, None
                builder.init_chain(owner)
            if position != number:
                number = position
                builder.init_residue(residue, POLYMER, position, POLYMER)
            builder.init_atom(
                name,
                structure.coordinates[index, atom].astype(np.float32),
                0.0,
                1.0,
                POLYMER,
                name if len(name) == FULL_NAME else f' {name:<3}',
                atom + 1,
                name[0],
            )
    return builder.get_structure()


class BackboneGeometry(BaseConfig[None, Array]):
    """Chain of a structure rebuilt from the angles `phi` and `psi` of its backbone.

    All other geometry of the chain is kept.

    The angles of a chain of `n` residues are one array of `2 (n - 1)` values in degrees: `phi` of the residues from the
    second to the last, then `psi` of the residues from the first to the one before the last. The bond lengths, the
    bond angles, `omega`, and the side chains stay as they are in the system. Biopython warns on every rebuild that
    NumPy reads `where` without `out`, and the class filters this one warning.

    Args:
        structure:
            The structure, of one chain.

        system:
            The index of the system that gives the geometry.

    Attributes:
        angles_:
            The angles of the system, in degrees.

        positions_:
            The positions of the atoms after the last run, atoms by 3.

    Raises:
        ValidationError:
            The structure holds more than one chain, or the angles have another length.
    """

    def __init__(self, structure: Structure, system: int = 0) -> None:
        self.structure = structure
        self.system = system

    def _rebuild(self) -> None:
        """Rebuild the atoms from the internal coordinates.

        The rebuild filters the one warning of Biopython's vectors.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=VECTOR_WARNING, category=UserWarning, module=VECTOR_MODULE)
            self._chain.internal_to_atom_coordinates()

    def _prepare(self, context: None = None) -> None:
        """Read the internal coordinates of the chain, and set the angles of the system.

        It first raises an error for a structure of more than one chain.
        """
        chains = set(self.structure.chain_names)
        if len(chains) != 1:
            error_msg = f'A backbone is rebuilt for one chain, but the structure holds the chains {sorted(chains)}.'
            raise ValidationError(error_msg)
        self._chain = next(read_biopython_structure(self.structure, (self.system,)).get_chains())
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=VECTOR_WARNING, category=UserWarning, module=VECTOR_MODULE)
            self._chain.atom_to_internal_coordinates()
        self._residues = [residue.internal_coord for residue in self._chain.get_residues()]
        phi = [residue.get_angle('phi') for residue in self._residues[1:]]
        psi = [residue.get_angle('psi') for residue in self._residues[:-1]]
        self.angles_ = np.array(phi + psi, dtype=float)

    def _apply(self, inputs: Array | None) -> None:
        """Write the angles into the chain, and set the positions of the rebuilt atoms."""
        angles = self.angles_ if inputs is None else np.asarray(inputs, dtype=float)
        if angles.shape != self.angles_.shape:
            error_msg = f'A backbone reads {self.angles_.size} angles, phi then psi, not the shape {angles.shape}.'
            raise ValidationError(error_msg)
        split = len(self._residues) - 1
        for residue, angle in zip(self._residues[1:], angles[:split], strict=True):
            residue.set_angle('phi', float(angle))
        for residue, angle in zip(self._residues[:-1], angles[split:], strict=True):
            residue.set_angle('psi', float(angle))
        self._rebuild()
        self.positions_ = np.array([atom.coord for atom in self._chain.get_atoms()], dtype=float)

    def read_effective_atoms(self) -> Array:
        """Return the mean atom of every residue of the last run.

        Returns:
            positions:
                Residues by 3.
        """
        names = self.structure
        return Structure(
            self.positions_[None],
            names.atom_names,
            names.residue_names,
            names.residue_numbers,
            names.chain_names,
        ).effective_atoms[0]


BUNDLED = ('1L2Y', '1UBQ', '5PTI')


NM_TO_ANGSTROM = 10.0


SUFFIX_PDB = '.pdb'


SUFFIXES_MMCIF = ('.cif', '.mmcif')


def _read_systems(handle: TextIO | str, *, is_pdb: bool) -> Structure:
    """Return the polymer atoms of a file read by Biopython's parser.

    It keeps the most occupied of alternate locations.
    """
    pdb = load_extra('Bio.PDB', 'biology-structures', f'The system {STRUCTURE_SYSTEMS}')
    parser = pdb.PDBParser(QUIET=True) if is_pdb else pdb.MMCIFParser(QUIET=True)
    structure = parser.get_structure('structure', handle)
    coordinates, atoms = [], []
    for system in structure:
        selected = [
            (atom, residue, chain)
            for chain in system
            for residue in chain
            if residue.id[0] == POLYMER
            for atom in residue
        ]
        coordinates.append([atom.coord for atom, _, _ in selected])
        atoms = selected
    read = Structure(
        np.asarray(coordinates, dtype=float),
        tuple(atom.get_name() for atom, _, _ in atoms),
        tuple(residue.get_resname() for _, residue, _ in atoms),
        tuple(int(residue.id[1]) for _, residue, _ in atoms),
        tuple(str(chain.id) for _, _, chain in atoms),
    )
    read._check()
    return read


def read_structure(source: str | Path) -> Structure:
    """Return the polymer atoms of every system of a structure.

    The structure is a bundled entry, or a PDB or an mmCIF file.

    Args:
        source:
            The name of a bundled entry, `'1L2Y'`, `'1UBQ'`, or `'5PTI'`, or the path of a `.pdb`, `.cif`, or `.mmcif`
            file.

    Returns:
        structure:
            The structure.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.

        ValidationError:
            The source is no bundled entry and no file of a known format.
    """
    if source in BUNDLED:
        with gzip.open(str(Path(__file__).parent / 'systems_biology_data' / f'{source}.cif.gz'), 'rt') as handle:
            return _read_systems(handle, is_pdb=False)
    path = Path(source)
    if path.suffix == SUFFIX_PDB or path.suffix in SUFFIXES_MMCIF:
        return _read_systems(str(path), is_pdb=path.suffix == SUFFIX_PDB)
    error_msg = f'{source!r} is no bundled entry, {", ".join(BUNDLED)}, and no {SUFFIX_PDB} or .cif file.'
    raise ValidationError(error_msg)


def write_structure(structure: Structure, path: str | Path) -> None:
    """Write every system of a structure to a `.pdb`, `.cif`, or `.mmcif` file.

    Args:
        structure:
            The structure.

        path:
            The path of the file, whose suffix gives the format.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.

        ValidationError:
            The suffix of the path names no known format.
    """
    target = Path(path)
    pdb = load_extra('Bio.PDB', 'biology-structures', f'The system {STRUCTURE_SYSTEMS}')
    if target.suffix != SUFFIX_PDB and target.suffix not in SUFFIXES_MMCIF:
        error_msg = f'The structure file {target} has no suffix of a known format, {SUFFIX_PDB} or .cif.'
        raise ValidationError(error_msg)
    writer = pdb.PDBIO() if target.suffix == SUFFIX_PDB else pdb.MMCIFIO()
    writer.set_structure(read_biopython_structure(structure))
    writer.save(str(target))


def read_trajectory(path: str | Path, topology: str | Path) -> Structure:
    """Return the frames of a molecular dynamics trajectory as the systems of a structure.

    It reads them through MDTraj.

    Args:
        path:
            The path of a DCD, XTC, TRR, NetCDF, or HDF5 trajectory.

        topology:
            The path of a file that gives the atoms, such as a PDB file.

    Returns:
        structure:
            The structure, with one system per frame, in ångström.

    Raises:
        MissingExtraError:
            The extra `biology-structures` is not installed.
    """
    trajectory = load_extra('mdtraj', 'biology-structures', f'The system {STRUCTURE_SYSTEMS}').load(
        str(path),
        top=str(topology),
    )
    atoms = list(trajectory.topology.atoms)
    read = Structure(
        np.asarray(trajectory.xyz, dtype=float) * NM_TO_ANGSTROM,
        tuple(atom.name for atom in atoms),
        tuple(atom.residue.name for atom in atoms),
        tuple(int(atom.residue.resSeq) for atom in atoms),
        tuple(str(atom.residue.chain.chain_id or atom.residue.chain.index) for atom in atoms),
    )
    read._check()
    return read
