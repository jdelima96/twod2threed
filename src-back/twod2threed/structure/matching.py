"""Structure equivalence testing using Pymatgen StructureMatcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure


@dataclass(frozen=True)
class StructureMatchResult:
    """Result of a structure equivalence comparison."""

    structure_1: Path
    structure_2: Path
    formula_1: str
    formula_2: str
    atoms_1: int
    atoms_2: int
    match: bool
    ltol: float
    stol: float
    angle_tol: float


def compare_structures(
    structure_1: str | Path,
    structure_2: str | Path,
    *,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
) -> StructureMatchResult:
    """Compare two CIF structures for structural equivalence.

    The comparison is performed using Pymatgen's StructureMatcher,
    allowing differences in unit-cell representation, atom ordering,
    origin choice, and compatible supercell representations.

    Parameters
    ----------
    structure_1
        Path to the first CIF structure.
    structure_2
        Path to the second CIF structure.
    ltol
        Relative lattice-length tolerance.
    stol
        Site tolerance in Angstrom.
    angle_tol
        Lattice-angle tolerance in degrees.

    Returns
    -------
    StructureMatchResult
        Result containing the structural metadata and match status.

    Raises
    ------
    FileNotFoundError
        If either structure file does not exist.
    ValueError
        If either input is not a CIF file.
    """
    structure_1 = Path(structure_1)
    structure_2 = Path(structure_2)

    _validate_cif(structure_1, "Structure 1")
    _validate_cif(structure_2, "Structure 2")

    first = Structure.from_file(structure_1)
    second = Structure.from_file(structure_2)

    matcher = StructureMatcher(
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
    )

    match = matcher.fit(first, second)

    return StructureMatchResult(
        structure_1=structure_1,
        structure_2=structure_2,
        formula_1=first.composition.reduced_formula,
        formula_2=second.composition.reduced_formula,
        atoms_1=len(first),
        atoms_2=len(second),
        match=bool(match),
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
    )


def format_match_result(result: StructureMatchResult) -> str:
    """Format a structure comparison result for terminal output."""

    status = "True" if result.match else "False"

    return (
        "Structure comparison\n"
        "--------------------\n"
        f"Structure 1: {result.structure_1}\n"
        f"Structure 2: {result.structure_2}\n"
        f"Formula 1:   {result.formula_1}\n"
        f"Formula 2:   {result.formula_2}\n"
        f"Atoms 1:     {result.atoms_1}\n"
        f"Atoms 2:     {result.atoms_2}\n"
        "\n"
        "Tolerances\n"
        "----------\n"
        f"ltol:        {result.ltol}\n"
        f"stol:        {result.stol} Å\n"
        f"angle_tol:   {result.angle_tol}°\n"
        "\n"
        f"Match: {status}"
    )


def _validate_cif(path: Path, label: str) -> None:
    """Validate a CIF input path."""

    if not path.is_file():
        raise FileNotFoundError(
            f"{label} file not found: {path}"
        )

    if path.suffix.lower() != ".cif":
        raise ValueError(
            f"{label} must be a CIF file: {path}"
        )