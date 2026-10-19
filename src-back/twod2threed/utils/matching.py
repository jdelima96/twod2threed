"""Structure equivalence testing using Pymatgen StructureMatcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from .conversion import load_pymatgen_structure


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


# def _load_structure(path: Path) -> Structure:
#     """Load CIF directly or use the conversion helper for other formats."""
#     if not path.is_file():
#         raise FileNotFoundError(f"Structure file not found: {path}")

#     if path.suffix.lower() == ".cif":
#         return Structure.from_file(str(path))

#     structure = load_pymatgen_structure(path)
#     if not isinstance(structure, Structure):
#         raise TypeError(
#             "load_pymatgen_structure() must return a pymatgen Structure; "
#             f"received {type(structure).__name__} for {path}."
#         )
#     return structure


def _load_structure(path: Path) -> Structure:
    """Load CIF directly or convert other formats before loading."""
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")

    if path.suffix.lower() == ".cif":
        return Structure.from_file(str(path))

    structure, cif_path = load_pymatgen_structure(path)
    return structure

def compare_structures(
    structure_1: str | Path,
    structure_2: str | Path,
    *,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
) -> StructureMatchResult:
    """Compare two structures for structural equivalence.

    CIF files are loaded directly. Other supported formats are converted/
    loaded using ``load_pymatgen_structure`` before comparison.
    """
    path_1 = Path(structure_1)
    path_2 = Path(structure_2)

    first = _load_structure(path_1)
    second = _load_structure(path_2)

    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)
    match = bool(matcher.fit(first, second))

    return StructureMatchResult(
        structure_1=path_1,
        structure_2=path_2,
        formula_1=first.composition.reduced_formula,
        formula_2=second.composition.reduced_formula,
        atoms_1=len(first),
        atoms_2=len(second),
        match=match,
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
