"""Structure equivalence testing using Pymatgen StructureMatcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .conversion import load_pymatgen_structure
from .symmetry import _format_values, _lattice_angles, _lattice_parameters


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
    space_group_symbol_1: str
    space_group_symbol_2: str
    space_group_number_1: int | None
    space_group_number_2: int | None
    lattice_1: tuple[float, float, float]
    lattice_2: tuple[float, float, float]
    angles_1: tuple[float, float, float]
    angles_2: tuple[float, float, float]
    symprec: float
    sym_angle_tol: float

def _load_structure(path: Path) -> Structure:
    """Load CIF directly or convert other formats before loading."""
    if not path.is_file():
        raise FileNotFoundError(f"Structure file not found: {path}")

    if path.suffix.lower() == ".cif":
        return Structure.from_file(str(path))

    structure, cif_path = load_pymatgen_structure(path)
    return structure

def _space_group(
    structure: Structure,
    symprec: float,
    angle_tolerance: float,
) -> tuple[str, int | None]:
    """Return the space-group symbol and number, or a placeholder on failure."""
    try:
        analyzer = SpacegroupAnalyzer(
            structure,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
        )
        return (
            analyzer.get_space_group_symbol(),
            analyzer.get_space_group_number(),
        )
    except Exception:
        return "undetermined", None


def _format_space_group(symbol: str, number: int | None) -> str:
    """Format a space-group symbol and number for terminal output."""
    return symbol if number is None else f"{symbol} ({number})"


def compare_structures(
    structure_1: str | Path,
    structure_2: str | Path,
    *,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    symprec: float = 1.0e-2,
    sym_angle_tol: float = 5.0,
) -> StructureMatchResult:
    """Compare two structures for structural equivalence.

    CIF files are loaded directly. Other supported formats are converted/
    loaded using ``load_pymatgen_structure`` before comparison.

    ``symprec`` and ``sym_angle_tol`` only control the space-group
    detection reported for each structure; they do not affect the match.
    """
    path_1 = Path(structure_1)
    path_2 = Path(structure_2)

    first = _load_structure(path_1)
    second = _load_structure(path_2)

    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)
    match = bool(matcher.fit(first, second))

    symbol_1, number_1 = _space_group(first, symprec, sym_angle_tol)
    symbol_2, number_2 = _space_group(second, symprec, sym_angle_tol)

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
        space_group_symbol_1=symbol_1,
        space_group_symbol_2=symbol_2,
        space_group_number_1=number_1,
        space_group_number_2=number_2,
        lattice_1=_lattice_parameters(first),
        lattice_2=_lattice_parameters(second),
        angles_1=_lattice_angles(first),
        angles_2=_lattice_angles(second),
        symprec=symprec,
        sym_angle_tol=sym_angle_tol,
    )


def format_match_result(result: StructureMatchResult) -> str:
    """Format a structure comparison result for terminal output."""
    status = "True" if result.match else "False"
    return (
        "Structure comparison\n"
        "--------------------\n"
        f"Structure 1:           {result.structure_1}\n"
        f"Formula:               {result.formula_1}\n"
        f"Atoms:                 {result.atoms_1}\n"
        f"Space group:           "
        f"{_format_space_group(result.space_group_symbol_1, result.space_group_number_1)}\n"
        f"Lattice parameters:    {_format_values(result.lattice_1)} (Å)\n"
        f"Angles:                {_format_values(result.angles_1)} (°)\n"
        "\n"
        f"Structure 2:           {result.structure_2}\n"
        f"Formula:               {result.formula_2}\n"
        f"Atoms:                 {result.atoms_2}\n"
        f"Space group:           "
        f"{_format_space_group(result.space_group_symbol_2, result.space_group_number_2)}\n"
        f"Lattice parameters:    {_format_values(result.lattice_2)} (Å)\n"
        f"Angles:                {_format_values(result.angles_2)} (°)\n"
        "\n"
        "Tolerances\n"
        "----------\n"
        f"ltol:                  {result.ltol}\n"
        f"stol:                  {result.stol} Å\n"
        f"angle_tol:             {result.angle_tol}°\n"
        f"symprec:               {result.symprec} Å (space group)\n"
        f"sym_angle_tol:         {result.sym_angle_tol}° (space group)\n"
        "\n"
        "-----------\n"
        f"Match: {status}"
    )
