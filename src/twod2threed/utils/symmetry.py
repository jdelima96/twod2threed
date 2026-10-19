"""Symmetry analysis and primitive/conventional cell generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .conversion import load_pymatgen_structure


@dataclass(frozen=True)
class UnitCellResult:
    """Results from primitive and conventional cell generation."""

    input_path: Path
    input_cif: Path
    primitive_path: Path
    conventional_path: Path

    formula: str
    input_atoms: int

    space_group_symbol: str
    space_group_number: int

    primitive_atoms: int
    primitive_lattice: tuple[float, float, float]
    primitive_angles: tuple[float, float, float]

    conventional_atoms: int
    conventional_lattice: tuple[float, float, float]
    conventional_angles: tuple[float, float, float]


def generate_unit_cells(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    symprec: float = 1.0e-2,
    angle_tolerance: float = 5.0,
    frame: int | str = 0,
) -> UnitCellResult:
    """Generate primitive and conventional CIF cells.

    Parameters
    ----------
    input_path
        Path to an ASE-readable structure file.
    output_dir
        Directory where the generated CIF files will be written.
        If omitted, the files are written next to the input structure.
    symprec
        Symmetry tolerance in Angstrom.
    angle_tolerance
        Symmetry angle tolerance in degrees.
    frame
        Frame index for multi-structure input files.

    Returns
    -------
    UnitCellResult
        Information about the input structure and generated cells.
    """
    input_path = Path(input_path)

    if output_dir is None:
        output_dir = input_path.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    structure, input_cif = load_pymatgen_structure(
        input_path,
        output_dir=output_dir,
        frame=frame,
    )

    analyzer = SpacegroupAnalyzer(
        structure,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )

    primitive = analyzer.get_primitive_standard_structure()
    conventional = analyzer.get_conventional_standard_structure()

    primitive_path = output_dir / "primitive.cif"
    conventional_path = output_dir / "conventional.cif"

    primitive.to(filename=primitive_path)
    conventional.to(filename=conventional_path)

    return UnitCellResult(
        input_path=input_path,
        input_cif=input_cif,
        primitive_path=primitive_path,
        conventional_path=conventional_path,
        formula=structure.composition.reduced_formula,
        input_atoms=len(structure),
        space_group_symbol=analyzer.get_space_group_symbol(),
        space_group_number=analyzer.get_space_group_number(),
        primitive_atoms=len(primitive),
        primitive_lattice=_lattice_parameters(primitive),
        primitive_angles=_lattice_angles(primitive),
        conventional_atoms=len(conventional),
        conventional_lattice=_lattice_parameters(conventional),
        conventional_angles=_lattice_angles(conventional),
    )


def format_unit_cell_result(result: UnitCellResult) -> str:
    """Format a unit-cell generation result for terminal output."""

    return (
        "Structure analysis\n"
        "------------------\n"
        f"Input structure:       {result.input_path}\n"
        f"Input CIF:             {result.input_cif}\n"
        f"Formula:               {result.formula}\n"
        f"Input atoms:           {result.input_atoms}\n"
        f"Space group:           "
        f"{result.space_group_symbol} ({result.space_group_number})\n"
        "\n"
        "Primitive cell\n"
        "--------------\n"
        f"File:                  {result.primitive_path}\n"
        f"Atoms:                 {result.primitive_atoms}\n"
        f"Lattice parameters:    {_format_values(result.primitive_lattice)} (Å)\n"
        f"Angles:                {_format_values(result.primitive_angles)} (°)\n"
        "\n"
        "Conventional cell\n"
        "-----------------\n"
        f"File:                  {result.conventional_path}\n"
        f"Atoms:                 {result.conventional_atoms}\n"
        f"Lattice parameters:    "
        f"{_format_values(result.conventional_lattice)} (Å)\n"
        f"Angles:                {_format_values(result.conventional_angles)} (°)"
    )


def _lattice_parameters(
    structure: Structure,
) -> tuple[float, float, float]:
    """Return lattice parameters a, b, and c."""

    return tuple(float(value) for value in structure.lattice.abc)


def _lattice_angles(
    structure: Structure,
) -> tuple[float, float, float]:
    """Return lattice angles alpha, beta, and gamma."""

    return tuple(float(value) for value in structure.lattice.angles)


def _format_values(
    values: tuple[float, float, float],
) -> str:
    """Format three numerical values for terminal output."""

    return ", ".join(f"{value:.2f}" for value in values)