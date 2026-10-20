"""Structure equivalence testing using Pymatgen StructureMatcher."""

from __future__ import annotations

import os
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

MP_FIELDS = ["material_id", "formula_pretty", "structure", "energy_above_hull"]
MP_FILTERS = ("formula", "chemsys")


@dataclass(frozen=True)
class MPMatchResult:
    """Result of a comparison against the Materials Project database."""

    structure_1: Path
    formula_1: str
    atoms_1: int
    space_group_symbol_1: str
    space_group_number_1: int | None
    lattice_1: tuple[float, float, float]
    angles_1: tuple[float, float, float]
    match: bool
    query: str
    candidates: int
    checked: int
    material_id: str | None
    matched_formula: str | None
    matched_atoms: int | None
    matched_space_group_symbol: str | None
    matched_space_group_number: int | None
    matched_lattice: tuple[float, float, float] | None
    matched_angles: tuple[float, float, float] | None
    matched_energy_above_hull: float | None
    ltol: float
    stol: float
    angle_tol: float
    symprec: float
    sym_angle_tol: float
    downloaded_path: Path | None = None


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

def _cell_type(
    structure: Structure,
    symprec: float,
    angle_tolerance: float,
) -> str:
    """Classify a cell as 'primitive', 'conventional' or 'supercell'.

    Returns 'unknown' if the symmetry analysis fails.
    """
    try:
        analyzer = SpacegroupAnalyzer(
            structure,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
        )
        n_atoms = len(structure)
        if n_atoms == len(analyzer.find_primitive()):
            return "primitive"
        if n_atoms == len(analyzer.get_conventional_standard_structure()):
            return "conventional"
    except Exception:
        return "unknown"
    return "supercell"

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


def _fetch_mp_candidates(
    query_key: str,
    query_value: str,
    api_key: str | None,
) -> list:
    """Query the Materials Project and return candidates sorted by stability.

    Candidates are sorted by energy above hull (most stable first) so that
    the ground-state polymorph is tested before metastable ones.
    """
    api_key = api_key or os.environ.get("MP_API_KEY")
    if not api_key:
        raise ValueError(
            "A Materials Project API key is required: pass --api-key or "
            "set the MP_API_KEY environment variable."
        )

    try:
        from mp_api.client import MPRester
    except ImportError as exc:
        raise ImportError(
            "Comparing against the Materials Project requires the 'mp-api' "
            "package: pip install mp-api"
        ) from exc

    with MPRester(api_key) as mpr:
        docs = mpr.materials.summary.search(
            **{query_key: query_value},
            fields=MP_FIELDS,
        )

    return sorted(
        docs,
        key=lambda doc: (
            doc.energy_above_hull is None,
            doc.energy_above_hull if doc.energy_above_hull is not None else 0.0,
        ),
    )


def compare_with_materials_project(
    structure_1: str | Path,
    *,
    api_key: str | None = None,
    mp_filter: str = "formula",
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    symprec: float = 1.0e-2,
    sym_angle_tol: float = 5.0,
    download_dir: str | Path | None = ".",
) -> MPMatchResult:
    """Compare a structure against the Materials Project database.

    The database is queried for entries with the same reduced formula
    (``mp_filter="formula"``) or the same chemical system
    (``mp_filter="chemsys"``). The entries are compared one by one, from the
    most stable to the least stable, and the search stops at the first match.

    The API key is taken from ``api_key`` or, if omitted, from the
    ``MP_API_KEY`` environment variable.

    When a match is found, the matching Materials Project structure is
    written to ``<download_dir>/<material_id>.cif``. Pass
    ``download_dir=None`` to skip the download.
    """
    if mp_filter not in MP_FILTERS:
        raise ValueError(
            f"Unknown mp_filter {mp_filter!r}; choose from {MP_FILTERS}."
        )

    path_1 = Path(structure_1)
    first = _load_structure(path_1)

    if mp_filter == "formula":
        query_value = first.composition.reduced_formula
    else:
        query_value = first.composition.chemical_system

    candidates = _fetch_mp_candidates(mp_filter, query_value, api_key)

    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)

    checked = 0
    matched = None
    for candidate in candidates:
        checked += 1
        if matcher.fit(first, candidate.structure):
            matched = candidate
            break

    symbol_1, number_1 = _space_group(first, symprec, sym_angle_tol)

    downloaded_path = None
    if matched is not None and download_dir is not None:
        download_dir = Path(download_dir)
        download_dir.mkdir(parents=True, exist_ok=True)
        cell_type = _cell_type(matched.structure, symprec, sym_angle_tol)
        downloaded_path = (
            download_dir
            / f"{matched.formula_pretty}_{matched.material_id}_{cell_type}.cif"
        )
        matched.structure.to(filename=str(downloaded_path))

    matched_info: dict = {
        "material_id": None,
        "matched_formula": None,
        "matched_atoms": None,
        "matched_space_group_symbol": None,
        "matched_space_group_number": None,
        "matched_lattice": None,
        "matched_angles": None,
        "matched_energy_above_hull": None,
    }
    if matched is not None:
        symbol_2, number_2 = _space_group(matched.structure, symprec, sym_angle_tol)
        matched_info = {
            "material_id": str(matched.material_id),
            "matched_formula": matched.structure.composition.reduced_formula,
            "matched_atoms": len(matched.structure),
            "matched_space_group_symbol": symbol_2,
            "matched_space_group_number": number_2,
            "matched_lattice": _lattice_parameters(matched.structure),
            "matched_angles": _lattice_angles(matched.structure),
            "matched_energy_above_hull": matched.energy_above_hull,
        }

    return MPMatchResult(
        structure_1=path_1,
        formula_1=first.composition.reduced_formula,
        atoms_1=len(first),
        space_group_symbol_1=symbol_1,
        space_group_number_1=number_1,
        lattice_1=_lattice_parameters(first),
        angles_1=_lattice_angles(first),
        match=matched is not None,
        query=f"{mp_filter} = {query_value}",
        candidates=len(candidates),
        checked=checked,
        ltol=ltol,
        stol=stol,
        angle_tol=angle_tol,
        symprec=symprec,
        sym_angle_tol=sym_angle_tol,
        downloaded_path=downloaded_path,
        **matched_info,
    )


def _format_structure_block(
    label: str,
    source: object,
    formula: str,
    atoms: int,
    space_group: str,
    lattice: tuple[float, float, float],
    angles: tuple[float, float, float],
) -> str:
    """Format the description of one structure for terminal output."""
    return (
        f"{label:<23}{source}\n"
        f"Formula:               {formula}\n"
        f"Atoms:                 {atoms}\n"
        f"Space group:           {space_group}\n"
        f"Lattice parameters:    {_format_values(lattice)} (Å)\n"
        f"Angles:                {_format_values(angles)} (°)\n"
    )


def _format_tolerances(
    ltol: float,
    stol: float,
    angle_tol: float,
    symprec: float,
    sym_angle_tol: float,
) -> str:
    """Format the tolerance block for terminal output."""
    return (
        "Tolerances\n"
        "----------\n"
        f"ltol:                  {ltol}\n"
        f"stol:                  {stol} Å\n"
        f"angle_tol:             {angle_tol}°\n"
        f"symprec:               {symprec} Å (space group)\n"
        f"sym_angle_tol:         {sym_angle_tol}° (space group)\n"
    )


def format_match_result(result: StructureMatchResult) -> str:
    """Format a structure comparison result for terminal output."""
    status = "True" if result.match else "False"
    return (
        "Structure comparison\n"
        "--------------------\n"
        + _format_structure_block(
            "Structure 1:",
            result.structure_1,
            result.formula_1,
            result.atoms_1,
            _format_space_group(
                result.space_group_symbol_1, result.space_group_number_1
            ),
            result.lattice_1,
            result.angles_1,
        )
        + "\n"
        + _format_structure_block(
            "Structure 2:",
            result.structure_2,
            result.formula_2,
            result.atoms_2,
            _format_space_group(
                result.space_group_symbol_2, result.space_group_number_2
            ),
            result.lattice_2,
            result.angles_2,
        )
        + "\n"
        + _format_tolerances(
            result.ltol,
            result.stol,
            result.angle_tol,
            result.symprec,
            result.sym_angle_tol,
        )
        + "\n"
        f"Match: {status}"
    )


def format_mp_match_result(result: MPMatchResult) -> str:
    """Format a Materials Project comparison result for terminal output."""
    status = "True" if result.match else "False"

    text = (
        "Structure comparison (Materials Project)\n"
        "----------------------------------------\n"
        + _format_structure_block(
            "Structure 1:",
            result.structure_1,
            result.formula_1,
            result.atoms_1,
            _format_space_group(
                result.space_group_symbol_1, result.space_group_number_1
            ),
            result.lattice_1,
            result.angles_1,
        )
        + "\n"
    )

    if result.match:
        text += _format_structure_block(
            "Materials Project ID:",
            result.material_id,
            result.matched_formula,
            result.matched_atoms,
            _format_space_group(
                result.matched_space_group_symbol,
                result.matched_space_group_number,
            ),
            result.matched_lattice,
            result.matched_angles,
        )
        if result.matched_energy_above_hull is not None:
            text += (
                f"Energy above hull:     "
                f"{result.matched_energy_above_hull:.6f} eV/atom\n"
            )
        if result.downloaded_path is not None:
            text += f"Downloaded to:         {result.downloaded_path}\n"
    else:
        text += "No matching structure found in the Materials Project.\n"

    text += (
        "\n"
        "Search\n"
        "------\n"
        f"Query:                 {result.query}\n"
        f"Candidates:            {result.candidates}\n"
        f"Checked:               {result.checked}"
        + (" (stopped at first match)" if result.match else "")
        + "\n\n"
        + _format_tolerances(
            result.ltol,
            result.stol,
            result.angle_tol,
            result.symprec,
            result.sym_angle_tol,
        )
        + "\n"
        f"Match: {status}"
    )
    return text
