"""Structure loading and ASE/Pymatgen conversion utilities."""

from __future__ import annotations

from pathlib import Path

from ase import Atoms
from ase.io import read as ase_read
from ase.io import write as ase_write
from pymatgen.core import Structure


def load_structure(
    input_path: str | Path,
    frame: int | str = 0,
) -> Atoms:
    """Load a single structure using ASE.

    Parameters
    ----------
    input_path
        Path to an ASE-readable structure file.
    frame
        Frame index for multi-structure files. The default is the first frame.

    Returns
    -------
    ase.Atoms
        The selected atomic structure.

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If the selected structure contains no atoms.
    TypeError
        If the selected input contains multiple structures.
    """
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Structure file not found: {input_path}"
        )

    atoms = ase_read(input_path, index=frame)

    if not isinstance(atoms, Atoms):
        raise TypeError(
            "The selected input contains multiple structures. "
            "Specify a single frame."
        )

    if len(atoms) == 0:
        raise ValueError(
            f"Structure contains no atoms: {input_path}"
        )

    return atoms


def write_cif(
    atoms: Atoms,
    output_path: str | Path,
) -> Path:
    """Write an ASE Atoms object to a CIF file.

    Parameters
    ----------
    atoms
        Atomic structure to write.
    output_path
        Destination CIF file.

    Returns
    -------
    pathlib.Path
        Path to the written CIF file.
    """
    output_path = Path(output_path)

    if output_path.suffix.lower() != ".cif":
        raise ValueError(
            f"Output file must have a .cif extension: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    ase_write(
        output_path,
        atoms,
        format="cif",
    )

    return output_path


def ensure_cif(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    frame: int | str = 0,
) -> Path:
    """Ensure that a structure is available as a persistent CIF file.

    CIF inputs are returned unchanged. For other ASE-readable formats,
    the structure is loaded with ASE and converted to CIF.

    Parameters
    ----------
    input_path
        Path to the input structure.
    output_dir
        Directory where a converted CIF should be written. If omitted,
        the CIF is written next to the input file.
    frame
        Frame index for multi-structure input files.

    Returns
    -------
    pathlib.Path
        Path to the CIF file.
    """
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Structure file not found: {input_path}"
        )

    if input_path.suffix.lower() == ".cif":
        return input_path

    if output_dir is None:
        output_dir = input_path.parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{input_path.stem}.cif"

    atoms = load_structure(input_path, frame=frame)
    return write_cif(atoms, output_path)


def load_pymatgen_structure(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    frame: int | str = 0,
) -> tuple[Structure, Path]:
    """Load a structure as a Pymatgen Structure.

    Non-CIF inputs are first converted to a persistent CIF using ASE.

    Parameters
    ----------
    input_path
        Path to the input structure.
    output_dir
        Directory for a converted CIF when needed.
    frame
        Frame index for multi-structure input files.

    Returns
    -------
    tuple[pymatgen.core.Structure, pathlib.Path]
        The Pymatgen structure and the CIF file used to load it.
    """
    cif_path = ensure_cif(
        input_path,
        output_dir=output_dir,
        frame=frame,
    )

    structure = Structure.from_file(cif_path)

    return structure, cif_path