"""Identification of the 2D Bravais lattice of a layer and stacking sites.

The lattice is identified from the in-plane vectors of the primitive 2D cell
of the layer. The primitive cell is found from the pure translations in the
symmetry group of the structure, so the result does not depend on whether the
input cell is primitive (e.g. a 4-atom rectangular cell of graphene is
recognised as hexagonal).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

#: Pearson symbols of the five 2D Bravais lattices.
LATTICE_PEARSON = {
    "oblique": "mp",
    "rectangular": "op",
    "centered rectangular": "oc",
    "square": "tp",
    "hexagonal": "hp",
}

#: Predefined stacking types and their layer sequences.
STACK_TYPES = {
    "aa": "AA",
    "aaa": "AAA",
    "ab": "AB",
    "aba": "ABA",
    "abc": "ABC",
}


@dataclass(frozen=True)
class LatticeInfo:
    """The 2D Bravais lattice of a layer.

    ``vectors`` is the reduced primitive basis in Cartesian coordinates, with
    ``|a| <= |b|`` and an angle between 60 and 90 degrees.
    """

    lattice_type: str
    pearson_symbol: str
    lengths: tuple[float, float]
    gamma: float
    primitive_cells: int
    vectors: tuple[tuple[float, float, float], tuple[float, float, float]]


def _wrap(values) -> np.ndarray:
    """Wrap values into [-0.5, 0.5]."""
    values = np.asarray(values, dtype=float)
    return values - np.round(values)


def _in_plane_translations(
    atoms: Atoms,
    axis_index: int,
    symprec: float,
    angle_tolerance: float,
) -> list[np.ndarray]:
    """Return the in-plane pure translations of the structure.

    The translations are fractional coordinates of the two in-plane cell
    vectors, wrapped to [-0.5, 0.5]. The list is empty when the cell is
    primitive or when the symmetry analysis fails.
    """
    try:
        structure = AseAtomsAdaptor.get_structure(atoms)
        analyzer = SpacegroupAnalyzer(
            structure,
            symprec=symprec,
            angle_tolerance=angle_tolerance,
        )
        operations = analyzer.get_symmetry_operations()
    except Exception:
        return []

    in_plane = [i for i in range(3) if i != axis_index]
    found: list[np.ndarray] = []
    for operation in operations:
        if not np.allclose(operation.rotation_matrix, np.eye(3), atol=1e-6):
            continue
        shift = _wrap(operation.translation_vector)
        if abs(shift[axis_index]) > 1e-3:
            continue
        in_plane_shift = shift[in_plane]
        if np.all(np.abs(in_plane_shift) < 1e-3):
            continue
        if not any(
            np.allclose(_wrap(in_plane_shift - other), 0.0, atol=1e-3)
            for other in found
        ):
            found.append(in_plane_shift)
    return found


def _reduced_basis(
    in_plane_vectors: np.ndarray,
    translations: list[np.ndarray],
    search: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two shortest independent vectors of the 2D lattice.

    In two dimensions these form a reduced basis. The second vector is
    flipped, if needed, so that the angle between them is at most 90 degrees.
    """
    candidates = []
    for fraction in [np.zeros(2), *translations]:
        for i in range(-search, search + 1):
            for j in range(-search, search + 1):
                vector = (
                    (fraction[0] + i) * in_plane_vectors[0]
                    + (fraction[1] + j) * in_plane_vectors[1]
                )
                norm = float(np.linalg.norm(vector))
                if norm > 1e-6:
                    candidates.append((norm, vector))
    candidates.sort(key=lambda item: item[0])

    first = candidates[0][1]
    second = None
    for _, vector in candidates[1:]:
        if np.linalg.norm(np.cross(first, vector)) > 1e-4:
            second = vector
            break
    if second is None:
        raise ValueError("Could not find two independent in-plane lattice vectors.")
    if np.dot(first, second) < 0:
        second = -second
    return first, second


def _classify(
    length_a: float,
    length_b: float,
    gamma: float,
    length_tol: float,
    angle_tol: float,
) -> str:
    """Classify a reduced 2D basis into one of the five Bravais lattices."""
    equal_lengths = abs(length_b - length_a) / length_a < length_tol
    right_angle = abs(gamma - 90.0) < angle_tol

    if equal_lengths and abs(gamma - 60.0) < angle_tol:
        return "hexagonal"
    if equal_lengths and right_angle:
        return "square"
    if right_angle:
        return "rectangular"

    projection = length_b * np.cos(np.radians(gamma))
    if equal_lengths or abs(projection - 0.5 * length_a) / length_a < length_tol:
        return "centered rectangular"
    return "oblique"


def identify_lattice(
    atoms: Atoms,
    axis_index: int,
    *,
    symprec: float = 1.0e-2,
    angle_tolerance: float = 5.0,
    length_tol: float = 1.0e-2,
    angle_tol: float = 1.0,
) -> LatticeInfo:
    """Identify the 2D Bravais lattice of a layer.

    Parameters
    ----------
    atoms
        The layer. The two cell vectors other than ``axis_index`` span the
        layer plane.
    axis_index
        Index (0, 1 or 2) of the stacking axis.
    symprec, angle_tolerance
        Symmetry tolerances (Angstrom, degrees) used to find the primitive
        translations of the structure.
    length_tol
        Relative tolerance on the lattice-vector lengths.
    angle_tol
        Tolerance in degrees on the angle between the lattice vectors.
    """
    in_plane = [i for i in range(3) if i != axis_index]
    in_plane_vectors = np.asarray(atoms.cell, dtype=float)[in_plane]

    cell_area = float(np.linalg.norm(np.cross(*in_plane_vectors)))
    if cell_area < 1e-8:
        raise ValueError("The in-plane cell vectors are linearly dependent.")

    translations = _in_plane_translations(
        atoms, axis_index, symprec, angle_tolerance
    )
    first, second = _reduced_basis(in_plane_vectors, translations)

    ratio = cell_area / float(np.linalg.norm(np.cross(first, second)))
    primitive_cells = int(round(ratio))
    if abs(ratio - primitive_cells) > 0.05 or primitive_cells != len(translations) + 1:
        # Inconsistent translation analysis: use the lattice of the input cell.
        first, second = _reduced_basis(in_plane_vectors, [])
        primitive_cells = 1

    length_a = float(np.linalg.norm(first))
    length_b = float(np.linalg.norm(second))
    cos_gamma = np.clip(np.dot(first, second) / (length_a * length_b), -1.0, 1.0)
    gamma = float(np.degrees(np.arccos(cos_gamma)))

    lattice_type = _classify(length_a, length_b, gamma, length_tol, angle_tol)

    if lattice_type == "square":
        # The two vectors are equivalent by symmetry, so keep the order of the
        # input cell: the first reduced vector is the one closest to the first
        # in-plane vector of the input cell.
        reference = in_plane_vectors[0] / np.linalg.norm(in_plane_vectors[0])
        if abs(np.dot(second, reference)) > abs(np.dot(first, reference)):
            first, second = second, first
            length_a, length_b = length_b, length_a

    return LatticeInfo(
        lattice_type=lattice_type,
        pearson_symbol=LATTICE_PEARSON[lattice_type],
        lengths=(length_a, length_b),
        gamma=gamma,
        primitive_cells=primitive_cells,
        vectors=(tuple(float(x) for x in first), tuple(float(x) for x in second)),
    )


def stack_type_shifts(
    atoms: Atoms,
    axis_index: int,
    lattice: LatticeInfo | None,
    stack_type: str,
) -> tuple[list[tuple[float, float]], list[str]]:
    """Return the fractional shifts that build a predefined stacking.

    The shifts are fractions of the two in-plane cell vectors of ``atoms``
    (in cell order), one per layer after the first, relative to the first
    layer. They are computed in Cartesian space from the primitive lattice
    and converted, so they do not depend on how the input cell is chosen.

    With ``a, b`` the reduced primitive vectors (``|a| <= |b|``; for a square
    lattice ``a`` is the one closest to the first in-plane vector of the
    input cell), the layer displacements are:

    - ``aa``, ``aaa``: no shifts. The lattice is not needed.
    - hexagonal: ``B = (a + b) / 3`` and ``C = 2 (a + b) / 3``, the two
      triangular-hole sites. AB: ``[B]``, ABA: ``[B, 0]``, ABC: ``[B, C]``.
    - square: AB ``[(a+b)/2]``, ABA ``[(a+b)/2, 0]``,
      ABC ``[(a+b)/2, b/2]``.
    - rectangular: AB ``[a/2]``, ABA ``[a/2, 0]``, ABC ``[a/2, (a+b)/2]``.
    - centered rectangular and oblique: same as square. These two are not
      validated.

    The sites of the non-hexagonal lattices are conventions, not fixed by
    symmetry: they follow stackings validated for penta-graphene (square) and
    the biphenylene network (rectangular).

    Returns the shifts and a list of notes for the user.
    """
    key = stack_type.lower()
    if key not in STACK_TYPES:
        raise ValueError(
            f"Unknown stack type {stack_type!r}; choose from "
            f"{tuple(STACK_TYPES)}."
        )

    zero = np.zeros(3)
    notes: list[str] = []

    if key in ("aa", "aaa"):
        displacements = [zero] * (len(key) - 1)
    else:
        if lattice is None:
            raise ValueError(f"Stack type {key!r} requires the lattice.")
        first, second = (np.array(vector) for vector in lattice.vectors)
        lattice_type = lattice.lattice_type

        if lattice_type == "hexagonal":
            third = (first + second) / 3.0
            displacements = {
                "ab": [third],
                "aba": [third, zero],
                "abc": [third, 2.0 * third],
            }[key]
        elif lattice_type == "rectangular":
            half_a = first / 2.0
            displacements = {
                "ab": [half_a],
                "aba": [half_a, zero],
                "abc": [half_a, (first + second) / 2.0],
            }[key]
        else:
            # square, centered rectangular and oblique
            center = (first + second) / 2.0
            displacements = {
                "ab": [center],
                "aba": [center, zero],
                "abc": [center, second / 2.0],
            }[key]

        if lattice_type != "hexagonal":
            notes.append(
                f"For {lattice_type} lattices the stacking sites are "
                "conventions, not fixed by symmetry; check that this is the "
                "stacking you want."
            )
        if lattice_type in ("centered rectangular", "oblique"):
            notes.append(
                f"The {lattice_type} rules have not been validated against "
                "reference structures."
            )
        if lattice_type == "rectangular":
            notes.append(
                "Rectangular stackings displace the layers along the shorter "
                "primitive vector first (a/2); if the stacking you want "
                "uses the longer vector, use the manual --shifts."
            )
        if key == "aba":
            notes.append(
                "ABA ends with the same layer it starts with, so in the "
                "periodic cell the last layer and the periodic image of the "
                "first layer are directly on top of each other (AA contact "
                "across the cell boundary)."
            )

    in_plane = [i for i in range(3) if i != axis_index]
    in_plane_vectors = np.asarray(atoms.cell, dtype=float)[in_plane]

    shifts: list[tuple[float, float]] = []
    for displacement in displacements:
        fraction, *_ = np.linalg.lstsq(
            in_plane_vectors.T, displacement, rcond=None
        )
        fraction = np.mod(fraction, 1.0)
        fraction[np.abs(fraction - 1.0) < 1e-9] = 0.0
        fraction[np.abs(fraction) < 1e-9] = 0.0
        shifts.append((round(float(fraction[0]), 8), round(float(fraction[1]), 8)))

    return shifts, notes
