"""Utilities for stacking 2D structures along a lattice vector."""

from __future__ import annotations

import numpy as np
from ase import Atoms


def stack_layers(
    atoms: Atoms,
    num_layers: int = 2,
    separation: float = 3.0,
    axis: str = "c",
    center: bool = False,
) -> Atoms:
    """
    Stack copies of a structure along one lattice vector.

    Parameters
    ----------
    atoms
        Input ASE structure.
    num_layers
        Number of layers in the final stack.
    separation
        Gap between consecutive layers, in Angstrom.
    axis
        Stacking lattice vector: "a", "b", or "c".
    center
        Center the resulting stack in the new cell.

    Returns
    -------
    ase.Atoms
        New stacked structure.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1.")
    if separation < 0:
        raise ValueError("separation must be non-negative.")
    if axis not in {"a", "b", "c"}:
        raise ValueError("axis must be one of 'a', 'b', or 'c'.")
    if atoms.cell.volume < 1e-8:
        raise ValueError(
            "Input structure must contain valid lattice vectors and a non-zero cell volume."
        )

    axis_index = {"a": 0, "b": 1, "c": 2}[axis]
    cell = atoms.cell.copy()
    vector = np.asarray(cell[axis_index], dtype=float)
    vector_length = np.linalg.norm(vector)

    if vector_length < 1e-12:
        raise ValueError(f"{axis} lattice vector is zero or too small.")

    direction = vector / vector_length
    positions = atoms.get_positions()
    projection = np.dot(positions, direction)

    minimum = projection.min()
    maximum = projection.max()
    thickness = maximum - minimum

    shifted = atoms.copy()
    shifted.positions -= minimum * direction

    layer_shift = thickness + separation if thickness > 1e-12 else separation

    new_atoms = Atoms(
        cell=cell,
        pbc=atoms.get_pbc(),
    )

    for index in range(num_layers):
        layer = shifted.copy()
        layer.positions += index * layer_shift * direction
        new_atoms += layer

    if thickness > 1e-12:
        total_height = num_layers * (thickness + separation)
    else:
        total_height = num_layers * separation

    new_cell = cell.copy()
    new_cell[axis_index] = direction * total_height
    new_atoms.set_cell(new_cell)

    if center:
        new_atoms.center(axis=axis_index)

    return new_atoms
