"""Utilities for constructing multilayer structures from an ASE Atoms object."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write as ase_write

from .conversion import load_structure
from .lattice import STACK_TYPES, identify_lattice, stack_type_shifts

_AXIS_TO_INDEX = {"a": 0, "b": 1, "c": 2}


class LayerStacker:
    """Build a stack of identical layers with optional rotations and lateral shifts.

    ``separation`` is the empty gap between the outermost atomic planes of
    consecutive layers, in angstrom. The same gap is left between the last
    layer and the periodic image of the first one, so the resulting cell
    length along the stacking axis is ``num_layers * (thickness + separation)``. ``frac_shifts`` contains fractional
    translations along the two lattice vectors perpendicular to the stacking
    axis. Rotations are in degrees and are applied to atomic positions about
    the stacking direction; the common periodic cell is kept unchanged in-plane.
    For twisted stacks, this therefore represents a chosen periodic-cell
    approximation rather than guaranteeing a commensurate moire supercell.
    """

    def __init__(self, base_layer: Atoms):
        if len(base_layer) == 0:
            raise ValueError("The input layer must contain at least one atom.")
        if abs(base_layer.cell.volume) < 1e-8:
            raise ValueError("Input structure must have a valid, non-zero cell volume.")
        self.base_layer = base_layer.copy()

    def build_stack(
        self,
        num_layers: int = 2,
        axis: str = "c",
        separation: float = 3.0,
        rotations: Sequence[float] | None = None,
        frac_shifts: Sequence[Sequence[float]] | None = None,
        center: bool = False,
    ) -> Atoms:
        """Return a new stacked structure without modifying the input layer."""
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if axis not in _AXIS_TO_INDEX:
            raise ValueError("axis must be one of 'a', 'b', or 'c'.")
        if not np.isfinite(separation) or separation < 0:
            raise ValueError("separation must be a finite, non-negative value.")

        axis_index = _AXIS_TO_INDEX[axis]
        cell = np.asarray(self.base_layer.cell, dtype=float).copy()
        stack_vector = cell[axis_index]
        stack_length = np.linalg.norm(stack_vector)
        if stack_length < 1e-12:
            raise ValueError(f"The {axis} lattice vector is zero or too small.")
        stack_direction = stack_vector / stack_length

        in_plane_indices = [i for i in range(3) if i != axis_index]
        in_plane_vectors = cell[in_plane_indices]

        if rotations is None:
            rotations = [0.0] * (num_layers - 1)
        if frac_shifts is None:
            frac_shifts = [(0.0, 0.0)] * (num_layers - 1)
        if len(rotations) != num_layers - 1:
            raise ValueError("rotations must contain exactly num_layers - 1 angles.")
        if len(frac_shifts) != num_layers - 1:
            raise ValueError("frac_shifts must contain exactly num_layers - 1 shifts.")

        normalized_shifts: list[tuple[float, float]] = []
        for shift in frac_shifts:
            if len(shift) != 2:
                raise ValueError("Each fractional shift must contain two values.")
            pair = (float(shift[0]), float(shift[1]))
            if not np.all(np.isfinite(pair)):
                raise ValueError("Fractional shifts must be finite values.")
            normalized_shifts.append(pair)
        if not np.all(np.isfinite(np.asarray(rotations, dtype=float))):
            raise ValueError("Rotation angles must be finite values.")

        base = self.base_layer.copy()
        base.calc = None
        base.positions -= np.min(base.positions @ stack_direction) * stack_direction
        projections = base.positions @ stack_direction
        thickness = float(projections.max() - projections.min())
        layer_step = thickness + float(separation)

        stacked = Atoms(cell=cell, pbc=self.base_layer.get_pbc())
        for index in range(num_layers):
            layer = base.copy()
            layer.calc = None

            if index > 0:
                angle = float(rotations[index - 1])
                if angle:
                    # Rotate positions around the stack direction through the
                    # layer's center of geometry, without rotating the cell.
                    center_of_geometry = layer.positions.mean(axis=0)
                    layer.positions -= center_of_geometry
                    layer.rotate(angle, stack_direction, center=(0.0, 0.0, 0.0), rotate_cell=False)
                    layer.positions += center_of_geometry

                shift = normalized_shifts[index - 1]
                lateral_translation = shift[0] * in_plane_vectors[0] + shift[1] * in_plane_vectors[1]
                layer.positions += lateral_translation

            layer.positions += index * layer_step * stack_direction
            stacked += layer

        # The cell must close periodically with the same gap used between
        # layers, otherwise the last layer would overlap the periodic image
        # of the first one (zero distance for a flat monolayer).
        total_extent = num_layers * layer_step
        new_cell = cell.copy()
        new_cell[axis_index] = stack_direction * max(total_extent, 1e-8)
        stacked.set_cell(new_cell, scale_atoms=False)
        stacked.set_pbc(self.base_layer.get_pbc())

        if center:
            stacked.center(axis=axis_index)

        # Clear stale per-atom calculated properties inherited from the input.
        for key in ("momenta", "velocities", "forces"):
            if key in stacked.arrays:
                del stacked.arrays[key]
        stacked.calc = None
        return stacked


def stack_layers(
    atoms: Atoms,
    num_layers: int = 2,
    separation: float = 3.0,
    axis: str = "c",
    center: bool = False,
    rotations: Sequence[float] | None = None,
    frac_shifts: Sequence[Sequence[float]] | None = None,
) -> Atoms:
    """Convenience wrapper around :class:`LayerStacker` for API compatibility."""
    return LayerStacker(atoms).build_stack(
        num_layers=num_layers,
        axis=axis,
        separation=separation,
        rotations=rotations,
        frac_shifts=frac_shifts,
        center=center,
    )



@dataclass(frozen=True)
class StackResult:
    """Result of a stacking operation."""

    input_path: Path
    output_path: Path
    input_atoms: int
    output_atoms: int
    num_layers: int
    axis: str
    separation: float
    rotations: tuple[float, ...]
    frac_shifts: tuple[tuple[float, float], ...]
    input_cell_lengths: tuple[float, float, float]
    output_cell_lengths: tuple[float, float, float]
    stack_type: str | None = None
    lattice_type: str | None = None
    lattice_pearson: str | None = None
    primitive_cells: int | None = None
    notes: tuple[str, ...] = ()


def stack_structure(
    input_path: str | Path,
    output_path: str | Path = "stacked.xyz",
    *,
    num_layers: int = 2,
    separation: float = 3.0,
    axis: str = "c",
    center: bool = False,
    rotations: Sequence[float] | None = None,
    frac_shifts: Sequence[Sequence[float]] | None = None,
    stack_type: str | None = None,
    symprec: float = 1.0e-2,
    angle_tolerance: float = 5.0,
    length_tol: float = 1.0e-2,
    lattice_angle_tol: float = 1.0,
    frame: int | str = 0,
) -> StackResult:
    """Read a layer, stack it, and write the stacked structure to disk.

    Parameters
    ----------
    input_path
        Path to an ASE-readable file containing a single layer.
    output_path
        Destination file. The format is inferred by ASE from the extension
        (e.g. ``.xyz``, ``.cif``, ``.vasp``).
    num_layers, separation, axis, center, rotations, frac_shifts
        See :meth:`LayerStacker.build_stack`.
    stack_type
        Predefined stacking: ``"aa"``, ``"aaa"``, ``"ab"``, ``"aba"`` or
        ``"abc"``. For the types with shifts the 2D Bravais lattice of the
        layer is identified and the stacking is built for it. When given,
        ``num_layers``, ``rotations`` and ``frac_shifts`` are ignored: the
        number of layers is 2 for AA and AB, and 3 for AAA, ABA and ABC.
    symprec, angle_tolerance
        Symmetry tolerances (Angstrom, degrees) used to identify the
        primitive cell of the layer when ``stack_type`` is given.
    length_tol, lattice_angle_tol
        Relative length tolerance and angle tolerance (degrees) used to
        classify the 2D lattice when ``stack_type`` is given.
    frame
        Frame index for multi-structure input files.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    layer = load_structure(input_path, frame=frame)

    lattice_type = lattice_pearson = None
    primitive_cells = None
    notes: tuple[str, ...] = ()
    stack_label = None
    if stack_type is not None:
        if axis not in _AXIS_TO_INDEX:
            raise ValueError("axis must be one of 'a', 'b', or 'c'.")
        if stack_type.lower() not in STACK_TYPES:
            raise ValueError(
                f"Unknown stack type {stack_type!r}; choose from "
                f"{tuple(STACK_TYPES)}."
            )
        axis_index = _AXIS_TO_INDEX[axis]
        lattice = None
        if stack_type.lower() not in ("aa", "aaa"):
            # AA and AAA need no shifts, so the lattice is not identified.
            lattice = identify_lattice(
                layer,
                axis_index,
                symprec=symprec,
                angle_tolerance=angle_tolerance,
                length_tol=length_tol,
                angle_tol=lattice_angle_tol,
            )
            lattice_type = lattice.lattice_type
            lattice_pearson = lattice.pearson_symbol
            primitive_cells = lattice.primitive_cells
        frac_shifts, stack_notes = stack_type_shifts(
            layer, axis_index, lattice, stack_type
        )
        num_layers = len(frac_shifts) + 1
        rotations = None
        stack_label = STACK_TYPES[stack_type.lower()]
        notes = tuple(stack_notes)
    stacked = LayerStacker(layer).build_stack(
        num_layers=num_layers,
        axis=axis,
        separation=separation,
        rotations=rotations,
        frac_shifts=frac_shifts,
        center=center,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ase_write(output_path, stacked)

    n_pairs = num_layers - 1
    return StackResult(
        input_path=input_path,
        output_path=output_path,
        input_atoms=len(layer),
        output_atoms=len(stacked),
        num_layers=num_layers,
        axis=axis,
        separation=float(separation),
        rotations=tuple(float(r) for r in (rotations or [0.0] * n_pairs)),
        frac_shifts=tuple(
            (float(s[0]), float(s[1]))
            for s in (frac_shifts or [(0.0, 0.0)] * n_pairs)
        ),
        input_cell_lengths=tuple(float(x) for x in layer.cell.lengths()),
        output_cell_lengths=tuple(float(x) for x in stacked.cell.lengths()),
        stack_type=stack_label,
        lattice_type=lattice_type,
        lattice_pearson=lattice_pearson,
        primitive_cells=primitive_cells,
        notes=notes,
    )


def format_stack_result(result: StackResult) -> str:
    """Format a stacking result for terminal output."""

    def _fmt(values) -> str:
        return ", ".join(f"{v:.2f}" for v in values)

    lines = [
        "Layer stacking",
        "--------------",
        f"Input structure:       {result.input_path}",
        f"Output structure:      {result.output_path}",
        f"Input atoms:           {result.input_atoms}",
        f"Output atoms:          {result.output_atoms}",
        f"Number of layers:      {result.num_layers}",
        f"Stacking axis:         {result.axis}",
        f"Layer separation:      {result.separation:.2f} Å",
        f"Input cell lengths:    {_fmt(result.input_cell_lengths)} (Å)",
        f"Output cell lengths:   {_fmt(result.output_cell_lengths)} (Å)",
    ]
    if result.stack_type is not None:
        lines.insert(
            7,
            f"Stacking type:         {result.stack_type}",
        )
        lines.insert(
            8,
            f"2D lattice:            {result.lattice_type} "
            f"({result.lattice_pearson}), "
            f"{result.primitive_cells} primitive cell(s) in the input cell",
        )
    if any(result.rotations):
        lines.append(
            f"Rotations (deg):       {', '.join(f'{r:g}' for r in result.rotations)}"
        )
        lines.append(
            "WARNING: rotations are applied without changing the cell, so the "
            "result is only periodic if the rotation is commensurate with "
            "the lattice."
        )
    if any(any(s) for s in result.frac_shifts):
        shifts = "; ".join(f"({s[0]:.8g}, {s[1]:.8g})" for s in result.frac_shifts)
        lines.append(f"Fractional shifts:     {shifts}")
    for note in result.notes:
        lines.append(f"NOTE: {note}")
    return "\n".join(lines)
