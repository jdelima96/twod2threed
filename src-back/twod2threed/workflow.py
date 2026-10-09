"""Main 2D-to-3D structural transformation workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ase import Atoms
#from ase.constraints import ExpCellFilter
from ase.filters import ExpCellFilter
from ase.data import covalent_radii
from ase.io import read, write
from ase.neighborlist import neighbor_list
from ase.optimize import BFGS, FIRE, LBFGS

from .stacking import stack_layers


OPTIMIZERS = {
    "BFGS": BFGS,
    "LBFGS": LBFGS,
    "FIRE": FIRE,
}


class TwoDTo3DWorkflow:
    """
    Transform a 2D structure into a covalently bonded 3D structure.

    The workflow is:

    1. Read the 2D structure.
    2. Optionally relax the isolated 2D structure.
    3. Stack the requested number of layers.
    4. Relax the stacked structure.
    5. Apply in-plane strain.
    6. Relax under the imposed in-plane strain.
    7. Compress the structure progressively along z, relaxing at each step.
       Compression can stop after a fixed number of steps or automatically
       when new interlayer covalent bonds are detected.
    8. Perform a final variable-cell relaxation of positions and cell.
    9. Save the final structure and intermediate trajectory.
    """

    def __init__(
        self,
        atoms: Atoms,
        calculator,
        *,
        num_layers: int = 2,
        layer_separation: float = 3.0,
        stacking_axis: str = "c",
        center_stack: bool = False,
        lateral_strain: float = 1.0,
        z_compression: float = 0.1,
        compression_steps: int = 30,
        compression_mode: str = "fixed",
        bond_tolerance: float = 1.10,
        z_bond_cosine: float = 0.50,
        bond_persistence: int = 2,
        max_z_compression: Optional[float] = None,
        optimizer: str = "LBFGS",
        fmax: float = 0.05,
        max_steps: int = 1000,
        relax_initial: bool = True,
        output_dir: str | Path = "results",
        save_intermediate: bool = True,
    ):
        if optimizer not in OPTIMIZERS:
            raise ValueError(
                f"Unknown optimizer '{optimizer}'. "
                f"Choose from: {', '.join(OPTIMIZERS)}."
            )
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        if layer_separation < 0:
            raise ValueError("layer_separation must be non-negative.")
        if z_compression <= 0:
            raise ValueError("z_compression must be positive.")
        if compression_steps < 0:
            raise ValueError("compression_steps must be non-negative.")
        if compression_mode not in {"fixed", "auto"}:
            raise ValueError("compression_mode must be 'fixed' or 'auto'.")
        if bond_tolerance <= 0:
            raise ValueError("bond_tolerance must be positive.")
        if not 0.0 < z_bond_cosine <= 1.0:
            raise ValueError("z_bond_cosine must be in the interval (0, 1].")
        if bond_persistence < 1:
            raise ValueError("bond_persistence must be at least 1.")
        if max_z_compression is not None and max_z_compression <= 0:
            raise ValueError("max_z_compression must be positive when provided.")
        if (
            max_z_compression is not None
            and max_z_compression < z_compression
        ):
            raise ValueError(
                "max_z_compression must be at least one z_compression step."
            )
        if fmax <= 0:
            raise ValueError("fmax must be positive.")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        self.atoms = atoms.copy()
        self.calculator = calculator

        self.num_layers = num_layers
        self.layer_separation = layer_separation
        self.stacking_axis = stacking_axis
        self.center_stack = center_stack

        self.lateral_strain = lateral_strain
        self.z_compression = z_compression
        self.compression_steps = compression_steps
        self.compression_mode = compression_mode
        self.bond_tolerance = bond_tolerance
        self.z_bond_cosine = z_bond_cosine
        self.bond_persistence = bond_persistence
        self.max_z_compression = max_z_compression

        self.optimizer_name = optimizer
        self.optimizer_cls = OPTIMIZERS[optimizer]
        self.fmax = fmax
        self.max_steps = max_steps

        self.relax_initial = relax_initial

        self.output_dir = Path(output_dir)
        self.save_intermediate = save_intermediate
        self.history_file = self.output_dir / "trajectory.xyz"

        self.atoms.calc = self.calculator

    @classmethod
    def from_file(cls, input_file: str | Path, calculator, **kwargs):
        """Create a workflow directly from an ASE-readable structure file."""
        atoms = read(input_file)
        return cls(atoms, calculator, **kwargs)

    def _relax(
        self,
        atoms: Optional[Atoms] = None,
        *,
        variable_cell: bool = False,
        trajectory: Optional[str | Path] = None,
    ) -> Atoms:
        """Relax atomic positions, optionally allowing the cell to change."""
        target = self.atoms if atoms is None else atoms
        target.calc = self.calculator

        if variable_cell:
            filtered = ExpCellFilter(target, hydrostatic_strain=True)
            optimizer = self.optimizer_cls(
                filtered,
                trajectory=str(trajectory) if trajectory else None,
            )
        else:
            optimizer = self.optimizer_cls(
                target,
                trajectory=str(trajectory) if trajectory else None,
            )

        optimizer.run(fmax=self.fmax, steps=self.max_steps)
        return target

    def relax_initial_structure(self) -> None:
        """Relax the isolated input 2D structure before stacking."""
        print("\n--- Initial 2D Relaxation ---")
        self._relax(trajectory=self.output_dir / "initial_relaxation.traj")
        self._save("relaxed_2d.xyz")

    def stack(self) -> None:
        """Stack the relaxed 2D structure."""
        print(
            f"\n--- Stacking {self.num_layers} layers "
            f"with {self.layer_separation:.3f} Å separation ---"
        )

        self.atoms = stack_layers(
            self.atoms,
            num_layers=self.num_layers,
            separation=self.layer_separation,
            axis=self.stacking_axis,
            center=self.center_stack,
        )
        
        # Remove all per-atom calculated properties inherited from
        # the pre-stacking structure.
        computed_arrays = {
            "forces",
            "momenta",
            "velocities",
        }

        for key in list(self.atoms.arrays):
            if key in computed_arrays:
                del self.atoms.arrays[key]

        # The structure has changed, so any previous calculator state
        # is no longer valid.
        self.atoms.calc = None

        self._save("stacked.xyz")

    def relax_stacked_structure(self) -> None:
        """Relax the stacked structure at fixed cell."""
        print("\n--- Relaxation of Stacked Structure ---")
        self._relax(trajectory=self.output_dir / "stacked_relaxation.traj")
        self._save("relaxed_stacked.xyz")

    def apply_lateral_strain(self) -> None:
        """Scale the first two lattice vectors by the requested factor."""
        print(
            f"\n--- Applying In-Plane Strain "
            f"(XY scaling factor: {self.lateral_strain:.6f}) ---"
        )

        cell = self.atoms.get_cell().copy()
        cell[0] *= self.lateral_strain
        cell[1] *= self.lateral_strain

        self.atoms.set_cell(cell, scale_atoms=True)
        self._save("strained.xyz")

    def relax_under_lateral_strain(self) -> None:
        """Relax atomic positions while keeping the strained cell fixed."""
        print("\n--- Relaxation Under In-Plane Strain ---")
        self._relax(trajectory=self.output_dir / "strained_relaxation.traj")
        self._save("relaxed_strained.xyz")

    def _covalent_bonds(self, atoms: Optional[Atoms] = None) -> set[tuple[int, int]]:
        """Return covalent bonds that have a significant component along z."""
        target = self.atoms if atoms is None else atoms
        numbers = target.get_atomic_numbers()
        cutoffs = np.asarray(covalent_radii[numbers], dtype=float) * self.bond_tolerance

        i_indices, j_indices, distances, vectors = neighbor_list(
            "ijdD",
            target,
            cutoffs,
        )

        c_vector = np.asarray(target.cell[2], dtype=float)
        c_norm = np.linalg.norm(c_vector)
        if c_norm == 0:
            raise ValueError("The third lattice vector has zero length.")
        z_hat = c_vector / c_norm

        bonds: set[tuple[int, int]] = set()
        for i, j, distance, vector in zip(
            i_indices, j_indices, distances, vectors
        ):
            if distance == 0.0:
                continue

            z_component = abs(np.dot(vector, z_hat)) / distance
            if z_component >= self.z_bond_cosine:
                bonds.add(tuple(sorted((int(i), int(j)))))

        return bonds

    def _new_z_bonds(
        self,
        reference_bonds: set[tuple[int, int]],
    ) -> set[tuple[int, int]]:
        """Return covalent z-directed bonds absent before compression."""
        return self._covalent_bonds() - reference_bonds

    def compress_z(self) -> None:
        """
        Compress the third lattice vector progressively.

        In ``fixed`` mode, compression stops after ``compression_steps``.
        In ``auto`` mode, compression stops when new z-directed covalent
        bonds are detected for ``bond_persistence`` consecutive steps.
        ``max_z_compression`` provides an additional safety limit in auto mode.
        """
        if self.compression_mode == "fixed":
            description = (
                f"fixed-step mode: {self.compression_steps} steps of "
                f"-{self.z_compression:.4f} Å"
            )
        else:
            description = (
                "automatic mode: stop after persistent new z-directed "
                "covalent bonds"
            )

        print(f"\n--- Progressive Z Compression ({description}) ---")

        if self.save_intermediate:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.history_file.write_text("")

        reference_bonds = self._covalent_bonds()
        persistent_bond_steps = 0
        previous_new_bonds: set[tuple[int, int]] = set()
        initial_z = np.linalg.norm(self.atoms.cell[2])
        max_steps = self.compression_steps

        if self.compression_mode == "auto":
            if self.max_z_compression is None:
                max_steps = self.compression_steps
            else:
                max_steps = int(
                    np.floor(self.max_z_compression / self.z_compression)
                )

        stop_reason = "maximum number of compression steps reached"

        for step in range(1, max_steps + 1):
            cell = self.atoms.get_cell().copy()
            cell[2] = cell[2] - (
                self.z_compression * cell[2] / np.linalg.norm(cell[2])
            )
            self.atoms.set_cell(cell, scale_atoms=False)

            self._relax()

            stress = self.atoms.get_stress(voigt=False)
            pressure_gpa = -np.trace(stress) / 3.0 * 160.21766208

            z_length = np.linalg.norm(self.atoms.cell[2])
            compressed_amount = initial_z - z_length

            new_bonds = self._new_z_bonds(reference_bonds)
            if new_bonds and new_bonds == previous_new_bonds:
                persistent_bond_steps += 1
            elif new_bonds:
                persistent_bond_steps = 1
            else:
                persistent_bond_steps = 0
            previous_new_bonds = new_bonds

            if self.compression_mode == "auto":
                bond_status = f"new z-bonds: {len(new_bonds)}"
            else:
                bond_status = ""

            print(
                f"Step {step}/{max_steps} | "
                f"Z length: {z_length:.4f} Å | "
                f"Compression: {compressed_amount:.4f} Å | "
                f"Pressure: {pressure_gpa:.3f} GPa"
                f"{(' | ' + bond_status) if bond_status else ''}"
            )

            if self.save_intermediate:
                write(self.history_file, self.atoms, append=True)

            if self.compression_mode == "auto" and persistent_bond_steps >= self.bond_persistence:
                stop_reason = (
                    f"{len(new_bonds)} new z-directed covalent bond(s) detected "
                    f"for {self.bond_persistence} consecutive step(s)"
                )
                break

        else:
            if self.compression_mode == "auto" and self.max_z_compression is not None:
                stop_reason = (
                    f"maximum allowed z compression reached "
                    f"({self.max_z_compression:.4f} Å)"
                )

        print(f"Compression stopped: {stop_reason}.")
        self._save("compressed.xyz")

    def final_relaxation(self) -> None:
        """Perform the final variable-cell relaxation of positions and cell."""
        print("\n--- Final Variable-Cell Relaxation ---")

        self._relax(
            variable_cell=True,
            trajectory=self.output_dir / "final_relaxation.traj",
        )
        self._save("final_3d.xyz")

        np.savetxt(
            self.output_dir / "final_cell.dat",
            self.atoms.get_cell(),
            fmt="%.10f",
        )

    def _save(self, filename: str) -> None:
        """Save the current structure in the workflow output directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        write(self.output_dir / filename, self.atoms)

    def run(self) -> Atoms:
        """Run the complete 2D-to-3D workflow."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        print("========================================")
        print("         2DTo3D Workflow")
        print("========================================")

        if self.relax_initial:
            self.relax_initial_structure()
        else:
            print("\n--- Skipping Initial 2D Relaxation ---")

        self.stack()
        self.relax_stacked_structure()

        if not np.isclose(self.lateral_strain, 1.0):
            self.apply_lateral_strain()
            self.relax_under_lateral_strain()
        else:
            print("\n--- No In-Plane Strain Applied ---")

        self.compress_z()
        self.final_relaxation()

        print("\n[SUCCESS] 2D-to-3D workflow completed.")
        print(f"Final structure: {self.output_dir / 'final_3d.xyz'}")

        return self.atoms


def create_mace_calculator(
    model: str = "medium",
    device: Optional[str] = None,
    dispersion: bool = False,
):
    """Create the MACE-MP calculator used by the workflow."""
    try:
        from mace.calculators import mace_mp
    except ImportError as exc:
        raise ImportError(
            "MACE is not installed. Install it with "
            "'pip install twod2threed[mace]'."
        ) from exc

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"Using MACE model '{model}' on {device.upper()} "
        f"(vdW={'enabled' if dispersion else 'disabled'})."
    )

    return mace_mp(
        model=model,
        device=device,
        default_dtype="float64",
        dispersion=dispersion,
    )
