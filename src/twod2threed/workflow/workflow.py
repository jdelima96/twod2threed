"""Main 2D-to-3D structural transformation workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.data import covalent_radii
from ase.filters import ExpCellFilter
from ase.io import read, write
from ase.neighborlist import neighbor_list
from ase.optimize import BFGS, FIRE, LBFGS

from ..utils.relaxation import relax_structure

OPTIMIZERS = {
    "BFGS": BFGS,
    "LBFGS": LBFGS,
    "FIRE": FIRE,
}

RELAX_MODES = ("none", "positions", "cell")


class TwoDTo3DWorkflow:
    """
    Transform a 2D structure into a covalently bonded 3D structure.

    The input is an already stacked (layered) structure, built with
    ``twod2threed utils stack`` or by any other means.

    The workflow is:

    1. Read the layered structure.
    2. Optionally relax it (``relax_mode``): atomic positions only,
       positions plus lattice vectors, or skip the relaxation.
    3. Apply in-plane strain.
    4. Relax under the imposed in-plane strain.
    5. Compress the structure progressively along z, relaxing at each step.
       Compression can stop after a fixed number of steps or automatically
       when new interlayer covalent bonds are detected.
    6. Perform a final variable-cell relaxation of positions and cell.
    7. Save the final structure and intermediate trajectory.
    """

    def __init__(
        self,
        atoms: Atoms,
        calculator,
        *,
        relax_mode: str = "positions",
        biaxial_strain: float = 1.0,
        compression_rate: float = 0.1,
        compression_steps: int = 30,
        compression_mode: str = "fixed",
        bond_tolerance: float = 1.10,
        z_bond_cosine: float = 0.50,
        bond_persistence: int = 2,
        max_z_compression: float | None = None,
        optimizer: str = "LBFGS",
        fmax: float = 0.05,
        max_steps: int = 1000,
        output_dir: str | Path = "results",
        save_intermediate: bool = True,
    ):
        if optimizer not in OPTIMIZERS:
            raise ValueError(
                f"Unknown optimizer '{optimizer}'. "
                f"Choose from: {', '.join(OPTIMIZERS)}."
            )
        if relax_mode not in RELAX_MODES:
            raise ValueError(
                f"Unknown relax_mode '{relax_mode}'. "
                f"Choose from: {', '.join(RELAX_MODES)}."
            )
        if len(atoms) == 0:
            raise ValueError("The input structure must contain at least one atom.")
        if abs(atoms.cell.volume) < 1e-8:
            raise ValueError(
                "The input structure must have a valid, non-zero cell volume."
            )
        if compression_rate <= 0:
            raise ValueError("compression_rate must be positive.")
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
            and max_z_compression < compression_rate
        ):
            raise ValueError(
                "max_z_compression must be at least one compression_rate step."
            )
        if fmax <= 0:
            raise ValueError("fmax must be positive.")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        self.atoms = atoms.copy()
        self.calculator = calculator

        self.relax_mode = relax_mode

        self.biaxial_strain = biaxial_strain
        self.compression_rate = compression_rate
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

        self.output_dir = Path(output_dir)
        self.save_intermediate = save_intermediate
        self.history_file = self.output_dir / "trajectory.xyz"

        # Remove per-atom calculated properties inherited from the input file.
        for key in ("forces", "momenta", "velocities"):
            if key in self.atoms.arrays:
                del self.atoms.arrays[key]

        self.atoms.calc = self.calculator

    @classmethod
    def from_file(
        cls,
        input_file: str | Path,
        calculator,
        frame: int | str = -1,
        **kwargs,
    ):
        """Create a workflow directly from an ASE-readable structure file.

        ``frame`` selects the frame of multi-structure files; the default
        (the last frame) matches the ASE default.
        """
        atoms = read(input_file, index=frame)
        return cls(atoms, calculator, **kwargs)

    def _relax(
        self,
        atoms: Atoms | None = None,
        *,
        variable_cell: bool = False,
        trajectory: str | Path | None = None,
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

    def relax_input_structure(self) -> None:
        """Optionally relax the input structure before the workflow starts.

        ``relax_mode`` selects what is relaxed:

        - ``"none"``: skip the relaxation.
        - ``"positions"``: relax atomic positions at fixed cell.
        - ``"cell"``: relax atomic positions and all lattice-vector
          degrees of freedom.
        """
        if self.relax_mode == "none":
            print("\n--- Skipping Initial Relaxation of the Input Structure ---")
            return

        if self.relax_mode == "positions":
            print("\n--- Initial Relaxation (atomic positions only) ---")
            cell = "fixed"
        else:
            print("\n--- Initial Relaxation (atomic positions and lattice vectors) ---")
            cell = "variable"

        self.atoms = relax_structure(
            self.atoms,
            self.calculator,
            optimizer=self.optimizer_name,
            fmax=self.fmax,
            cell=cell,
            max_steps=self.max_steps,
            logfile="-",
        )
        self._save("relaxed_input.xyz")

    def apply_lateral_strain(self) -> None:
        """Scale the first two lattice vectors by the requested factor."""
        print(
            f"\n--- Applying In-Plane Strain "
            f"(XY scaling factor: {self.biaxial_strain:.3f}) ---"
        )

        cell = self.atoms.get_cell().copy()
        cell[0] *= self.biaxial_strain
        cell[1] *= self.biaxial_strain

        self.atoms.set_cell(cell, scale_atoms=True)
        self._save("strained.xyz")

    def relax_under_lateral_strain(self) -> None:
        """Relax atomic positions while keeping the strained cell fixed."""
        print("\n--- Relaxation Under In-Plane Strain ---")
        #self._relax(trajectory=self.output_dir / "strained_relaxation.traj")
        self._relax() 
        self._save("relaxed_strained.xyz")

    def _covalent_bonds(self, atoms: Atoms | None = None) -> set[tuple[int, int]]:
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
                f"-{self.compression_rate:.4f} Å"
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
                    np.floor(self.max_z_compression / self.compression_rate)
                )

        stop_reason = "maximum number of compression steps reached"

        for step in range(1, max_steps + 1):
            cell = self.atoms.get_cell().copy()
            cell[2] = cell[2] - (
                self.compression_rate * cell[2] / np.linalg.norm(cell[2])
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
                f"Z length: {z_length:.3f} Å | "
                f"Compression: {compressed_amount:.3f} Å | "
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
                    f"({self.max_z_compression:.3f} Å)"
                )

        print(f"Compression stopped: {stop_reason}.")
        self._save("compressed.xyz")

    def final_relaxation(self) -> None:
        """Perform the final variable-cell relaxation of positions and cell."""
        print("\n--- Final Variable-Cell Relaxation ---")

        self._relax(
            variable_cell=True,
            #trajectory=self.output_dir / "final_relaxation.traj",
        )
        self._save("final_3d.xyz")

        # np.savetxt(
        #     self.output_dir / "final_cell.dat",
        #     self.atoms.get_cell(),
        #     fmt="%.10f",
        # )

    def _save(self, filename: str) -> None:
        """Save the current structure in the workflow output directory."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        write(self.output_dir / filename, self.atoms)

    def run(self) -> Atoms:
        """Run the complete 2D-to-3D workflow on the input layered structure."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.relax_input_structure()

        if not np.isclose(self.biaxial_strain, 1.0):
            self.apply_lateral_strain()
            self.relax_under_lateral_strain()
        else:
            print("\n--- No In-Plane Strain Applied ---")

        self.compress_z()
        self.final_relaxation()

        print("\nWorkflow completed.")
        print(f"Final structure: {self.output_dir / 'final_3d.xyz'}")

        return self.atoms


def create_mace_calculator(
    model: str = "medium",
    device: str | None = None,
    dispersion: bool = False,
    default_dtype: str = "float64"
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
        default_dtype=default_dtype,
        dispersion=dispersion,
    )
