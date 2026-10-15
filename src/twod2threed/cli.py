"""Command-line interface for 2DTo3D."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from twod2threed import __version__

from .utils.matching import compare_structures, format_match_result
from .utils.symmetry import format_unit_cell_result, generate_unit_cells
from .workflow.workflow import TwoDTo3DWorkflow, create_mace_calculator


def build_parser() -> argparse.ArgumentParser:
    """Build the main command-line argument parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Transform layered 2D structures into 3D structures "
            "and perform structure analysis."
        )
    )
    
    parser.add_argument(
    "-v", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="show the version of the package and exit."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    _add_workflow_parser(subparsers)
    _add_utils_parser(subparsers)

    return parser

def _add_workflow_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the workflow subcommand and its arguments."""

    workflow = subparsers.add_parser(
        "workflow",
        help="Transform a layered 2D structure into a 3D structure.",
        description=(
            "Transform a layered 2D structure into a 3D structure "
            "using MACE and ASE."
        ),
    )

    workflow.add_argument(
        "input",
        help="Input 2D structure readable by ASE.",
    )
    workflow.add_argument(
        "-o",
        "--output-dir",
        default="results",
        help="Directory for workflow outputs.",
    )
    workflow.add_argument(
        "-n",
        "--num-layers",
        type=int,
        default=2,
        help="Number of layers to stack.",
    )
    workflow.add_argument(
        "-d",
        "--separation",
        type=float,
        default=3.0,
        help="Initial separation between layers in Angstrom.",
    )
    workflow.add_argument(
        "--axis",
        choices=["a", "b", "c"],
        default="c",
        help="Lattice vector used for stacking.",
    )
    workflow.add_argument(
        "--center-stack",
        action="store_true",
        help="Center the stacked structure in the cell.",
    )
    workflow.add_argument(
        "--biaxial-strain",
        type=float,
        default=0.99,
        help="Scaling factor applied to the first two lattice vectors.",
    )
    workflow.add_argument(
        "--compression-rate",
        type=float,
        default=0.10,
        help=(
            "Reduction in the z-cell length per compression step "
            "in Angstrom."
        ),
    )
    workflow.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Maximum number of z-compression steps.",
    )
    workflow.add_argument(
        "--compression-mode",
        choices=["fixed", "auto"],
        default="fixed",
        help=(
            "Compression stopping criterion: fixed number of steps "
            "or automatic bond detection."
        ),
    )
    workflow.add_argument(
        "--bond-tolerance",
        type=float,
        default=1.00,
        help=(
            "Multiplier applied to ASE covalent radii when detecting bonds."
        ),
    )
    workflow.add_argument(
        "--z-bond-cosine",
        type=float,
        default=0.50,
        help=(
            "Minimum absolute bond-vector projection along the "
            "stacking direction."
        ),
    )
    workflow.add_argument(
        "--bond-persistence",
        type=int,
        default=5,
        help=(
            "Consecutive compression steps required to confirm "
            "new bonds in auto mode."
        ),
    )
    workflow.add_argument(
        "--max-z-compression",
        type=float,
        default=None,
        help=(
            "Maximum total z compression in Angstrom for auto mode; "
            "defaults to the --steps limit."
        ),
    )
    workflow.add_argument(
        "--optimizer",
        choices=["BFGS", "LBFGS", "FIRE"],
        default="LBFGS",
        help="ASE geometry optimizer.",
    )
    workflow.add_argument(
        "--fmax",
        type=float,
        default=0.005,
        help="Force convergence threshold in eV/Angstrom.",
    )
    workflow.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum optimizer steps per relaxation.",
    )
    workflow.add_argument(
        "--skip-initial-relaxation",
        action="store_true",
        help="Do not relax the isolated 2D structure before stacking.",
    )
    workflow.add_argument(
        "--model",
        choices=["small", "medium", "large"],
        default="medium",
        help="MACE-MP model size.",
    )
    workflow.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device. Defaults to CUDA when available.",
    )
    workflow.add_argument(
        "--default-dtype",
        choices=["float32", "float64"],
        default="float64",
        help="Default floating-point precision for MACE calculations.",
    )
    workflow.add_argument(
        "--dispersion",
        action="store_true",
        help="Include dispersion correction in the MACE calculator.",
    )
    workflow.add_argument(
        "--no-history",
        action="store_true",
        help="Do not save the intermediate compression trajectory.",
    )


def _add_utils_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the structure analysis subcommands."""

    utils = subparsers.add_parser(
        "utils",
        help="Analyze and compare structures.",
        description="Structure analysis utilities.",
    )

    utils_subparsers = utils.add_subparsers(
        dest="utils_command",
        required=True,
    )

    _add_unit_cell_parser(utils_subparsers)
    _add_compare_parser(utils_subparsers)
    _add_relax_parser(utils_subparsers)


def _add_unit_cell_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the unit-cell generation command."""

    unit_cell = subparsers.add_parser(
        "unit-cell",
        help="Generate primitive and conventional CIF cells.",
        description=(
            "Generate primitive and conventional unit cells "
            "from an input structure."
        ),
    )

    unit_cell.add_argument(
        "input",
        help="Input structure readable by ASE.",
    )
    unit_cell.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help=(
            "Directory for the converted input CIF and generated "
            "primitive/conventional cells."
        ),
    )
    unit_cell.add_argument(
        "--symprec",
        type=float,
        default=1.0e-2,
        help="Symmetry tolerance in Angstrom.",
    )
    unit_cell.add_argument(
        "--angle-tolerance",
        type=float,
        default=5.0,
        help="Symmetry angle tolerance in degrees.",
    )
    unit_cell.add_argument(
        "--frame",
        default="0",
        help="Frame index for multi-structure input files.",
    )


def _add_compare_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the structure comparison command."""

    compare = subparsers.add_parser(
        "compare",
        help="Compare two CIF structures for structural equivalence.",
        description=(
            "Compare two CIF structures using Pymatgen "
            "StructureMatcher."
        ),
    )

    compare.add_argument(
        "structure_1",
        help="First CIF structure.",
    )
    compare.add_argument(
        "structure_2",
        help="Second CIF structure.",
    )
    compare.add_argument(
        "--ltol",
        type=float,
        default=0.2,
        help="Relative lattice-length tolerance.",
    )
    compare.add_argument(
        "--stol",
        type=float,
        default=0.3,
        help="Site tolerance in Angstrom.",
    )
    compare.add_argument(
        "--angle-tol",
        type=float,
        default=5.0,
        help="Lattice-angle tolerance in degrees.",
    )

def _add_relax_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the relaxation command."""

    relax = subparsers.add_parser(
        "relax",
        help="Relax the atomic positions and/or cell parameters of a structure.",
        description=(
            "Relax the atomic positions and/or cell"
            "parameters of a structure using ASE optimizers."
        ),
    )
    
    relax.add_argument(
        "input",
        help="Input structure readable by ASE.",
        )
    relax.add_argument(
        "--optimizer",
        choices=["BFGS", "LBFGS", "FIRE"],
        default="LBFGS",
        help="ASE geometry optimizer.",
        )
    relax.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help="Force convergence threshold in eV/Angstrom.",
        )
    
    relax.add_argument(
        "--model",
        choices=["small", "medium", "large"],
        default="medium",
        help="MACE-MP model size.",
    )
    relax.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device. Defaults to CUDA when available.",
    )
    relax.add_argument(
        "--default-dtype",
        choices=["float32", "float64"],
        default="float64",
        help="Default floating-point precision for MACE calculations.",
    )
    relax.add_argument(
        "--dispersion",
        action="store_true",
        help="Include dispersion correction in the MACE calculator.",
    )
    
    relax.add_argument(
        "--cell",
        choices=("fixed", "variable"),
        default="fixed",
        help="Relax positions only or positions and cell."
        )
    
    relax.add_argument("--output-dir",
                       help="Output dir path.",
                       default="relaxation")
    relax.add_argument("--trajectory",
                       help="Optional optimizer trajectory path.")
    relax.add_argument("--logfile",
                       help="Optional optimizer log path.")
    relax.add_argument("--max-steps",
                       type=int,
                       default=1000)
      
##################################

def _run_workflow(args: argparse.Namespace) -> None:
    """Run the 2D-to-3D workflow."""

    calculator = create_mace_calculator(
        model=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
        dispersion=args.dispersion,
    )

    workflow = TwoDTo3DWorkflow.from_file(
        args.input,
        calculator,
        num_layers=args.num_layers,
        layer_separation=args.separation,
        stacking_axis=args.axis,
        center_stack=args.center_stack,
        biaxial_strain=args.biaxial_strain,
        compression_rate=args.compression_rate,
        compression_steps=args.steps,
        compression_mode=args.compression_mode,
        bond_tolerance=args.bond_tolerance,
        z_bond_cosine=args.z_bond_cosine,
        bond_persistence=args.bond_persistence,
        max_z_compression=args.max_z_compression,
        optimizer=args.optimizer,
        fmax=args.fmax,
        max_steps=args.max_steps,
        relax_initial=not args.skip_initial_relaxation,
        output_dir=args.output_dir,
        save_intermediate=not args.no_history,
    )

    workflow.run()


def _parse_frame(value: str) -> int | str:
    """Convert a frame argument to an integer when possible."""

    try:
        return int(value)
    except ValueError:
        return value


def main() -> None:
    """Run the command-line interface."""
    
    # print("========================================")
    # print("         2DTo3D package")
    # print("========================================")
    # timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # print(f"\nSection initialized at: {timestamp}\n")
    
    LOGO = r"""
  ____     _ _____    _____     _ 
 |___ \ __| |_   _|__|___ /  __| |
   __) / _` | | |/ _ \ |_ \ / _` |
  / __/ (_| | | | (_) |__) | (_| |
 |_____\__,_| |_|\___/____/ \__,_|                                
    """

    print("========================================")  
    print(LOGO.strip("\n"))
    print("========================================")
    print(f"\n2DTo3D version: {__version__}\n")
   
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "workflow":
        if args.device == "cpu":
            print(
                "\nWARNING: Running on CPU. Due to differences in floating-point operations "
                "and linearity between hardware architectures, CPU results may "
                "deviate slightly from CUDA-generated structural relaxations. "
                "CUDA is highly recommended for production runs.\n"
            )
        _run_workflow(args)
        return

    if args.command == "utils":
        if args.utils_command == "unit-cell":
            result = generate_unit_cells(
                args.input,
                output_dir=args.output_dir,
                symprec=args.symprec,
                angle_tolerance=args.angle_tolerance,
                frame=_parse_frame(args.frame),
            )
            print(format_unit_cell_result(result))
            return

        if args.utils_command == "compare":
            result = compare_structures(
                args.structure_1,
                args.structure_2,
                ltol=args.ltol,
                stol=args.stol,
                angle_tol=args.angle_tol,
            )
            print(format_match_result(result))

            if not result.match:
                raise SystemExit(1)

            return
    
        if args.utils_command == "relax":
            if args.device == "cpu":
                print(
                    "\nWARNING: Running on CPU. Due to differences in floating-point operations "
                    "and linearity between hardware architectures, CPU results may "
                    "deviate slightly from CUDA-generated structural relaxations. "
                    "CUDA is highly recommended for production runs.\n"
                )
                
            from ase.io import read, write

            from .utils.relaxation import relax_structure
    
            input_path = args.input
            #output_path = args.output or f"relaxed_{Path(input_path).stem}.xyz"
            atoms = read(input_path)
            
            calculator = create_mace_calculator(
                    model=args.model,
                    device=args.device,
                    default_dtype=args.default_dtype,
                    dispersion=args.dispersion,
                )
            
            print("-" * 50)
            print("=== Structure Relaxation ===")
                    
            if args.cell == "fixed":
                print("Mode: Atomic positions only")
            else:
                print("Mode: Atomic positions and cell parameters")
            
            relaxed_atoms = relax_structure(
                atoms,
                calculator,
                optimizer=args.optimizer,
                fmax=args.fmax,
                cell=args.cell,
                max_steps=args.max_steps,
                trajectory=args.trajectory,
                logfile=args.logfile,
            )
            
            output_path = Path(args.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            write(output_path / "relaxed.xyz", relaxed_atoms)
            
            print(f"Structure relaxed and saved to {output_path / 'relaxed.xyz'}")
            return

    parser.error("Invalid command.")

if __name__ == "__main__":
    main()