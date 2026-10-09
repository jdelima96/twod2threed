"""Command-line interface for 2DTo3D."""

from __future__ import annotations

import argparse

from .workflow import TwoDTo3DWorkflow, create_mace_calculator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transform a layered 2D structure into a 3D structure using MACE and ASE."
    )

    parser.add_argument("input", help="Input 2D structure readable by ASE.")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="results",
        help="Directory for workflow outputs.",
    )
    parser.add_argument(
        "-n",
        "--num-layers",
        type=int,
        default=2,
        help="Number of layers to stack.",
    )
    parser.add_argument(
        "-d",
        "--separation",
        type=float,
        default=3.0,
        help="Initial separation between layers in Angstrom.",
    )
    parser.add_argument(
        "--axis",
        choices=["a", "b", "c"],
        default="c",
        help="Lattice vector used for stacking.",
    )
    parser.add_argument(
        "--center-stack",
        action="store_true",
        help="Center the stacked structure in the cell.",
    )
    parser.add_argument(
        "--lateral-strain",
        type=float,
        default=0.99,
        help="Scaling factor applied to the first two lattice vectors.",
    )
    parser.add_argument(
        "--z-compression",
        type=float,
        default=0.1,
        help="Reduction in the z-cell length per compression step in Angstrom.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Maximum number of z-compression steps.",
    )
    parser.add_argument(
        "--compression-mode",
        choices=["fixed", "auto"],
        default="fixed",
        help="Compression stopping criterion: fixed number of steps or automatic bond detection.",
    )
    parser.add_argument(
        "--bond-tolerance",
        type=float,
        default=1.10,
        help="Multiplier applied to ASE covalent radii when detecting bonds.",
    )
    parser.add_argument(
        "--z-bond-cosine",
        type=float,
        default=0.50,
        help="Minimum absolute bond-vector projection along the stacking direction.",
    )
    parser.add_argument(
        "--bond-persistence",
        type=int,
        default=2,
        help="Consecutive compression steps required to confirm new bonds in auto mode.",
    )
    parser.add_argument(
        "--max-z-compression",
        type=float,
        default=None,
        help="Maximum total z compression in Angstrom for auto mode; defaults to the --steps limit.",
    )
    parser.add_argument(
        "--optimizer",
        choices=["BFGS", "LBFGS", "FIRE"],
        default="LBFGS",
        help="ASE geometry optimizer.",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help="Force convergence threshold in eV/Angstrom.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Maximum optimizer steps per relaxation.",
    )
    parser.add_argument(
        "--skip-initial-relaxation",
        action="store_true",
        help="Do not relax the isolated 2D structure before stacking.",
    )
    parser.add_argument(
        "--model",
        choices=["small", "medium", "large"],
        default="medium",
        help="MACE-MP model size.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Compute device. Defaults to CUDA when available.",
    )
    parser.add_argument(
        "--dispersion",
        action="store_true",
        help="Include dispersion correction in the MACE calculator.",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Do not save the intermediate compression trajectory.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    calculator = create_mace_calculator(
        model=args.model,
        device=args.device,
        dispersion=args.dispersion,
    )

    workflow = TwoDTo3DWorkflow.from_file(
        args.input,
        calculator,
        num_layers=args.num_layers,
        layer_separation=args.separation,
        stacking_axis=args.axis,
        center_stack=args.center_stack,
        lateral_strain=args.lateral_strain,
        z_compression=args.z_compression,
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


if __name__ == "__main__":
    main()
