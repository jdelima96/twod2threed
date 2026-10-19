"""Command-line interface for the ``twod2threed workflow`` mode."""

from __future__ import annotations

import argparse

from .._cli_common import add_mace_arguments, parse_frame, warn_if_cpu


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``workflow`` command and its arguments."""

    workflow = subparsers.add_parser(
        "workflow",
        help="Compress a layered (stacked) structure into a 3D structure.",
        description=(
            "Take an already stacked structure (e.g. built with "
            "'twod2threed utils stack'), optionally relax it, and compress "
            "it along the stacking direction using MACE and ASE."
        ),
    )

    workflow.add_argument(
        "input",
        help="Input stacked structure readable by ASE.",
    )
    workflow.add_argument(
        "-o",
        "--output-dir",
        default="results",
        help="Directory for workflow outputs.",
    )
    workflow.add_argument(
        "--frame",
        default="-1",
        help="Frame index for multi-structure input files (default: last).",
    )
    workflow.add_argument(
        "--relax",
        choices=["none", "positions", "cell"],
        default="positions",
        help=(
            "Initial relaxation of the input structure: 'none' skips it, "
            "'positions' relaxes atomic positions only, 'cell' relaxes "
            "atomic positions and lattice vectors."
        ),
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
        "--stack-bond-cosine",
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
        "--max-compression",
        type=float,
        default=None,
        help=(
            "Maximum total cell compression along the stacking direction in Angstrom for auto mode; "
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
    add_mace_arguments(workflow)
    workflow.add_argument(
        "--no-history",
        action="store_true",
        help="Do not save the intermediate compression trajectory.",
    )

    workflow.set_defaults(handler=_run_workflow)


def _run_workflow(args: argparse.Namespace) -> None:
    """Run the 2D-to-3D workflow."""
    from .workflow import TwoDTo3DWorkflow, create_mace_calculator

    warn_if_cpu(args.device)

    calculator = create_mace_calculator(
        model=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
        dispersion=args.dispersion,
    )

    workflow = TwoDTo3DWorkflow.from_file(
        args.input,
        calculator,
        frame=parse_frame(args.frame),
        relax_mode=args.relax,
        biaxial_strain=args.biaxial_strain,
        compression_rate=args.compression_rate,
        compression_steps=args.steps,
        compression_mode=args.compression_mode,
        bond_tolerance=args.bond_tolerance,
        z_bond_cosine=args.stack_bond_cosine,
        bond_persistence=args.bond_persistence,
        max_z_compression=args.max_compression,
        optimizer=args.optimizer,
        fmax=args.fmax,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        save_intermediate=not args.no_history,
    )

    workflow.run()
