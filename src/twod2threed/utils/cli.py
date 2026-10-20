"""Command-line interface for the ``twod2threed utils`` modes.

Modes: ``stack``, ``cells``, ``compare`` and ``relax``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .._cli_common import (
    add_mace_arguments,
    parse_frame,
    warn_if_cpu,
)


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``utils`` command and its subcommands."""

    utils = subparsers.add_parser(
        "utils",
        help="Build, analyze, compare and relax structures.",
        description="Structure utilities.",
    )

    utils_subparsers = utils.add_subparsers(
        dest="utils_command",
        required=True,
    )

    _add_unit_cell_parser(utils_subparsers)
    _add_compare_parser(utils_subparsers)
    _add_relax_parser(utils_subparsers)
    _add_stack_parser(utils_subparsers)


# --------------------------------------------------------------------------
# stack
# --------------------------------------------------------------------------

def _add_stack_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the layer stacking command."""

    stack = subparsers.add_parser(
        "stack",
        help="Build a stacked structure from a single layer.",
        description=(
            "Stack copies of a layer along a lattice vector, with optional "
            "per-layer rotations and lateral shifts. The output can be used "
            "as input for 'twod2threed workflow'."
        ),
    )

    stack.add_argument(
        "input",
        help="Input layer structure readable by ASE.",
    )
    stack.add_argument(
        "-o",
        "--output",
        default="stacked.xyz",
        help=(
            "Output structure file; the format is inferred from the "
            "extension (e.g. .xyz, .cif)."
        ),
    )
    stack.add_argument(
        "-n",
        "--num-layers",
        type=int,
        default=2,
        help="Number of layers to stack.",
    )
    stack.add_argument(
        "-d",
        "--separation",
        type=float,
        default=3.0,
        help=(
            "Empty gap between the outermost atomic planes of consecutive "
            "layers in Angstrom."
        ),
    )
    stack.add_argument(
        "--axis",
        choices=["a", "b", "c"],
        default="c",
        help="Lattice vector used for stacking.",
    )
    stack.add_argument(
        "--center",
        action="store_true",
        help="Center the stacked structure in the cell along the stacking axis.",
    )
    stack.add_argument(
        "--rotations",
        type=_float_list,
        nargs="+",
        default=None,
        metavar="DEG",
        help=(
            "Rotation in degrees about the stacking direction for each "
            "layer after the first (num_layers - 1 values), given as a "
            "space- or comma-separated list, e.g. '--rotations 0 30' or "
            "'--rotations 0,30'. Each angle is relative to the first layer."
        ),
    )
    stack.add_argument(
        "--shifts",
        type=_float_pair,
        nargs="+",
        default=None,
        metavar="F1,F2",
        help=(
            "Fractional lateral shift of each layer after the first "
            "(num_layers - 1 pairs), given as comma-separated pairs along "
            "the two lattice vectors perpendicular to the stacking axis, "
            "e.g. '--shifts 0,0 0.3333,0.3333'. Each shift is relative to "
            "the first layer, not cumulative."
        ),
    )
    stack.add_argument(
        "--frame",
        default="0",
        help="Frame index for multi-structure input files.",
    )

    stack.set_defaults(handler=_run_stack)


def _float_list(value: str) -> list[float]:
    """Parse a comma-separated list of floats, e.g. ``"0,30"``."""
    try:
        return [float(item) for item in value.split(",") if item.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid number list: {value!r}"
        ) from None


def _float_pair(value: str) -> tuple[float, float]:
    """Parse a comma-separated pair of floats, e.g. ``"0.333,0.333"``."""
    try:
        parts = [float(item) for item in value.split(",")]
    except ValueError:
        parts = []
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"invalid shift {value!r}; expected a pair like 0.3333,0.3333"
        )
    return parts[0], parts[1]


def _run_stack(args: argparse.Namespace) -> None:
    """Run the stacking mode."""
    from .stacking import format_stack_result, stack_structure

    rotations = (
        [angle for group in args.rotations for angle in group]
        if args.rotations is not None
        else None
    )

    result = stack_structure(
        args.input,
        args.output,
        num_layers=args.num_layers,
        separation=args.separation,
        axis=args.axis,
        center=args.center,
        rotations=rotations,
        frac_shifts=args.shifts,
        frame=parse_frame(args.frame),
    )
    print(format_stack_result(result))


# --------------------------------------------------------------------------
# cells
# --------------------------------------------------------------------------

def _add_unit_cell_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the cells generation command."""

    unit_cell = subparsers.add_parser(
        "cells",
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

    unit_cell.set_defaults(handler=_run_unit_cell)


def _run_unit_cell(args: argparse.Namespace) -> None:
    """Run the cells mode."""
    from .symmetry import format_unit_cell_result, generate_unit_cells

    result = generate_unit_cells(
        args.input,
        output_dir=args.output_dir,
        symprec=args.symprec,
        angle_tolerance=args.angle_tolerance,
        frame=parse_frame(args.frame),
    )
    print(format_unit_cell_result(result))


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------

def _add_compare_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the structure comparison command."""

    compare = subparsers.add_parser(
        "compare",
        help=(
            "Compare a structure with another structure file or with the "
            "Materials Project database."
        ),
        description=(
            "Compare two structures using Pymatgen StructureMatcher. If "
            "STRUCTURE_2 is 'MP' (or omitted), STRUCTURE_1 is compared with "
            "the Materials Project database instead, stopping at the first "
            "match and reporting its material ID."
        ),
    )
       
    compare.add_argument(
        "structure_1",
        help="First structure.",
    )
    compare.add_argument(
        "structure_2",
        nargs="?",
        default=None,
        help=(
            "Second structure file, or 'MP' to search the Materials Project "
            "(also the behavior when omitted)."
        ),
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
    compare.add_argument(
        "--symprec",
        type=float,
        default=1.0e-2,
        help="Symmetry tolerance in Angstrom for the reported space groups.",
    )
    compare.add_argument(
        "--sym-angle-tol",
        type=float,
        default=5.0,
        help="Symmetry angle tolerance in degrees for the reported space groups.",
    )
    compare.add_argument(
        "--api-key",
        default=None,
        help=(
            "Materials Project API key. Defaults to the MP_API_KEY "
            "environment variable, which is safer than passing the key "
            "on the command line."
        ),
    )
    compare.add_argument(
        "--mp-filter",
        choices=["formula", "chemsys"],
        default="formula",
        help=(
            "Materials Project candidates: entries with the same reduced "
            "formula ('formula') or with the same set of elements "
            "('chemsys')."
        ),
    )
    compare.add_argument(
        "--download-dir",
        default=".",
        help=(
            "Directory where the matching Materials Project structure is "
            "saved as <formula>_<material_id>_<cell_type>.cif, e.g. "
            "C_mp-66_primitive.cif (default: current directory)."
        ),
    )
    compare.add_argument(
        "--no-download",
        action="store_true",
        help="Do not save the matching Materials Project structure.",
    )

    compare.set_defaults(handler=_run_compare)


def _run_compare(args: argparse.Namespace) -> None:
    """Run the compare mode; exit with status 1 when there is no match."""
    from .matching import (
        compare_structures,
        compare_with_materials_project,
        format_match_result,
        format_mp_match_result,
    )

    use_mp = args.structure_2 is None or args.structure_2.upper() == "MP"

    if use_mp:
        try:
            mp_result = compare_with_materials_project(
                args.structure_1,
                api_key=args.api_key,
                mp_filter=args.mp_filter,
                ltol=args.ltol,
                stol=args.stol,
                angle_tol=args.angle_tol,
                symprec=args.symprec,
                sym_angle_tol=args.sym_angle_tol,
                download_dir=None if args.no_download else args.download_dir,
            )
        except (ValueError, ImportError) as exc:
            raise SystemExit(f"error: {exc}") from None
        print(format_mp_match_result(mp_result))
        matched = mp_result.match
    else:
        result = compare_structures(
            args.structure_1,
            args.structure_2,
            ltol=args.ltol,
            stol=args.stol,
            angle_tol=args.angle_tol,
            symprec=args.symprec,
            sym_angle_tol=args.sym_angle_tol,
        )
        print(format_match_result(result))
        matched = result.match

    if not matched:
        raise SystemExit(1)


# --------------------------------------------------------------------------
# relax
# --------------------------------------------------------------------------

def _add_relax_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Add the relaxation command."""

    relax = subparsers.add_parser(
        "relax",
        help="Relax the atomic positions and/or cell parameters of a structure.",
        description=(
            "Relax the atomic positions and/or cell "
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
        default=0.005,
        help="Force convergence threshold in eV/Å.",
    )

    add_mace_arguments(relax)

    relax.add_argument(
        "--cell",
        choices=("fixed", "variable"),
        default="fixed",
        help="Relax positions only or positions and cell.",
    )
    relax.add_argument(
        "--output-dir",
        help="Output dir path.",
        default="relaxation",
    )
    relax.add_argument(
        "--trajectory",
        help="Optional optimizer trajectory path.",
    )
    relax.add_argument(
        "--logfile",
        default="-",
        help=(
            "Optimizer log file. The default, '-', prints the optimizer "
            "log to standard output together with the rest of the output."
        ),
    )
    relax.add_argument(
        "--max-steps",
        type=int,
        default=1000,
    )

    relax.set_defaults(handler=_run_relax)

def _run_relax(args: argparse.Namespace) -> None:
    """Run the relax mode."""
    from ..workflow.workflow import create_mace_calculator
    from .relaxation import (
        format_relax_result,
        format_relax_settings,
        relax_file,
    )

    warn_if_cpu(args.device)

    calculator = create_mace_calculator(
        model=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
        dispersion=args.dispersion,
    )

    result = relax_file(
        args.input,
        calculator,
        args.output_dir,
        optimizer=args.optimizer,
        fmax=args.fmax,
        cell=args.cell,
        max_steps=args.max_steps,
        trajectory=args.trajectory,
        logfile=args.logfile,
        model=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
        dispersion=args.dispersion,
        on_start=lambda settings: print(format_relax_settings(settings)),
    )
    print(format_relax_result(result))