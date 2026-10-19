"""Argument definitions and helpers shared by the command-line interfaces."""

from __future__ import annotations

import argparse

CPU_WARNING = (
    "\nWARNING: Running on CPU. Due to differences in floating-point operations "
    "and linearity between hardware architectures, CPU results may "
    "deviate slightly from CUDA-generated structural relaxations. "
    "CUDA is highly recommended for production runs.\n"
)


def default_device() -> str:
    """Return ``"cuda"`` when available, otherwise ``"cpu"``."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def add_mace_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the MACE calculator arguments (model, device, dtype, dispersion)."""
    parser.add_argument(
        "--model",
        choices=["small", "medium", "large"],
        default="medium",
        help="MACE-MP model size.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=default_device(),
        help="Compute device. Defaults to CUDA when available.",
    )
    parser.add_argument(
        "--default-dtype",
        choices=["float32", "float64"],
        default="float64",
        help="Default floating-point precision for MACE calculations.",
    )
    parser.add_argument(
        "--dispersion",
        action="store_true",
        help="Include dispersion correction in the MACE calculator.",
    )


def warn_if_cpu(device: str) -> None:
    """Print the CPU reproducibility warning when running on CPU."""
    if device == "cpu":
        print(CPU_WARNING)


def parse_frame(value: str) -> int | str:
    """Convert a frame argument to an integer when possible."""
    try:
        return int(value)
    except ValueError:
        return value
