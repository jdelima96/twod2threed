"""Relax an ASE structure with a machine-learning calculator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS, FIRE, LBFGS

OPTIMIZERS = {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}


def relax_structure(
    atoms: Atoms,
    calculator,
    *,
    optimizer: str = "LBFGS",
    fmax: float = 0.05,
    cell: Literal["fixed", "variable"] = "fixed",
    max_steps: int = 1000,
    trajectory: str | Path | None = None,
    logfile: str | Path | None = None,
) -> Atoms:
    """Relax positions only, or positions plus all cell degrees of freedom."""
    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {optimizer!r}; choose from {tuple(OPTIMIZERS)}.")
    if fmax <= 0:
        raise ValueError("fmax must be greater than zero.")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")
    if cell not in {"fixed", "variable"}:
        raise ValueError("cell must be 'fixed' or 'variable'.")

    atoms.calc = calculator
    target = FrechetCellFilter(atoms) if cell == "variable" else atoms
    optimizer_class = OPTIMIZERS[optimizer]
    opt = optimizer_class(
        target,
        trajectory=str(trajectory) if trajectory is not None else None,
        logfile=str(logfile) if logfile is not None else None,
    )
    opt.run(fmax=fmax, steps=max_steps)
    return atoms
