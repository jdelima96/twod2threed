"""Relax an ASE structure with a machine-learning calculator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS, FIRE, LBFGS

OPTIMIZERS = {"BFGS": BFGS, "LBFGS": LBFGS, "FIRE": FIRE}


@dataclass(frozen=True)
class RelaxationSettings:
    """Settings of a relaxation run, known before the optimizer starts."""

    input_path: Path
    output_path: Path
    atoms: int
    formula: str
    cell: str
    optimizer: str
    fmax: float
    max_steps: int
    model: str | None = None
    device: str | None = None
    default_dtype: str | None = None
    dispersion: bool = False


@dataclass(frozen=True)
class RelaxationResult:
    """Outcome of a relaxation run."""

    settings: RelaxationSettings
    converged: bool
    steps: int
    final_energy: float
    final_fmax: float
    initial_cell_lengths: tuple[float, float, float]
    final_cell_lengths: tuple[float, float, float]
    initial_volume: float
    final_volume: float


def _run_optimizer(
    atoms: Atoms,
    calculator,
    *,
    optimizer: str,
    fmax: float,
    cell: Literal["fixed", "variable"],
    max_steps: int,
    trajectory: str | Path | None,
    logfile: str | Path | None,
) -> tuple[Atoms, bool, int, float]:
    """Validate the inputs and run the optimizer.

    Returns the relaxed atoms, whether the run converged, the number of
    optimizer steps, and the final maximum force norm in eV/Angstrom (for
    ``cell="variable"`` it includes the cell degrees of freedom).
    """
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
    converged = bool(opt.run(fmax=fmax, steps=max_steps))
    final_fmax = float(np.linalg.norm(target.get_forces(), axis=1).max())
    return atoms, converged, int(opt.nsteps), final_fmax


def relax_structure(
    atoms: Atoms,
    calculator,
    *,
    optimizer: str = "LBFGS",
    fmax: float = 0.005,
    cell: Literal["fixed", "variable"] = "fixed",
    max_steps: int = 1000,
    trajectory: str | Path | None = None,
    logfile: str | Path | None = None,
) -> Atoms:
    """Relax positions only, or positions plus all cell degrees of freedom."""
    atoms, _, _, _ = _run_optimizer(
        atoms,
        calculator,
        optimizer=optimizer,
        fmax=fmax,
        cell=cell,
        max_steps=max_steps,
        trajectory=trajectory,
        logfile=logfile,
    )
    return atoms


def relax_file(
    input_path: str | Path,
    calculator,
    output_dir: str | Path = "relaxation",
    *,
    optimizer: str = "LBFGS",
    fmax: float = 0.005,
    cell: Literal["fixed", "variable"] = "fixed",
    max_steps: int = 1000,
    trajectory: str | Path | None = None,
    logfile: str | Path | None = "-",
    model: str | None = None,
    device: str | None = None,
    default_dtype: str | None = None,
    dispersion: bool = False,
    on_start: Callable[[RelaxationSettings], None] | None = None,
) -> RelaxationResult:
    """Read a structure, relax it, and write ``relaxed.xyz`` to ``output_dir``.

    ``model``, ``device``, ``default_dtype`` and ``dispersion`` describe the
    calculator and are only used for reporting. ``on_start`` is called with
    the run settings right before the optimizer starts, so they can be
    printed ahead of the optimizer log. ``logfile="-"`` prints the optimizer
    log to standard output.
    """
    input_path = Path(input_path)
    output_path = Path(output_dir) / "relaxed.xyz"

    atoms = read(input_path)

    settings = RelaxationSettings(
        input_path=input_path,
        output_path=output_path,
        atoms=len(atoms),
        formula=atoms.get_chemical_formula(),
        cell=cell,
        optimizer=optimizer,
        fmax=fmax,
        max_steps=max_steps,
        model=model,
        device=device,
        default_dtype=default_dtype,
        dispersion=dispersion,
    )
    if on_start is not None:
        on_start(settings)

    initial_lengths = tuple(float(x) for x in atoms.cell.lengths())
    initial_volume = float(atoms.get_volume()) if atoms.cell.rank == 3 else 0.0

    atoms, converged, steps, final_fmax = _run_optimizer(
        atoms,
        calculator,
        optimizer=optimizer,
        fmax=fmax,
        cell=cell,
        max_steps=max_steps,
        trajectory=trajectory,
        logfile=logfile,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write(output_path, atoms)

    return RelaxationResult(
        settings=settings,
        converged=converged,
        steps=steps,
        final_energy=float(atoms.get_potential_energy()),
        final_fmax=final_fmax,
        initial_cell_lengths=initial_lengths,
        final_cell_lengths=tuple(float(x) for x in atoms.cell.lengths()),
        initial_volume=initial_volume,
        final_volume=float(atoms.get_volume()) if atoms.cell.rank == 3 else 0.0,
    )


def format_relax_settings(settings: RelaxationSettings) -> str:
    """Format the relaxation settings for terminal output."""
    if settings.cell == "fixed":
        mode = "Atomic positions only"
    else:
        mode = "Atomic positions and cell parameters"

    lines = [
        "\nStructure relaxation",
        "--------------------",
        f"Input structure:       {settings.input_path}",
        f"Atoms:                 {settings.atoms} ({settings.formula})",
        f"Mode:                  {mode}",
        f"vdW:                   {'enabled' if settings.dispersion else 'disabled'}",
        f"Optimizer:             {settings.optimizer}",
        f"fmax:                  {settings.fmax} eV/Å",
        f"Max steps:             {settings.max_steps}",
    ]
    if settings.model is not None:
        lines.append(f"MACE model:            {settings.model}")
    if settings.device is not None:
        device = settings.device
        if settings.default_dtype is not None:
            device = f"{device} ({settings.default_dtype})"
        lines.append(f"Device:                {device}")
    lines.append(f"Output:                {settings.output_path}")
    return "\n".join(lines) + "\n"


def format_relax_result(result: RelaxationResult) -> str:
    """Format a relaxation result for terminal output."""

    def _fmt(values) -> str:
        return ", ".join(f"{value:.2f}" for value in values)

    lines = [
        f"\nStructure relaxed and saved to {result.settings.output_path}",
        "",
        "Relaxation summary",
        "------------------",
        f"Converged:             {result.converged}",
        f"Steps:                 {result.steps}",
        f"Final energy:          {result.final_energy:.5f} eV",
        f"Final fmax:            {result.final_fmax:.5f} eV/Å",
    ]
    if result.settings.cell == "variable":
        lines += [
            f"Initial cell lengths:  {_fmt(result.initial_cell_lengths)} (Å)",
            f"Final cell lengths:    {_fmt(result.final_cell_lengths)} (Å)",
            f"Initial volume:        {result.initial_volume:.3f} Å³",
            f"Final volume:          {result.final_volume:.3f} Å³",
        ]
    if not result.converged:
        lines += [
            "",
            f"WARNING: not converged within {result.settings.max_steps} steps "
            f"(fmax target {result.settings.fmax} eV/Å).",
        ]
    return "\n".join(lines)
