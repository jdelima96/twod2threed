"""Example: transform a 2D graphene structure into a 3D structure."""

import torch

from twod2threed import TwoDTo3DWorkflow
from twod2threed.workflow import create_mace_calculator


calculator = create_mace_calculator(
    model="medium",
    device="cuda" if torch.cuda.is_available() else "cpu",
    dispersion=True,
)

workflow = TwoDTo3DWorkflow.from_file(
    "geometry.in",
    calculator,
    num_layers=3,
    layer_separation=2.4,
    stacking_axis="c",
    lateral_strain=0.98,
    z_compression=0.10,
    compression_steps=30,
    optimizer="LBFGS",
    fmax=0.05,
    relax_initial=True,
    output_dir="results",
)

workflow.run()
