# 2DTo3D

<!-- Dark mode logo -->
<img src="logo.png" alt="Dark Logo" width="250">

A simple Python workflow for transforming layered 2D structures into
covalently bonded 3D structures using ASE and machine-learning interatomic
potentials such as MACE.

The workflow is designed around a gradual structural transformation:

```text
2D structure
     |
     v
Optional 2D relaxation
     |
     v
Layer stacking
     |
     v
Stacked-structure relaxation
     |
     v
In-plane strain
     |
     v
Relaxation
     |
     v
Progressive z compression
     |
     v
Relaxation at each compression step
     |
     v
Final variable-cell relaxation
     |
     v
3D structure
```

## Installation

Create an environment and install the package:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[mace]"
```

For CUDA-enabled PyTorch/MACE installations, install the appropriate PyTorch
version for your system before installing MACE if necessary.

## Python usage

```python
from twod2threed import TwoDTo3DWorkflow
from twod2threed.workflow import create_mace_calculator

calculator = create_mace_calculator(
    model="medium",
)

workflow = TwoDTo3DWorkflow.from_file(
    "graphene.xyz",
    calculator,
    num_layers=4,
    layer_separation=3.35,
    stacking_axis="c",
    lateral_strain=0.99,
    z_compression=0.10,
    compression_steps=30,
    compression_mode="fixed",
    optimizer="LBFGS",
    fmax=0.05,
    relax_initial=True,
    output_dir="results",
)

final_atoms = workflow.run()
```

## Command line

After installation:

```bash
twod2threed graphene.xyz \
    --num-layers 4 \
    --separation 3.35 \
    --lateral-strain 0.99 \
    --z-compression 0.10 \
    --steps 30 \
    --compression-mode fixed \
    --optimizer LBFGS \
    --fmax 0.05 \
    --output-dir results
```

Run:

```bash
twod2threed --help
```

to see all available options.

## Workflow stages

### 1. Initial 2D relaxation

By default, the input structure is relaxed before stacking. This is useful
when the input geometry is experimental, approximate, or has not previously
been optimized with the selected MLIP.

Use:

```bash
--skip-initial-relaxation
```

to skip this stage.

### 2. Layer stacking

The input layer is copied `N` times along the selected lattice vector.

### 3. Stacked relaxation

The stacked structure is relaxed before applying the additional in-plane
strain.

### 4. In-plane strain

The first two lattice vectors are scaled by the specified factor. Atomic
positions are scaled proportionally with the cell.

For example:

```text
0.99 = 1% compression
1.00 = no strain
1.01 = 1% expansion
```

### 5. Progressive z compression

The third lattice vector is reduced step by step. Atomic Cartesian positions
are kept fixed while the cell is compressed, and the structure is relaxed
after every step. Two stopping modes are available.

#### Fixed-step mode

The original behavior is preserved with:

```python
compression_mode="fixed"
compression_steps=30
```

The workflow always performs the requested number of compression steps.

#### Automatic bond-detection mode

The compression can instead stop automatically when new covalent bonds with a
significant component along the stacking direction are detected:

```python
compression_mode="auto"
compression_steps=100
bond_tolerance=1.10
bond_persistence=2
max_z_compression=6.0
```

The bond criterion uses ASE covalent radii together with the ASE neighbor-list
routine. A candidate bond is considered when the interatomic distance is below
`bond_tolerance` times the sum of the two covalent radii and the bond vector has
a sufficiently large projection along the stacking direction. Only bonds that
were not already present before compression are counted as newly formed.

To avoid stopping because of a transient close contact, the same set of new
bonds must persist for `bond_persistence` consecutive compression steps. The
`compression_steps` value remains a maximum number of steps, while
`max_z_compression` provides an additional safety limit on the total cell
compression.

For example, from the command line:

```bash
twod2threed graphene.xyz \
    --num-layers 4 \
    --separation 3.35 \
    --lateral-strain 0.99 \
    --z-compression 0.10 \
    --steps 100 \
    --compression-mode auto \
    --bond-tolerance 1.10 \
    --bond-persistence 2 \
    --max-z-compression 6.0 \
    --output-dir results
```

A useful practical strategy is to keep a relatively large `--steps` value as
a computational safety limit and let the bond criterion determine the actual
stopping point.

### 6. Final relaxation

After the compression sequence, an `ExpCellFilter` is used for a final
variable-cell optimization. Both atomic positions and cell degrees of freedom
are therefore allowed to relax.

## Output files

A typical run creates:

```text
results/
├── initial_relaxation.traj
├── relaxed_2d.xyz
├── stacked.xyz
├── stacked_relaxation.traj
├── relaxed_stacked.xyz
├── strained.xyz
├── strained_relaxation.traj
├── relaxed_strained.xyz
├── trajectory.xyz
├── compressed.xyz
├── final_relaxation.traj
├── final_3d.xyz
└── final_cell.dat
```

The most important final structure is:

```text
results/final_3d.xyz
```

## Automatic compression criterion

The automatic mode is intentionally based on local bond formation rather than
on a full topological classification of the final structure. Detecting one or
more persistent interlayer covalent bonds is used as the practical trigger to
stop compression; the final variable-cell relaxation is then responsible for
obtaining the relaxed 3D geometry. The maximum-step and maximum-compression
limits remain available as safeguards against excessive compression.

## Development

Install development dependencies:

```bash
pip install -e ".[mace,dev]"
```

Run the tests:

```bash
pytest
```

## License

MIT.
