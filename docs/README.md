# 2DTo3D

A command-line tool for turning layered 2D structures into covalently bonded 3D structures using
[ASE](https://wiki.fysik.dtu.dk/ase/) and the [MACE-MP](https://github.com/ACEsuit/mace) machine-learning
potential.

The package has two parts:

- `twod2threed utils` builds, analyzes, compares and relaxes structures.
- `twod2threed workflow` takes a stacked structure, optionally relaxes it, and compresses it along the
  stacking direction until the layers bond.

```
twod2threed utils {stack,unit-cell,compare,relax}
twod2threed workflow
```

## Installation

From the repository root:

```bash
pip install .            # core dependencies
pip install ".[mace]"    # plus MACE, required for `relax` and `workflow`
pip install mp-api       # optional, required to compare with the Materials Project
```

Main dependencies: `numpy`, `ase`, `pymatgen`, `torch` and `mace-torch`. A recent ASE is required
(`FrechetCellFilter` needs ASE 3.23 or newer). A CUDA-capable GPU is strongly recommended for production runs.

## Quick start

Build a 3-layer AA stack from a single layer, then compress it into a 3D structure:

```bash
# 1. Stack the layer (AA stacking: no shifts, no rotations)
twod2threed utils stack layer.xyz -n 3 -d 3.0 --center -o stacked.xyz

# 2. Relax the stack (positions only), then compress it along the stacking direction
twod2threed workflow stacked.xyz --relax positions -o results
```

The input of `workflow` can be any structure readable by ASE; it does not have to come from `utils stack`.

## Modes

| Command | Purpose |
|---|---|
| `utils stack` | Stack copies of a layer along a lattice vector, with optional rotations and lateral shifts. |
| `utils unit-cell` | Generate primitive and conventional CIF cells and report the space group. |
| `utils compare` | Test whether two structures are equivalent, or search the Materials Project for a match (Pymatgen `StructureMatcher`). |
| `utils relax` | Relax atomic positions, or positions and cell, with MACE. |
| `workflow` | Optionally relax a stacked structure, apply in-plane strain, compress along z, and do a final variable-cell relaxation. |

Run `twod2threed <mode> --help` for the complete list of options.

## `utils stack`

```bash
twod2threed utils stack INPUT [-o OUTPUT] [-n N] [-d SEP] [--axis {a,b,c}] [--center]
                              [--rotations DEG ...] [--shifts F1,F2 ...] [--frame FRAME]
```

| Option | Default | Description |
|---|---|---|
| `-o, --output` | `stacked.xyz` | Output file. The format is inferred from the extension (`.xyz`, `.cif`, ...). |
| `-n, --num-layers` | `2` | Number of layers. |
| `-d, --separation` | `3.0` | Empty gap in Å between the outermost atomic planes of consecutive layers. |
| `--axis` | `c` | Lattice vector used as the stacking direction. |
| `--center` | off | Center the structure in the cell along the stacking axis. |
| `--rotations` | none | Rotation in degrees about the stacking direction for each layer after the first. |
| `--shifts` | none | Fractional lateral shift of each layer after the first. |
| `--frame` | `0` | Frame index for multi-structure input files. |

The cell length along the stacking axis becomes `num_layers * (thickness + separation)`, so the periodic
image of the first layer is also separated by `separation` from the last layer.

### Examples

AA stacking (the default, no shifts or rotations):

```bash
twod2threed utils stack layer.xyz -n 3 -d 3.0 --center -o stacked_aa.xyz
```

ABC stacking in a hexagonal cell (`a` and `b` at 120°):

```bash
twod2threed utils stack layer.xyz -n 3 -d 3.0 --center \
    --shifts 0.3333333,0.3333333 0.6666667,0.6666667 \
    -o stacked_abc.xyz
```

With rotations (a list, space- or comma-separated):

```bash
twod2threed utils stack layer.xyz -n 3 --rotations 0 30 -o stacked_rot.xyz
```

### Notes on `--rotations` and `--shifts`

- Both need exactly `num_layers - 1` entries, one per layer after the first.
- Each value is relative to the first layer, **not cumulative**. Repeating `1/3,1/3` gives an ABB stack,
  not ABC.
- Shifts are fractions of the two lattice vectors perpendicular to the stacking axis. The shift that
  produces a given stacking (for example Bernal AB) depends on your lattice convention, so check the
  result visually.
- Rotations are applied to the atoms about the stacking direction through the layer's center of geometry,
  and the cell is **not** changed. The result is only periodic if the rotation is commensurate with the
  lattice. A warning is printed when rotations are used.

## `utils unit-cell`

```bash
twod2threed utils unit-cell INPUT [-o OUTPUT_DIR] [--symprec 0.01] [--angle-tolerance 5.0] [--frame 0]
```

Writes `primitive.cif` and `conventional.cif` (and a converted input CIF if the input is not a CIF) and prints
the space group, lattice parameters and angles.

## `utils compare`

```bash
twod2threed utils compare STRUCTURE_1 [STRUCTURE_2 | MP] [--ltol 0.2] [--stol 0.3] [--angle-tol 5.0]
                                                         [--symprec 0.01] [--sym-angle-tol 5.0]
                                                         [--api-key KEY] [--mp-filter {formula,chemsys}]
                                                         [--download-dir DIR] [--no-download]
```

`compare` has two modes, chosen by the second argument.

### Compare two structure files

```bash
twod2threed utils compare relaxation/relaxed.xyz C_mp-66_primitive.cif --ltol 0.2 --stol 0.3 --angle-tol 5
```

Prints the formula, number of atoms, space group, lattice parameters and angles of each structure, then
whether they match.

### Compare with the Materials Project

```bash
export MP_API_KEY=your_api_key
twod2threed utils compare relaxation/relaxed.xyz MP --ltol 0.2 --stol 0.3 --angle-tol 5
```

If `STRUCTURE_2` is `MP` (or omitted), `STRUCTURE_1` is compared with the
[Materials Project](https://next-gen.materialsproject.org/) database:

- The candidates are the entries with the same reduced formula (`--mp-filter formula`, the default) or with the
  same set of elements (`--mp-filter chemsys`).
- Candidates are tested from the most stable to the least stable (energy above hull), and the search **stops at
  the first match**.
- The report shows the Materials Project ID, space group, lattice, energy above hull, and how many candidates
  were checked.
- The matching structure is saved in `--download-dir` (default: the current directory) as
  `<formula>_<material_id>_<cell_type>.cif`, for example `C_mp-66_primitive.cif`. `<cell_type>` is detected
  from the structure returned by the Materials Project (`primitive`, `conventional`, `supercell` or
  `unknown`). Use `--no-download` to skip the download. Use `--no-download` to skip it.
- The match does not depend on the cell choice: `StructureMatcher` reduces both structures to their primitive
  cells before comparing, so a supercell of your structure can still match. The downloaded file is always the
  structure as served by the Materials Project. 

Requirements:

- Install the client with `pip install mp-api`.
- You need a Materials Project API key. Set it in the `MP_API_KEY` environment variable, or pass `--api-key`.
  The environment variable is safer, because a key passed on the command line stays in your shell history.

Notes:

- `StructureMatcher` only matches structures with the same reduced composition, so `--mp-filter chemsys`
  returns the same matches as `formula`; it only downloads more candidates and is slower.
- The Materials Project is queried over the network, so the comparison needs internet access.

### Options and exit status

`--ltol`, `--stol` and `--angle-tol` control the match. `--symprec` and `--sym-angle-tol` only control the
space-group detection that is reported; they do not affect the result.

The exit status is `0` for a match and `1` otherwise (including a missing API key or no match), so it can be
used in scripts.

## `utils relax`

```bash
twod2threed utils relax INPUT [--cell {fixed,variable}] [--optimizer {BFGS,LBFGS,FIRE}] [--fmax 0.05]
                              [--max-steps 1000] [--output-dir relaxation]
                              [--trajectory FILE] [--logfile FILE]
                              [--model {small,medium,large}] [--device {cpu,cuda}]
                              [--default-dtype {float32,float64}] [--dispersion]
```

- `--cell fixed` relaxes atomic positions only.
- `--cell variable` relaxes atomic positions and all lattice-vector degrees of freedom.

The result is written to `<output-dir>/relaxed.xyz`.

By default the optimizer log (step, time, energy, `fmax`) is printed to standard output together with the rest
of the output, so `twod2threed utils relax ... > relaxation.log` captures everything in one file. Use
`--logfile FILE` to send the optimizer log to a separate file instead.

## `workflow`

```bash
twod2threed workflow INPUT [-o results] [--relax {none,positions,cell}] [options]
```

### Pipeline

1. Read the stacked structure (`--frame`, default: the last frame).
2. Optionally relax it (`--relax`).
3. Apply in-plane strain (`--biaxial-strain`) and relax atomic positions at the strained cell.
4. Compress the cell along the stacking direction in steps, relaxing atomic positions at each step.
5. Perform a final variable-cell relaxation of positions and cell.

### Initial relaxation

| `--relax` | Behavior |
|---|---|
| `none` | Skip the initial relaxation. |
| `positions` (default) | Relax atomic positions at fixed cell. |
| `cell` | Relax atomic positions and all lattice-vector degrees of freedom. |

### Compression

The compression direction is the third lattice vector, so the layers must be stacked along `c`.

| Option | Default | Description |
|---|---|---|
| `--biaxial-strain` | `0.99` | Scaling factor applied to the first two lattice vectors. Use `1.0` for no strain. |
| `--compression-rate` | `0.10` | Reduction of the z-cell length per step, in Å. |
| `--steps` | `30` | Maximum number of compression steps. |
| `--compression-mode` | `fixed` | `fixed` runs `--steps` steps. `auto` stops when new interlayer covalent bonds are detected. |
| `--bond-tolerance` | `1.00` | Multiplier applied to ASE covalent radii when detecting bonds. |
| `--z-bond-cosine` | `0.50` | Minimum absolute projection of a bond vector on the stacking direction to count as interlayer. |
| `--bond-persistence` | `5` | Consecutive steps the new bonds must persist in `auto` mode. |
| `--max-z-compression` | none | Maximum total compression in Å in `auto` mode. Defaults to the `--steps` limit. |

### Relaxation and calculator

| Option | Default | Description |
|---|---|---|
| `--optimizer` | `LBFGS` | `BFGS`, `LBFGS` or `FIRE`. |
| `--fmax` | `0.005` | Force convergence threshold in eV/Å. |
| `--max-steps` | `1000` | Maximum optimizer steps per relaxation. |
| `--model` | `medium` | MACE-MP model size (`small`, `medium`, `large`). |
| `--device` | `cuda` if available | `cpu` or `cuda`. |
| `--default-dtype` | `float64` | `float32` or `float64`. |
| `--dispersion` | off | Include the dispersion correction. |
| `--no-history` | off | Do not save the compression trajectory. |

### Output files

All files are written to the output directory (`-o`, default `results`):

| File | Content |
|---|---|
| `relaxed_input.xyz` | Input after the initial relaxation (not written with `--relax none`). |
| `strained.xyz` | Structure after the in-plane strain. |
| `relaxed_strained.xyz` | Structure after relaxing under the strain. |
| `trajectory.xyz` | Structure at every compression step (not written with `--no-history`). |
| `compressed.xyz` | Structure at the end of the compression. |
| `final_3d.xyz` | Final structure after the variable-cell relaxation. |

### Example: automatic compression

```bash
twod2threed workflow stacked.xyz --relax cell \
    --compression-mode auto --compression-rate 0.05 --max-z-compression 3.0 \
    --fmax 0.01 --model medium --dispersion -o results_auto
```

## Python API

```python
from twod2threed import TwoDTo3DWorkflow, stack_layers
from twod2threed.workflow import create_mace_calculator
from ase.io import read

layer = read("layer.xyz")
stacked = stack_layers(layer, num_layers=3, separation=3.0, center=True)

calculator = create_mace_calculator(model="medium", device="cuda")
workflow = TwoDTo3DWorkflow(stacked, calculator, relax_mode="positions", output_dir="results")
final = workflow.run()
```

## Notes and limitations

- Results on CPU can differ slightly from CUDA results because of floating-point differences. A warning is
  printed when running on CPU.
- The final variable-cell relaxation of the workflow uses `ExpCellFilter` with `hydrostatic_strain=True`.
  The optional initial `--relax cell` uses `FrechetCellFilter` with all cell degrees of freedom.
- The input of `workflow` must have a non-zero cell volume.
