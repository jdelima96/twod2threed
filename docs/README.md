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

Build a 3-layer ABC stack from a single layer, then compress it into a 3D structure:

```bash
# 1. Build a 3-layer ABC stack (the lattice type is identified automatically)
twod2threed utils stack layer.xyz --stack-type abc -d 3.35 --center -o stacked.xyz

# 2. Relax the stack (positions only), then compress it along the stacking direction
twod2threed workflow stacked.xyz --relax positions -o results
```

The input of `workflow` can be any structure readable by ASE; it does not have to come from `utils stack`.

## Modes

| Command | Purpose |
|---|---|
| `utils stack` | Stack copies of a layer: predefined AB, ABA or ABC stackings (the 2D Bravais lattice is identified), or a manual stacking with rotations and lateral shifts. |
| `utils unit-cell` | Generate primitive and conventional CIF cells and report the space group. |
| `utils compare` | Test whether two structures are equivalent, or search the Materials Project for a match (Pymatgen `StructureMatcher`). |
| `utils relax` | Relax atomic positions, or positions and cell, with MACE. |
| `workflow` | Optionally relax a stacked structure, apply in-plane strain, compress along z, and do a final variable-cell relaxation. |

Run `twod2threed <mode> --help` for the complete list of options.

## `utils stack`

```bash
twod2threed utils stack INPUT [-o OUTPUT] [-d SEP] [--axis {a,b,c}] [--center] [--frame FRAME]
                              [--stack-type {aa,aaa,ab,aba,abc}]                # predefined stacking
                              [-n N] [--rotations DEG ...] [--shifts F1,F2 ...]   # manual stacking
```

There are two ways to define the stacking: a predefined type (`--stack-type`) or a manual definition.

| Option | Default | Description |
|---|---|---|
| `-o, --output` | `stacked.xyz` | Output file. The format is inferred from the extension (`.xyz`, `.cif`, `.in`, ...). |
| `-d, --separation` | `3.0` | Empty gap in Å between the outermost atomic planes of consecutive layers. |
| `--axis` | `c` | Lattice vector used as the stacking direction. |
| `--center` | off | Center the structure in the cell along the stacking axis. |
| `--stack-type` | none | Predefined stacking: `aa`, `ab` (2 layers), `aaa`, `aba`, `abc` (3 layers). Overrides the manual options. |
| `-n, --num-layers` | `2` | Number of layers (manual stacking). |
| `--rotations` | none | Rotation in degrees about the stacking direction for each layer after the first (manual stacking). |
| `--shifts` | none | Fractional lateral shift of each layer after the first (manual stacking). |
| `--frame` | `0` | Frame index for multi-structure input files. |

The cell length along the stacking axis becomes `num_layers * (thickness + separation)`, so the periodic
image of the first layer is also separated by `separation` from the last layer.

### Predefined stacking: `--stack-type`

```bash
twod2threed utils stack layer.xyz --stack-type aa  -d 3.35 --center -o stacked_aa.xyz
twod2threed utils stack layer.xyz --stack-type ab  -d 3.35 --center -o stacked_ab.xyz
twod2threed utils stack layer.xyz --stack-type aba -d 3.35 --center -o stacked_aba.xyz
twod2threed utils stack layer.xyz --stack-type abc -d 3.35 --center -o stacked_abc.xyz
```

| Type | Layers | Shifts |
|---|---|---|
| `aa` | 2 | none |
| `aaa` | 3 | none |
| `ab` | 2 | depends on the 2D lattice |
| `aba` | 3 | AB shift, then back to the first layer |
| `abc` | 3 | depends on the 2D lattice |

For `ab`, `aba` and `abc` the 2D Bravais lattice of the input layer is identified (oblique, rectangular,
centered rectangular, square or hexagonal) and the layer shifts are computed for it. `aa` and `aaa` need no
shifts, so the lattice is not identified. When `--stack-type` is given, `--num-layers`, `--rotations` and
`--shifts` are **ignored** (a note is printed): the number of layers is fixed by the type. `--separation`,
`--axis` and `--center` still apply.

The shifts are computed in Cartesian space from the primitive 2D lattice and then converted to fractions of
the cell vectors of your input. They therefore do not depend on how the input cell is chosen. For graphene, the
2-atom cell with `a`, `b` at 120°, the one at 60° and the 4-atom rectangular cell all give the same AB, ABA and
ABC structures. The primitive cell is found from the translational symmetry of the structure, so a
non-primitive input cell is handled (the output reports how many primitive cells the input cell contains).

With `a` and `b` the reduced primitive vectors (`|a| <= |b|`, angle between 60° and 90°), the displacement of
each layer after the first, relative to the first layer, is:

| Lattice | `ab` | `aba` | `abc` |
|---|---|---|---|
| hexagonal | `(a+b)/3` | `(a+b)/3`, `0` | `(a+b)/3`, `2(a+b)/3` |
| square | `(a+b)/2` | `(a+b)/2`, `0` | `(a+b)/2`, `b/2` |
| rectangular | `a/2` | `a/2`, `0` | `a/2`, `(a+b)/2` |
| centered rectangular, oblique | `(a+b)/2` | `(a+b)/2`, `0` | `(a+b)/2`, `b/2` |

For the square lattice, `a` is the reduced vector closest to the first in-plane vector of the input cell, so
in a standard square cell the shifts are `0.5,0.5` for AB and `0.5,0.5 0.0,0.5` for ABC. For the rectangular
lattice, `a` is the **shorter** vector: in a cell whose first vector is the shorter one, AB is `0.5,0.0` and
ABC is `0.5,0.0 0.5,0.5`.

- **Hexagonal:** `(a+b)/3` and `2(a+b)/3` are the two triangular-hole sites, which gives the usual Bernal (AB)
  and rhombohedral (ABC) stackings. This lattice has symmetry-fixed stacking sites.
- **Square and rectangular:** these rules are conventions validated for penta-graphene (square) and the
  biphenylene network (rectangular), not derived from symmetry, and a note is printed. Check that this is the
  stacking you want, or use the manual mode.
- **Centered rectangular and oblique:** these follow the square rule and have **not** been validated against
  reference structures. A note is printed.
- **Rectangular orientation:** the rule displaces along the shorter vector first. If your stacking needs the
  longer vector, the printed `Fractional shifts` line will show it (for example `0.0,0.5` instead of `0.5,0.0`);
  use the manual `--shifts` in that case.

Options that tune the lattice identification: `--symprec` (default `0.01` Å), `--sym-angle-tol` (`5.0`°),
`--lattice-length-tol` (`0.01`, relative) and `--lattice-angle-tol` (`1.0`°). Relaxed structures with small
distortions may need larger lattice tolerances to be recognized as, for example, square or hexagonal.

Notes:

- **ABA in a periodic cell:** the last layer is identical to the first, so the periodic image of the first
  layer sits directly on top of the last one (an AA contact across the cell boundary). A note is printed. For a
  bulk ABAB... structure, use `ab`, which is a periodic 2-layer cell.
- Only lateral shifts are applied. Stackings that need a rotation or a mirror of the layer (for example 2H
  transition-metal dichalcogenides) are not covered by `--stack-type`.

### Manual stacking

Everything is defined by the user:

```bash
# AAA stacking with any number of layers (the default: no shifts, no rotations)
twod2threed utils stack layer.xyz -n 4 -d 3.0 --center -o stacked_aaaa.xyz

# Manual shifts: ABC in a hexagonal cell with a and b at 120 degrees
twod2threed utils stack layer.xyz -n 3 -d 3.0 --center \
    --shifts 0.33333333,0.66666667 0.66666667,0.33333333 \
    -o stacked_abc.xyz

# With rotations (a list, space- or comma-separated)
twod2threed utils stack layer.xyz -n 3 --rotations 0 30 -o stacked_rot.xyz
```

Notes on `--rotations` and `--shifts`:

- Both need exactly `num_layers - 1` entries, one per layer after the first.
- Each value is relative to the first layer, **not cumulative**.
- Shifts are fractions of the two cell vectors perpendicular to the stacking axis, so the values that give a
  given stacking depend on the angle between those vectors. For a hexagonal lattice the two triangular-hole sites
  are `(1/3, 2/3)` and `(2/3, 1/3)` when the vectors are at **120°**, and `(1/3, 1/3)` and `(2/3, 2/3)` when
  they are at **60°**. Using the wrong pair gives a sliding that is neither AB nor ABC. `--stack-type` avoids this.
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
- The matching structure is saved as `<material_id>.cif` in `--download-dir` (default: the current directory).
  Use `--no-download` to skip it.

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
