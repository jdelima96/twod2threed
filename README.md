# 2DTo3D

<!-- Dark mode logo -->
<img src="logo.png" alt="Dark Logo" width="250">

A Python package for exploring compression-induced transformations of layered materials using universal machine-learning interatomic potentials. 

## Installation

Main dependencies: [`ase`](https://pypi.org/project/ase/), [`mace-torch`](https://pypi.org/project/mace-torch/), [`numpy`](https://pypi.org/project/numpy/), [`pymatgen`](https://pypi.org/project/pymatgen/), [`torch`](https://pypi.org/project/torch/) and [`torch-dftd`](https://pypi.org/project/torch-dftd/).

Clone the repository and navigate to its root directory:

```bash
git clone https://github.com/jdelima96/twod2threed
cd twod2threed
```

Install the package:

```bash
pip install .            # core dependencies
pip install ".[mp]"      # optional, required to compare structures with the Materials Project database
```

## Examples

See the [`examples`](https://github.com/jdelima96/twod2threed/tree/main/examples) directory for usage examples.

## Package architecture

The package is organized into two main modules, `utils` and `workflow`, which address complementary aspects of structural exploration. The `utils` module provides independent tools for structure preparation, optimization, and analysis, whereas the `workflow` module implements the mechanical compression procedure. All of which accept atomic structures in formats supported by ASE. A brief description of each feature is provided in the table below. Run `twod2threed <mode> --help` for the complete list of options.

```bash
twod2threed utils {cells,compare,relax,stack} --help
twod2threed workflow --help
```

| Mode | Purpose |
|---|---|
| `utils cells` | Generate primitive and conventional cells in Crystallographic Information Files (CIFs). |
| `utils compare` | Test whether two structures are equivalent, or search the Materials Project for a match.|
| `utils relax` | Relax atomic positions, or positions and cell, with MACE-MP foundation model. |
| `utils stack` | Stack copies of a layer: predefined AA, AAA, AB, ABA or ABC stacking (the 2D Bravais lattice is identified), or a manual stacking with lateral shifts. |
| `workflow` | Optionally relax a stacked structure, apply in-plane strain, compress along the stacking direction, and perform a final variable-cell relaxation. |

### `utils stack`

Stack copies of a layer along a lattice vector. The stacking is either defined manually or generated for a predefined type.

| Option | Default | Description |
|---|---|---|
| `-o, --output` | `stacked.xyz` | Output file. The format is inferred from the extension (`.xyz`, `.cif`, `.in`, ...). |
| `-d, --separation` | `3.0` | Empty gap in Å between the outermost atomic planes of consecutive layers. |
| `--axis` | `c` | Lattice vector used as the stacking direction. |
| `--center` | off | Center the structure in the cell along the stacking axis. |
| `--stack-type` | `None` | Predefined stacking: `aa`, `ab` (2 layers), `aaa`, `aba`, `abc` (3 layers). Overrides the manual options. |
| `-n, --num-layers` | `2` | Number of layers (manual stacking). |
| `--rotations` | `None` | Rotation in degrees about the stacking direction for each layer after the first (manual stacking). |
| `--shifts` | `None` | Fractional lateral shift of each layer after the first (manual stacking). |
| `--frame` | `0` | Frame index for multi-structure input files. |
| `--symprec` | `1.0e-2` | Symmetry tolerance in Angstrom used to find the primitive cell with `--stack-type`.|
| `--sym-angle-tol` | `5.0` | Symmetry angle tolerance in degrees used with `--stack-type`.|
| `--lattice-length-tol` | `1.0e-2` | Relative tolerance on lattice-vector lengths when classifying the 2D lattice with `--stack-type`|
| ` --lattice-angle-tol` | `1.0` | Tolerance in degrees on the lattice angle when classifying the 2D lattice with `--stack-type`.|


The cell length along the stacking axis becomes `num_layers * (thickness + separation)`, so the periodic
image of the first layer is also separated by `separation` from the last layer.

_Predefined stacking:_

When `--stack-type` is given, `--num-layers`, `--rotations` and
`--shifts` are ignored (a note is printed), and the number of layers is fixed by the type. However, `--separation`,
`--axis` and `--center` still apply.

Example:

```bash
twod2threed utils stack monolayer.xyz \
    --stack-type abc \
    --separation 3.0 \
    --axis c \
    --center \
    --output stacked_abc.xyz > stack_abc.log
```

| `--stack-type` | Layers | Shifts |
|---|---|---|
| `aa` | 2 | `None` |
| `aaa` | 3 | `None` |
| `ab` | 2 | depends on the 2D lattice |
| `aba` | 3 | AB shift, then back to the first layer |
| `abc` | 3 | depends on the 2D lattice |

For `ab`, `aba` and `abc` the 2D Bravais lattice of the input layer is identified (oblique, rectangular,
centered rectangular, square or hexagonal) and the layer shifts are computed for it. `aa` and `aaa` need no
shifts, so the lattice is not identified.

The shifts are computed in Cartesian space from the primitive 2D lattice and then converted to fractions of
the cell vectors of your input. They therefore do not depend on how the input cell is chosen. For graphene, the
2-atom cell with `a`, `b` at 120°, the one at 60° and the 4-atom rectangular cell all give the same AB, ABA and
ABC structures. The primitive cell is found from the translational symmetry of the structure, so a
non-primitive input cell is handled (the output reports how many primitive cells the input cell contains).

With `a` and `b` the reduced primitive vectors (`|a| <= |b|`, angle between 60° and 90°), the displacement of
each layer after the first, relative to the first layer, is:

| Lattice | `ab` | `aba` | `abc` |
|---|---|---|---|
| oblique | `(a+b)/2` | `(a+b)/2`, `0` | `(a+b)/2`, `b/2` |
| rectangular | `a/2` | `a/2`, `0` | `a/2`, `(a+b)/2` |
| centered rectangular| `(a+b)/2` | `(a+b)/2`, `0` | `(a+b)/2`, `b/2` |
| square | `(a+b)/2` | `(a+b)/2`, `0` | `(a+b)/2`, `b/2` |
| hexagonal | `(a+b)/3` | `(a+b)/3`, `0` | `(a+b)/3`, `2(a+b)/3` |

Notes

- For the square lattice, `a` is the reduced vector closest to the first in-plane vector of the input cell, so
in a standard square cell the shifts are `0.5,0.5` for AB and `0.5,0.5 0.0,0.5` for ABC. For the rectangular
lattice, `a` is the shorter vector: in a cell whose first vector is the shorter one, AB is `0.5,0.0` and
ABC is `0.5,0.0 0.5,0.5`.
- **Hexagonal:** `(a+b)/3` and `2(a+b)/3` are the two triangular-hole sites, which gives the usual Bernal (AB)
  and rhombohedral (ABC) stackings. This lattice has symmetry-fixed stacking sites.
- **Square and rectangular:** these rules are conventions validated for penta-graphene (square) and the
  biphenylene network (rectangular), not derived from symmetry, and a note is printed. Check that this is the
  stacking you want, or use the manual mode.
- **Centered rectangular and oblique:** these follow the square rule and have not been validated against
  reference structures. A note is printed.
- **Rectangular orientation:** the rule displaces along the shorter vector first. If your stacking needs the
  longer vector, the printed `Fractional shifts` line will show it (for example `0.0,0.5` instead of `0.5,0.0`);
  use the manual `--shifts` in that case.
- Relaxed structures with small distortions may need larger lattice tolerances to be recognized as, for example, square or hexagonal.
- ABA in a periodic cell: the last layer is identical to the first, so the periodic image of the first layer sits directly on top of the last one (an AA contact across the cell boundary). A note is printed. For a bulk ABAB... structure, use `ab`, which is a periodic 2-layer cell.
- Only lateral shifts are applied. Stackings that need a rotation or a mirror of the layer (for example 2H transition-metal dichalcogenides) are not covered by `--stack-type`.

_Manual stacking_

Everything is defined by the user. 

Examples:

```bash
# AAA stacking with any number of layers (the default: no shifts, no rotations)
twod2threed utils stack monolayer.xyz \
    --num-layers 3 \
    --separation 3.0 \
    --axis c \
    --center \
    --output stacked_aa.xyz > stack_aa.log
```

```bash
# Manual shifts: ABC in a hexagonal cell with a and b at 120 degrees
twod2threed utils stack monolayer.xyz \
    --num-layers 3 \
    --separation 3.0 \
    --axis c \
    --center \
    --rotations 0 0 \
    --shifts 0.33,0.66 0.66,0.33 \
    --output stacked_abc.xyz > stack_abc.log
```

Notes on `--rotations` and `--shifts`:

- Both need exactly `num_layers - 1` entries, one per layer after the first.
- Each value is relative to the first layer, not cumulative.
- Shifts are fractions of the two cell vectors perpendicular to the stacking axis, so the values that give a
  given stacking depend on the angle between those vectors. For a hexagonal lattice the two triangular-hole sites
  are `(1/3, 2/3)` and `(2/3, 1/3)` when the vectors are at 120°, and `(1/3, 1/3)` and `(2/3, 2/3)` when
  they are at 60°. Using the wrong pair gives a sliding that is neither AB nor ABC. `--stack-type` avoids this.
- Rotations are applied to the atoms about the stacking direction through the layer's center of geometry, and the cell is not changed. The result is only periodic if the rotation is commensurate with the lattice. A warning is printed when rotations are used.

### `utils cells`

Writes `primitive.cif` and `conventional.cif` (and a converted input CIF if the input is not a CIF) and prints
the space group, lattice parameters and angles.

| Option | Default | Description |
|---|---|---|
| `--output-dir` | `None` | Directory for the outputs. |
| `--symprec` | `1.0e-2` | Symmetry tolerance in Angstrom.|
| `--angle-tolerance` | `5.0` | Symmetry angle tolerance in degrees.|
| `--frame` | `0` | Frame index for multi-structure input files.|

Example:

```bash
twod2threed utils cells input.xyz \
    --symprec 1.0e-2 \
    --angle-tolerance 5 \
    --frame 0 \
    --output-dir structures > cells.log
```

### `utils compare`

Evaluates crystallographic similarity using the `StructureMatcher` class from `pymatgen`. Comparisons can be performed against a user-provided reference structure or entries retrieved from the [Materials Project](https://next-gen.materialsproject.org/) database, chosen by the second argument. 

| Option | Default | Description |
|---|---|---|
| `--ltol` | `0.2` | Relative lattice-length tolerance. |
| `--stol` | `0.3` | Site tolerance in Angstrom.
| `--fmax` | `0.005` | Force convergence threshold in eV/Å. |
| `--angle-tol` | `5.0` | Lattice-angle tolerance in degrees. |
| `--symprec` | `1.0e-2` | Symmetry tolerance in Angstrom for the reported space groups.|
| `--sym-angle-tol` | `5.0` | Symmetry angle tolerance in degrees for the reported space groups.|
| `--api-key` | `None` | Materials Project API key. Defaults to the `MP_API_KEY` environment variable, which is safer than passing the key on the command line.|
| `--mp-filter` | `formula` | Materials Project candidates: entries with the same reduced formula (`formula`) or with the same set of elements (`chemsys`).|
| `--download-dir` | `.` | Directory where the matching Materials Project structure is saved as `<formula>_<material_id>_<cell_type>.cif`. |

*Compare two structure files*

Example:

```bash
twod2threed utils compare structure_1.xyz structure_2.xyz \
    --ltol 0.2 \
    --stol 0.3 \
    --angle-tol 5 \
    --mp-filter chemsys > compare.log
```
Prints the formula, number of atoms, space group, lattice parameters and angles of each structure, then
whether they match.

*Compare with the Materials Project database*

Example:

```bash
export MP_API_KEY=your_api_key
twod2threed utils compare structure_1.xyz MP \
    --ltol 0.2 \
    --stol 0.3 \
    --angle-tol 5 \
    --api-key <your_api_key> \
    --mp-filter formula \
    --download-dir . > compare.log
```

If `STRUCTURE_2` is `MP` (or omitted), `STRUCTURE_1` is compared with the Materials Project database. In this case, a Materials Project API key is required. Set it in the `MP_API_KEY` environment variable, or pass `--api-key`. The environment variable is safer, because a key passed on the command line stays in your shell history.

- The candidates are the entries with the same reduced formula (`--mp-filter formula`, the default) or with the
  same set of elements (`--mp-filter chemsys`).
- Candidates are tested from the most stable to the least stable (energy above hull), and the search stops at the first match.
- The report shows the Materials Project ID, space group, lattice, energy above hull, and how many candidates were checked.
- The matching structure is saved as `<formula>_<material_id>_<cell_type>.cif` in `--download-dir` (default: the current directory). Use `--no-download` to skip it.

Notes:

- `StructureMatcher` only matches structures with the same reduced composition, so `--mp-filter chemsys` returns the same matches as `formula`; it only downloads more candidates and is slower.
- The Materials Project is queried over the network, so the comparison needs internet access.
- `--ltol`, `--stol` and `--angle-tol` control the match. 
- `--symprec` and `--sym-angle-tol` only control the
space-group detection that is reported; they do not affect the result.
- The exit status is `0` for a match and `1` otherwise (including a missing API key or no match), so it can be
used in scripts.

### `utils relax`

Performs structural optimization by minimizing atomic forces, allowing users to optimize either atomic positions alone or both atomic positions and lattice vectors. The current implementation uses the `MACECalculator` interface, with [MACE-MP](https://github.com/acesuit/mace) as the default interatomic potential for evaluating energies and forces.

| Option | Default | Description |
|---|---|---|
| `--optimizer` | `LBFGS` | ASE geometry optimizer: `BFGS`, `LBFGS` or `FIRE`. |
| `--cell` | `fixed` | Relaxes atomic positions only (`fixed`) or atomic positions and all lattice-vector degrees of freedom (`variable`).
| `--fmax` | `0.005` | Force convergence threshold in eV/Å. |
| `--max-steps` | `1000` | Maximum optimizer steps per relaxation. |
| `--trajectory` | `None` | Optional optimizer trajectory path.|
| `--model` | `medium` | MACE-MP model size (`small`, `medium`, `large`). |
| `--device` | `cuda` if available | `cpu` or `cuda`. |
| `--default-dtype` | `float64` | `float32` or `float64`. |
| `--dispersion` | off | Include the vdW interactions through the `TorchDFTD3Calculator` library using Grimme's D3 dispersion correction. |

Example:

```bash
twod2threed utils relax structure.cif \
    --optimizer BFGS \
    --fmax 0.005 \
    --max-steps 1000 \
    --cell variable \
    --model large \
    --device cuda \
    --default-dtype float64 \
    --dispersion \
    --output-dir relaxation > relaxation.log
```

Notes:

- The result is written to `--output-dir` as `relaxed.xyz`. By default the optimizer log (step, time, energy, fmax) is printed to standard output together with the rest of the output, so `twod2threed utils relax ... > relaxation.log` captures everything in one file. Use `--logfile FILE` to send the optimizer log to a separate file instead.

### `workflow`

*Pipeline*

1. Read the stacked structure.
2. Optionally relax it.
3. Apply in-plane strain and relax atomic positions at the strained cell.
4. Compress the cell along the z-stacking direction in steps, relaxing atomic positions at each step.
5. Perform a final variable-cell relaxation of positions and cell.

Example:

```bash
twod2threed workflow stacked.xyz \
    --relax positions \
    --biaxial-strain 0.99 \
    --compression-rate 0.05 \
    --steps 50 \
    --optimizer BFGS \
    --fmax 0.005 \
    --compression-mode auto \
    --bond-tolerance 1.00 \
    --bond-persistence 5 \
    --max-compression 5.0 \
    --stack-bond-cosine 0.50 \
    --model large \
    --device cuda \
    --default-dtype float64 \
    --dispersion \
    --output-dir workflow > workflow.log
```

_Initial relaxation_

| `--relax` | Behavior |
|---|---|
| `none` | Skip the initial relaxation. |
| `positions` (default) | Relax atomic positions at fixed cell. |
| `cell` | Relax atomic positions and all lattice-vector degrees of freedom. |

_Compression_

The compression direction is the third lattice vector, so the layers must be stacked along `c`.

| Option | Default | Description |
|---|---|---|
| `--biaxial-strain` | `0.99` | Scaling factor applied to the first two lattice vectors. Use `1.0` for no strain. |
| `--compression-rate` | `0.10` | Reduction of the z-cell length per step, in Å. |
| `--steps` | `30` | Maximum number of compression steps. |
| `--compression-mode` | `fixed` | `fixed` runs `--steps` steps. `auto` stops when new interlayer covalent bonds are detected. |
| `--bond-tolerance` | `1.00` | Multiplier applied to ASE covalent radii when detecting bonds. |
| `--stack-bond-cosine` | `0.50` | Minimum absolute projection of a bond vector on the stacking direction to count as interlayer. |
| `--bond-persistence` | `5` | Consecutive steps the new bonds must persist in `auto` mode. |
| `--max-compression` | `None` | Maximum total compression in Å in `auto` mode. Defaults to the `--steps` limit. |

Notes

In the `--compression-mode fixed` the workflow always performs the requested number of compression steps. In the `--compression-mode auto` option the compression can instead stop automatically when new covalent bonds with a significant component along the stacking direction are detected. The bond criterion uses ASE covalent radii together with the ASE `NeighborList` routine. A candidate bond is considered when the interatomic distance is below `--bond-tolerance` times the sum of the two covalent radii and the bond vector has a sufficiently large `--stack-bond-cosine`  projection along the stacking direction. Only bonds that were not already present before compression are counted as newly formed.To avoid stopping because of a transient close contact, the same set of new bonds must persist for `--bond-persistence` consecutive compression steps. The `--steps` value remains a maximum number of steps, while `--max-compression` provides an additional safety limit on the total cell compression.

_Relaxation and calculator_

| Option | Default | Description |
|---|---|---|
| `--optimizer` | `LBFGS` | ASE geometry optimizer: `BFGS`, `LBFGS` or `FIRE`. |
| `--fmax` | `0.005` | Force convergence threshold in eV/Å. |
| `--max-steps` | `1000` | Maximum optimizer steps per relaxation. |
| `--relax` | `positions` | Initial relaxation of the input structure: `none` skips it, `positions` relaxes atomic positions only, `cell` relaxes atomic positions and lattice vectors.|
| `--model` | `medium` | MACE-MP model size (`small`, `medium`, `large`). |
| `--device` | `cuda` if available | `cpu` or `cuda`. |
| `--default-dtype` | `float64` | `float32` or `float64`. |
| `--dispersion` | off | Include the vdW dispersion correction. |
| `--no-history` | off | Do not save the compression trajectory. |
| `--output-dir` | `results` | Directory for workflow outputs.|

_Output files_

All files are written to the output directory (`--output-dir`, default `results`):

| File | Content |
|---|---|
| `relaxed_input.xyz` | Input after the initial relaxation (not written with `--relax none`). |
| `strained.xyz` | Structure after the in-plane strain. |
| `relaxed_strained.xyz` | Structure after relaxing under the strain. |
| `trajectory.xyz` | Structure at every compression step (not written with `--no-history`). |
| `compressed.xyz` | Structure at the end of the compression. |
| `final_3d.xyz` | Final structure after the variable-cell relaxation. |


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

- Results on CPU can differ slightly from CUDA results because of floating-point differences. A warning is printed when running on CPU.
- The final variable-cell relaxation of the workflow uses `ExpCellFilter` with `hydrostatic_strain=True`. The optional initial `--relax cell` uses `FrechetCellFilter` with all cell degrees of freedom.
- The input for `workflow` must have a non-zero cell volume. It can be created using an external tool and does not have to come from the `utils stack` mode.
- The workflow does not impose the formation of a 3D covalent network and accommodates different structural outcomes, including the preservation of layered phases.
- The generated structures should be regarded as candidates rather than confirmed stable structures, requiring further assessment through more comprehensive computational methods, such as first-principles calculations.
- See the main text of the associated publication for further details.

## Citation

If you use this package in your research, please cite:

```bibtex
@misc{deLima20262dto3d,
  title = {2DTo3D: An Automated Machine-Learning Workflow for Exploring Compression-Induced Transformations of Layered Materials},
  url = {https://arxiv.org/},
  DOI = { },
  publisher = {arXiv},
  author = {de Lima, Jhionathan and Tromer, Raphael M. and Woellner, Cristiano F.},
  year = {2026},
}
```

This tool builds upon existing open-source packages. Please also consider citing their corresponding literature references.




