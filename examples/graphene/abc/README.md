# Graphene-to-Diamond

This example demonstrates how to use **2DTo3D** to explore the compression-induced transformation of stacked graphene layers into a 3D diamond-like covalent network.

The workflow consists of five main steps:

1. **Stacking:** Build a multilayer graphene structure with ABC stacking.
2. **Mechanical compression:** Apply biaxial strain followed by progressive out-of-plane compression and structural relaxation.
3. **Unit-cell generation:** Identify the symmetry of the resulting 3D structure and generate its primitive and conventional cells.
4. **Final relaxation:** Perform a variable-cell structural relaxation of the primitive cell.
5. **Structure comparison:** Compare the resulting structure with known crystal structures in the Materials Project database.

## 1. Build the stacked graphene structure

First, generate a three-layer graphene structure with ABC stacking and an interlayer separation of 3.0 Å:

```bash
twod2threed utils stack graphene.vasp \
    --num-layers 3 \
    --separation 3.0 \
    --axis c \
    --center \
    --stack-type abc \
    --output graphene_abc.vasp > stack_abc.log
```

This command creates the initial multilayer structure, which will be used as input for the compression workflow.

## 2. Explore different biaxial strain values

The structural transformation can depend strongly on the applied in-plane strain. Therefore, it is useful to explore multiple strain values rather than relying on a single initial configuration.

The following Bash script illustrates how to automate the complete workflow for biaxial strain values ranging from 1% to 10% (corresponding to in-plane scaling factors from 0.99 to 0.90).

First, set your Materials Project API key:

```bash
export MP_API_KEY=<your_api_key>
```

Then execute the following script:

```bash
strain=($(LC_NUMERIC=C seq 0.99 -0.01 0.90))

for s in "${strain[@]}"; do

    # Step 1: Mechanical compression
    twod2threed workflow graphene_abc.vasp \
        --relax positions \
        --biaxial-strain "$s" \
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
        --output-dir workflow_"$s" > workflow_"$s".log

    mv workflow_"$s".log workflow_"$s"/

    # Step 2: Generate primitive and conventional cells
    twod2threed utils cells workflow_"$s"/final_3d.xyz \
        --symprec 1.0e-2 \
        --angle-tolerance 5 \
        --frame 0 \
        --output-dir structures_"$s" > structures_"$s".log

    mv structures_"$s".log structures_"$s"/

    # Step 3: Relax the primitive cell
    twod2threed utils relax structures_"$s"/primitive.cif \
        --optimizer BFGS \
        --fmax 0.005 \
        --cell variable \
        --model large \
        --device cuda \
        --default-dtype float64 \
        --dispersion \
        --output-dir relaxation_"$s" > relaxation_"$s".log

    mv relaxation_"$s".log relaxation_"$s"/

    # Step 4: Compare with Materials Project structures
    twod2threed utils compare relaxation_"$s"/relaxed.xyz MP \
        --ltol 0.2 \
        --stol 0.3 \
        --angle-tol 5 \
        --mp-filter chemsys \
        --download-dir . > compare_"$s".log

    mv compare_"$s".log relaxation_"$s"/

done
```

**Note:** This example uses the `large` MACE-MP model, GPU acceleration, and the D3 vdW dispersion correction. Adjust the model and computational settings according to your hardware and accuracy requirements.

## 3. Output files

Each strain value generates three main directories: `workflow_<strain>`, `structures_<strain>`, and `relaxation_<strain>`.

### 3.1. Mechanical compression (`workflow_<strain>`)

This directory contains the structures generated during the mechanical compression workflow.

| File | Description |
|---|---|
| `relaxed_input.xyz` | Initial graphene structure after the optional pre-relaxation. |
| `strained.xyz` | Structure after applying the in-plane biaxial strain. |
| `relaxed_strained.xyz` | Strained structure after structural relaxation. |
| `compressed.xyz` | Structure at the end of the progressive compression procedure. |
| `trajectory.xyz` | Atomic configurations saved throughout the compression process. |
| `final_3d.xyz` | Final 3D structure after the variable-cell relaxation. |
| `workflow_<strain>.log` | Log file containing the output of the compression workflow. |

### 3.2. Unit-cell generation (`structures_<strain>`)

The `utils cells` command analyzes the final structure and generates its crystallographic unit cells.

| File | Description |
|---|---|
| `final_3d.cif` | Final 3D structure converted to CIF format. |
| `conventional.cif` | Conventional unit cell of the resulting structure. |
| `primitive.cif` | Primitive unit cell of the resulting structure. |
| `structures_<strain>.log` | Log file containing the output of the unit-cell generation procedure. |

### 3.3. Final relaxation and structure comparison (`relaxation_<strain>`)

The primitive cell is subsequently relaxed using a variable-cell optimization. The resulting structure is then compared with entries in the Materials Project database.

| File | Description |
|---|---|
| `relaxed.xyz` | Relaxed primitive cell in XYZ format. |
| `relaxed.cif` | Relaxed primitive cell in CIF format. |
| `relaxation_<strain>.log` | Log file containing the output of the structural relaxation. |
| `compare_<strain>.log` | Log file containing the results of the structure comparison. |

If a matching structure is identified in the Materials Project database, its CIF file is downloaded into the directory specified by `--download-dir`. For example, a successful match with diamond results in the download of `C_mp-66_primitive.cif`.

## 4. Expected result

For suitable computational settings and initial conditions, the compression workflow can produce a 3D covalent carbon network with a diamond-like structure. The final structure can then be compared with the diamond entry in the Materials Project database (`mp-66`). A successful structural match provides evidence that the generated structure is geometrically consistent with the corresponding known crystal phase.

**Important:** Structure matching is based on crystallographic similarity and does not, by itself, establish thermodynamic stability. Further calculations, such as DFT-based structural relaxation and energetic analysis, may be necessary to assess the stability of newly generated structures.