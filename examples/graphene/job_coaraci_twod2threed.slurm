#!/bin/bash

#SBATCH -n 1
#SBATCH --job-name graphene
#SBATCH --nodes 1
#SBATCH -p gpu-x
#SBATCH --gpus 1
#SBATCH -o out.txt
#SBATCH -e err.txt
#SBATCH --time 01:00:00

cd $SLURM_SUBMIT_DIR

export OMP_NUM_THREADS=$SLURM_NTASKS

#=====modules=====
module purge

# source ~/softwares/miniconda3/etc/profile.d/conda.sh
# conda activate base

# Disable Python output buffering for real-time logging
export PYTHONUNBUFFERED=1

#=====executable=====

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib

echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

#=====run=====

#strain=($(seq 0.99 -0.01 0.90))
strain=($(LC_NUMERIC=C seq 0.99 -0.01 0.90))

for s in "${strain[@]}"; do
    twod2threed workflow geometry.in \
        --num-layers 3 \
        --separation 3.0 \
        --axis c \
        --center-stack \
        --biaxial-strain "$s" \
        --compression-rate 0.05 \
        --steps 50 \
        --optimizer BFGS \
        --fmax 0.005 \
        --compression-mode auto \
        --bond-tolerance 1.00 \
        --bond-persistence 5 \
        --max-z-compression 5.0 \
        --model large \
        --device cuda \
        --default-dtype float64 \
        --dispersion \
        --output-dir workflow_"$s" > workflow_"$s".log ; mv workflow_"$s".log workflow_"$s"/

    twod2threed utils unit-cell workflow_"$s"/final_3d.xyz \
        --symprec 1.0e-2 \
        --angle-tolerance 5 \
        --frame 0 \
        --output-dir structures_"$s" > structures_"$s".log ; mv structures_"$s".log structures_"$s"/

    twod2threed utils relax structures_"$s"/primitive.cif \
        --optimizer LBFGS \
        --fmax 0.005 \
        --cell variable \
        --logfile relaxation_properties_"$s".log \
        --model large \
        --device cuda \
        --default-dtype float64 \
        --dispersion \
        --output-dir relaxation_"$s" > relaxation_"$s".log ; mv relaxation_"$s".log relaxation_properties_"$s".log relaxation_"$s"/
    
    twod2threed utils compare relaxation_"$s"/relaxed.xyz BN_mp-1639_primitive.cif \
    --ltol 0.2 \
    --stol 0.3 \
    --angle-tol 5 > compare_"$s".log ; mv compare_"$s".log relaxation_"$s"/
        
done
