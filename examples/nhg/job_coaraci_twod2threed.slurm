#!/bin/bash

#SBATCH -n 16
#SBATCH --job-name twod2threed
#SBATCH --nodes 1
#SBATCH -p gpu-x
#SBATCH --gpus 1
#SBATCH -o out.txt
#SBATCH -e err.txt
#SBATCH --time 00:30:00

cd $SLURM_SUBMIT_DIR

export OMP_NUM_THREADS=$SLURM_NTASKS

#=====modules=====
module purge
module load openmpi

# source ~/softwares/miniconda3/etc/profile.d/conda.sh
# conda activate base

#=====executable=====

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib

echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"

#=====run=====

twod2threed geometry.in \
    --num-layers 3 \
    --separation 3.0 \
    --axis c \
    --center-stack \
    --lateral-strain 0.98 \
    --z-compression 0.10 \
    --steps 50 \
    --optimizer LBFGS \
    --fmax 0.05 \
    --compression-mode auto \
    --bond-tolerance 1.10 \
    --bond-persistence 2 \
    --max-z-compression 6.0 \
    --model large \
    --device cuda \
    --dispersion \
    --output-dir results > out.log



