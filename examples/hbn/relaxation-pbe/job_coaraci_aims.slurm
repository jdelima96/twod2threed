#!/bin/bash

#SBATCH -n 96
#SBATCH --job-name hbn
#SBATCH --nodes 2
#SBATCH --partition teste #par480-x
#SBATCH -o out.txt
#SBATCH -e err.txt
#SBATCH --time 00:30:00

export OMP_NUM_THREADS=1

cd $SLURM_SUBMIT_DIR

#=====modules=====

module purge
module load hwloc/2.11.1-gcc-9.3.0
module load gnu12/12.2.0
module load openmpi4/4.1.4
module load openblas/0.3.21
module load scalapack/2.2.0

#=====executable=====

version=260331 # 250822 or 260331
aims=/home/users/jdelima/softwares/fhi-aims.$version/build/aims.$version.scalapack.mpi.x

mpirun -np $SLURM_NTASKS $aims > aims.out
