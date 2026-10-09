#!/bin/bash  
  
#=====export CUDA environment=====  

export PATH=$PATH:/usr/local/cuda-12.2.1/bin  
export LD_LIBRARY_PATH=/usr/local/drivers/535.98:/usr/local/cuda-12.2.1/lib64:${LD_LIBRARY_PATH:-}   
export CUDA_HOME=/usr/local/cuda-12.2.1  

# if the above did not work, type cuda-12 in the compute node before submit this job
  
# which nvcc
# nvcc --version
# echo $LD_LIBRARY_PATH

#=====executable=====

python="/home/users/jhionathan/softwares/miniconda3/bin/python"

# nohup bash -c "
#   twod2threed geometry.in \
#     --num-layers 3 \
#     --separation 2.40 \
#     --axis c \
#     --center-stack \
#     --lateral-strain 0.90 \
#     --z-compression 0.3 \
#     --steps 30 \
#     --optimizer LBFGS \
#     --fmax 0.05 \
#     --model small \
#     --device cpu \
#     --dispersion \
#     --output-dir results \
#     > out.log
# " > pipeline.out 2>&1 &

nohup bash -c "
  $python -u run.py > log.out 2>&1

" > pipeline.out 2>&1 &