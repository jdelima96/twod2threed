#!/bin/bash

twod2threed workflow geometry.in \
    --num-layers 3 \
    --separation 3.0 \
    --axis c \
    --center-stack \
    --lateral-strain 0.90 \
    --z-compression 0.10 \
    --steps 50 \
    --optimizer LBFGS \
    --fmax 0.005 \
    --compression-mode auto \
    --bond-tolerance 1.10 \
    --bond-persistence 5 \
    --max-z-compression 6.0 \
    --model large \
    --device cpu \
    --dispersion \
    --output-dir results > out.log

twod2threed structure unit-cell results/final_3d.xyz \
    --symprec 0.01 \
    --angle-tolerance 5 \
    --output-dir structures > structures.log && mv structures.log structures/

twod2threed structure compare structures/primitive.cif structures/primitive.cif \
    --ltol 0.2 \
    --stol 0.3 \
    --angle-tol 5 > compare.log && mv compare.log structures/
