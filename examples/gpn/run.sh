twod2threed geometry.in \
    --num-layers 3 \
    --separation 2.40 \
    --axis c \
    --center-stack \
    --lateral-strain 0.90 \
    --z-compression 0.3 \
    --steps 30 \
    --optimizer LBFGS \
    --fmax 0.05 \
    --model small \
    --device cpu \
    --dispersion \
    --output-dir results \
    > out.log 2> err.log