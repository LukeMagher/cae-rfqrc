#!/bin/bash
# Create the conda environment the code was run with.
#
#   bash setup_env.sh              # GPU: JAX on CUDA 12 wheels, torch with CUDA
#   CPU_ONLY=1 bash setup_env.sh   # CPU only
#
# jax 0.10.2 is the version of the runs of the paper.
# Set XLA_PYTHON_CLIENT_PREALLOCATE=false (done below) so JAX does not reserve most of the GPU memory.
set -euo pipefail
ENV=${ENV_NAME:-cae-rfqrc}
conda create -y -n "$ENV" python=3.12
PIP="conda run -n $ENV python -m pip"
if [ "${CPU_ONLY:-0}" = "1" ]; then
    $PIP install "jax==0.10.2" "jaxlib==0.10.2"
    $PIP install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
else
    $PIP install "jax[cuda12]==0.10.2"
    $PIP install torch==2.13.0
fi
$PIP install --only-binary :all: qiskit==2.6.3 qiskit-aer==0.18.4 numpy==2.5.1 scipy==1.18.0 pandas==3.0.5 matplotlib==3.11.1 \
    PyYAML==6.0.3 pytest
conda env config vars set -n "$ENV" XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "Done. Check: conda run -n $ENV python -m pytest tests -q"
