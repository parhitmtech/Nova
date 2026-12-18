# Sourced by the SOL jobs: a Python with PyTorch (which brings Triton), found as compiler/kernels/triton/run_triton.sh
# finds one. PYTHON names one; otherwise ~/python3.10 if it is there; otherwise the conda environment CONDA_ENV
# (default nova-triton), made once with
#   conda create -n nova-triton python=3.11 -y && conda activate nova-triton && python -m pip install torch numpy
if [ -z "$PYTHON" ] && [ -x "$HOME/python3.10/bin/python3.10" ]; then
    PYTHON="$HOME/python3.10/bin/python3.10"
fi
if [ -z "$PYTHON" ]; then
    command -v conda >/dev/null || module load mamba/latest 2>/dev/null || true
    command -v conda >/dev/null || source ~/.bashrc
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV:-nova-triton}"
    PYTHON=python
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
