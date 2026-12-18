#!/bin/bash
# Hugging Face transformers decoding SmolLM2-135M on a SOL GPU (reference_llm.py), to compare with run_llama_sol.sh's
# NovaLM on Nova's kernels. From this directory: `sbatch run_reference_sol.sh [MODEL]`, where MODEL is a Hugging Face
# repo (default HuggingFaceTB/SmolLM2-135M) or a local directory. Needs transformers in the Python python_env.sh
# finds (`$PYTHON -m pip install transformers` once). The model is cached under HF_HOME, by default
# /scratch/$USER/hf (the home quota is small); if compute nodes cannot reach the Hub, fetch it once on a login node:
#   HF_HOME=/scratch/$USER/hf $PYTHON -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M')"
# The output lands in nova-reference-<job id>.out here.
#SBATCH --job-name=nova-reference
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-reference-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
source ./python_env.sh
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
"$PYTHON" -c "import transformers" 2>/dev/null || { echo "transformers is not installed: $PYTHON -m pip install transformers"; exit 1; }
"$PYTHON" reference_llm.py --model "${1:-HuggingFaceTB/SmolLM2-135M}"
