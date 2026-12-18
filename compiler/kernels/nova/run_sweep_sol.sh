#!/bin/bash
# The matvec block-shape sweep on a SOL GPU (run_sweep.py): from this directory, `sbatch run_sweep_sol.sh`.
# The output lands in nova-sweep-<job id>.out here.
#SBATCH --job-name=nova-sweep
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-sweep-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
source ./python_env.sh
"$PYTHON" run_sweep.py
