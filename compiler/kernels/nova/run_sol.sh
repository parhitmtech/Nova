#!/bin/bash
# Nova's kernels on a SOL GPU (docs/KERNELS.md, D1-D4): each one's Triton IR (ttir/, written by gen_ttir.sh) compiled
# by Triton, launched on PyTorch tensors, checked against PyTorch and timed against cuBLAS and PyTorch. From this
# directory on SOL: `sbatch run_sol.sh`. The output lands in nova-kernels-<job id>.out here.
#SBATCH --job-name=nova-kernels
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-kernels-%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
source ./python_env.sh
# Every kernel runs, whatever the one before did; the job fails at the end if any did
failed=""
"$PYTHON" run_kernel.py ttir/add.ttir add || failed="$failed add"
for k in matmul matmul_tf32 attention attention_tf32 decode; do
    "$PYTHON" compile_ttir.py ttir/$k.ttir || failed="$failed $k"
    "$PYTHON" run_kernel.py ttir/$k.ttir $k || failed="$failed $k"
done
if [ -n "$failed" ]; then echo "FAILED:$failed"; exit 1; fi
echo "all kernels match PyTorch"
