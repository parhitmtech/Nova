#!/bin/bash
# The ring's collectives against NCCL on one SOL node's four A100s (docs/DISTRIBUTED.md, P1): from this directory,
# `sbatch run_dist_sol.sh`. First how the node's GPUs are connected (NVLink or PCIe) and whether it has InfiniBand
# (for P5), then the CPU check of the schedule, then dist_bench at 2 and 4 GPUs. The output lands in
# nova-dist-<job id>.out here.
#SBATCH --job-name=nova-dist
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-dist-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${CUDA_MODULE:-cuda-12.6.1-gcc-12.1.0}" 2>/dev/null || module load cuda 2>/dev/null || true
command -v nvcc >/dev/null || { echo "no nvcc: set CUDA_MODULE to one of \`module avail cuda\`"; exit 1; }

echo "== The node: $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
nvidia-smi topo -m
echo "InfiniBand: $(ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ' || true)"
for dev in /sys/class/infiniband/*/ports/*/rate; do [ -f "$dev" ] && echo "  $dev: $(cat "$dev")"; done

# NCCL, from the pip package PyTorch depends on (nvidia-nccl-cu12), unless NCCL_LIB names one
if [ -z "$NCCL_LIB" ] && [ -x "$HOME/python3.10/bin/python3.10" ]; then
    NCCL_LIB=$("$HOME/python3.10/bin/python3.10" -c "import nvidia.nccl, os; print(os.path.join(os.path.dirname(nvidia.nccl.__file__), 'lib', 'libnccl.so.2'))" 2>/dev/null || true)
fi 
export NCCL_LIB

echo; echo "== The ring's schedule on the CPU"
make check
make clean >/dev/null; make ARCH="${ARCH:-sm_80}"
status=0
for n in 2 4; do  # both, even if one fails
    echo; echo "== $n GPUs"
    ./dist_bench --ranks $n || status=1
done
exit $status