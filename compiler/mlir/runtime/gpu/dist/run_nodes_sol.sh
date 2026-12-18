#!/bin/bash
# The all-reduce over several SOL nodes against NCCL's (docs/DISTRIBUTED.md, P5): from this directory,
# `sbatch run_nodes_sol.sh`, which asks for 2 nodes of 2 A100s. For another shape, on the command line:
#   sbatch --nodes=2 --gres=gpu:a100:4 run_nodes_sol.sh
# One process a node, over MPI. MPI_MODULE names another Open MPI module (`module avail openmpi`). The output lands in
# nova-nodes-<job id>.out here.
#SBATCH --job-name=nova-nodes
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-nodes-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
module load "${CUDA_MODULE:-cuda-12.6.1-gcc-12.1.0}" 2>/dev/null || module load cuda 2>/dev/null || true
command -v nvcc >/dev/null || { echo "no nvcc: set CUDA_MODULE to one of \`module avail cuda\`"; exit 1; }
# SOL's default Open MPI. Its 5.0.8 builds are for gcc 15 and other compilers, and CUDA 12.6 takes gcc up to 13.
module load "${MPI_MODULE:-openmpi/4.1.5}" || true
command -v mpicxx >/dev/null || { echo "no mpicxx: set MPI_MODULE to one of these"; module avail openmpi 2>&1; exit 1; }
mpirun --version | head -1
echo "compiler: $(mpicxx --version | head -1) ($(command -v mpicxx))"

# NCCL, from the pip package PyTorch depends on (nvidia-nccl-cu12), unless NCCL_LIB names one
if [ -z "$NCCL_LIB" ] && [ -x "$HOME/python3.10/bin/python3.10" ]; then
    NCCL_LIB=$("$HOME/python3.10/bin/python3.10" -c "import nvidia.nccl, os; print(os.path.join(os.path.dirname(nvidia.nccl.__file__), 'lib', 'libnccl.so.2'))" 2>/dev/null || true)
fi
export NCCL_LIB NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCL_DEBUG_FILE="$PWD/nccl-$SLURM_JOB_ID-%h.log"

# One process a node, free to use all its cores: bound to one, MPI and NCCL's network threads would share it
run() { mpirun -n "$SLURM_JOB_NUM_NODES" --map-by ppr:1:node --bind-to none -x NCCL_LIB -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS -x NCCL_DEBUG_FILE -x LD_LIBRARY_PATH "$@"; }

echo "== The nodes: $SLURM_JOB_NODELIST"
run bash -c 'echo "$(hostname): $(nvidia-smi -L | wc -l) GPUs; InfiniBand: $(for d in /sys/class/infiniband/*/ports/*/rate; do [ -f "$d" ] && echo -n "$(cut -d/ -f5 <<< "$d") $(cat "$d"); "; done)"'

echo; echo "== The schedules on the CPU"
make check
make clean >/dev/null; make nodes_bench ARCH="${ARCH:-sm_80}"
echo; echo "== $SLURM_JOB_NUM_NODES nodes"
status=0
run ./nodes_bench || status=1
echo; echo "== The network NCCL used"
grep -hE "NET/(IB|Socket) : Using|GPU Direct" nccl-"$SLURM_JOB_ID"-*.log 2>/dev/null | sed 's/.*NCCL INFO //' | sort | uniq -c | head -12 || true
exit $status
