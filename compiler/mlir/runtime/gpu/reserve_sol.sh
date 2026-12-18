#!/bin/bash
# nova_q_reserve on SOL's A100 (docs/MEMORY_BUDGETS.md, Q1): from this directory, `sbatch reserve_sol.sh`. A state of 31
# and of 32 qubits, grown a qubit at a time and allocated once. The output lands in reserve-<job id>.out here.
#SBATCH --job-name=nova-reserve
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-00:20:00
#SBATCH --output=reserve-%j.out

cd "${SLURM_SUBMIT_DIR:-.}"
module load "${CUDA_MODULE:-cuda-12.6.1-gcc-12.1.0}" 2>/dev/null || module load cuda 2>/dev/null || true
command -v nvcc >/dev/null || { echo "no nvcc: set CUDA_MODULE to one of \`module avail cuda\`"; exit 1; }

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
make clean > /dev/null
make ARCH="${ARCH:-sm_80}" reserve_check_gpu > /dev/null || exit 1

# Each run alone, so one that fails does not stop the others; nvidia-smi samples the device memory used meanwhile
for n in 31 32; do
    for how in grow reserve; do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > used.txt &
        watch=$!
        ./reserve_check_gpu $n $how || echo "  (exit status $?)"
        kill $watch
        echo "  most device memory in use: $(sort -n used.txt | tail -1) MiB"
    done
done
rm -f used.txt
