#!/bin/bash
# NovaLM serving a batch of requests on a SOL GPU with Nova's batched kernels (docs/KERNELS.md, L8): the decode step
# of examples/kernels/llama_batch.nova (ttir/llamab-*.ttir) compiled to cubins by Triton, then `novalm gpu-serve`:
# 32 requests of different lengths, each request's tokens against its tokens decoded alone on the CPU (and every
# step's logits, at a batch of 8), then throughput at batch sizes 1 to 32. From this directory on SOL:
#   NOVALM=/scratch/$USER/novalm sbatch run_serve_sol.sh PATH/smollm2-135m.nvw
#   PROFILE=1 ...    also each kernel's GPU time, from NVIDIA's nsys (as run_llama_sol.sh)
# The output lands in nova-serve-<job id>.out here.
#SBATCH --job-name=nova-serve
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-serve-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=${1:?give a NovaLM weights file: sbatch run_serve_sol.sh PATH/smollm2-135m.nvw}
source ./python_env.sh
NOVALM=${NOVALM:-../../third_party/NovaLM/target/release/novalm}
if [ ! -x "$NOVALM" ]; then
    command -v cargo >/dev/null || module load rust 2>/dev/null || source "$HOME/.cargo/env"
    cargo build --release --manifest-path ../../third_party/NovaLM/Cargo.toml --bin novalm
fi
mkdir -p serve-cubins
for k in embed_b rmsnorm_b matvec_b matvec_add_b swiglu_matvec_add_b matvec_part_b swiglu_part_b reduce_parts_b rope_store_b attend_split_b attend_combine_b argmax_blocks_b argmax_final_b gather_rows_b; do
    "$PYTHON" compile_ttir.py ttir/llamab-$k.ttir --arch 80 --num-warps 4 --out serve-cubins
done
"$NOVALM" gpu-serve "$MODEL" serve-cubins
if [ -n "$PROFILE" ]; then
    command -v nsys >/dev/null || module load "${NVHPC_MODULE:-nvhpc/24.7-cuda12}" 2>/dev/null || true
    if ! command -v nsys >/dev/null && [ -n "$NVHPC_ROOT" ]; then
        found=$(find "$NVHPC_ROOT" -path '*Nsight_Systems*' -name nsys -type f 2>/dev/null | head -1)
        [ -n "$found" ] && PATH="$(dirname "$found"):$PATH"
    fi
    command -v nsys >/dev/null || { echo "no nsys: set NVHPC_MODULE to an nvhpc module (module avail nvhpc)"; exit 0; }
    # every step is a CUDA graph: --cuda-graph-trace=node records the kernels inside them
    nsys profile --stats=false --cuda-graph-trace=node -o nova-serve-profile --force-overwrite true "$NOVALM" gpu-serve "$MODEL" serve-cubins >/dev/null
    nsys stats --force-export=true --report cuda_gpu_kern_sum --format table nova-serve-profile.nsys-rep
fi
