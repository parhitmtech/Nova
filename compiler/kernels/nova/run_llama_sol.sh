#!/bin/bash
# NovaLM's forward pass on a SOL GPU with Nova's kernels (docs/KERNELS.md, L7): the eight kernels' Triton IR (ttir/)
# compiled to cubins by Triton, then `novalm gpu-check`: every step's logits and next token against NovaLM's CPU
# forward pass, and both one's tokens per second. From this directory on SOL:
#   sbatch run_llama_sol.sh PATH/smollm2-135m.nvw
#   PROFILE=1 sbatch run_llama_sol.sh PATH/smollm2-135m.nvw     also each kernel's GPU time, from NVIDIA's nsys
# NovaLM's tool is built here with cargo first if it is not yet (Rust: `module load rust`, or rustup in your home).
# The output lands in nova-llama-<job id>.out here.
#SBATCH --job-name=nova-llama
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-llama-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=${1:?give a NovaLM weights file: sbatch run_llama_sol.sh PATH/smollm2-135m.nvw}
source ./python_env.sh
NOVALM=${NOVALM:-../../third_party/NovaLM/target/release/novalm}
if [ ! -x "$NOVALM" ]; then
    command -v cargo >/dev/null || module load rust 2>/dev/null || source "$HOME/.cargo/env"
    cargo build --release --manifest-path ../../third_party/NovaLM/Cargo.toml --bin novalm
fi
mkdir -p llama-cubins
for k in embed norm_matvec rmsnorm matvec matvec_head matvec_add swiglu_matvec_add rope_store attend_split attend_combine argmax_blocks argmax_final advance embed_bf16 norm_matvec_bf16 matvec_bf16 matvec_head_bf16 matvec_add_bf16 swiglu_matvec_add_bf16; do
    # The projections at 8 warps, the shape run_sweep.py found fastest on an A100; the rest at 4
    case $k in norm_matvec*|matvec|matvec_bf16|matvec_head*|matvec_add*|swiglu_matvec_add*) warps=8 ;; *) warps=4 ;; esac
    "$PYTHON" compile_ttir.py ttir/llama-$k.ttir --arch 80 --num-warps $warps --out llama-cubins
done
"$NOVALM" gpu-check "$MODEL" llama-cubins
if [ -n "$PROFILE" ]; then
    # Nsight Systems comes with NVIDIA's HPC SDK (SOL's nvhpc modules); inside it, under profilers/
    command -v nsys >/dev/null || module load "${NVHPC_MODULE:-nvhpc/24.7-cuda12}" 2>/dev/null || true
    if ! command -v nsys >/dev/null && [ -n "$NVHPC_ROOT" ]; then
        found=$(find "$NVHPC_ROOT" -path '*Nsight_Systems*' -name nsys -type f 2>/dev/null | head -1)
        [ -n "$found" ] && PATH="$(dirname "$found"):$PATH"
    fi
    command -v nsys >/dev/null || { echo "no nsys: set NVHPC_MODULE to an nvhpc module (module avail nvhpc)"; exit 0; }
    # Each kernel's share of the GPU's time over a short generation: where a token's time goes
    nsys profile --stats=false -o nova-llama-profile --force-overwrite true "$NOVALM" gpu-check "$MODEL" llama-cubins >/dev/null
    nsys stats --force-export=true --report cuda_gpu_kern_sum --format table nova-llama-profile.nsys-rep
fi
