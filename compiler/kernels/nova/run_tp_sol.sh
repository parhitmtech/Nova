#!/bin/bash
# NovaLM's decoder split over 3 GPUs of one SOL node (docs/DISTRIBUTED.md, P4b), as Megatron-LM splits it: llama.nova's
# kernels (ttir/llama-*.ttir) and llama_batch.nova's sum of parts (ttir/llamab-reduce_parts_b.ttir) compiled to cubins
# by Triton, then `novalm gpu-tp`: the split model's logits and tokens step by step against one GPU's, then each
# generating on its own (the same tokens, and each one's rate). SmolLM2-135M's 9 query heads on 3 KV heads split over
# 3 GPUs. From this directory on SOL:
#   sbatch run_tp_sol.sh PATH/smollm2-135m.nvw
# NovaLM's tool is built here by cargo, 1.85 or newer (NovaLM is Rust 2024; SOL's own module is older): the one in
# /scratch/$USER/cargo, else rustup's in your home, else the first on PATH. NOVALM=PATH uses a tool already built. The
# output lands in nova-tp-<job id>.out here.
#SBATCH --job-name=nova-tp
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:3
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-00:30:00
#SBATCH --output=nova-tp-%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
MODEL=${1:?give a NovaLM weights file: sbatch run_tp_sol.sh PATH/smollm2-135m.nvw}
source ./python_env.sh
if [ -z "$NOVALM" ]; then
    if [ -x "/scratch/$USER/cargo/bin/cargo" ]; then
        export RUSTUP_HOME="/scratch/$USER/rustup" CARGO_HOME="/scratch/$USER/cargo" PATH="/scratch/$USER/cargo/bin:$PATH"
    elif [ -x "$HOME/.cargo/bin/cargo" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    fi
    cargo --version
    # on the node's own disk: home has little room, and cargo's renames fail on /scratch
    export CARGO_TARGET_DIR="/tmp/$USER-novalm-$SLURM_JOB_ID"
    trap 'rm -rf "$CARGO_TARGET_DIR"' EXIT
    cargo build --release --manifest-path ../../third_party/NovaLM/Cargo.toml --bin novalm
    NOVALM="$CARGO_TARGET_DIR/release/novalm"
fi
echo "== The node: $(hostname)"
nvidia-smi topo -m | head -5
mkdir -p tp-cubins
for k in embed norm_matvec rmsnorm matvec matvec_head swiglu_matvec_add rope_store attend_split attend_combine argmax_blocks argmax_final advance; do
    case $k in norm_matvec|matvec|matvec_head|swiglu_matvec_add) warps=8 ;; *) warps=4 ;; esac
    "$PYTHON" compile_ttir.py ttir/llama-$k.ttir --arch 80 --num-warps $warps --out tp-cubins
done
"$PYTHON" compile_ttir.py ttir/llamab-reduce_parts_b.ttir --arch 80 --num-warps 4 --out tp-cubins
echo; echo "== 3 GPUs against one"
"$NOVALM" gpu-tp "$MODEL" tp-cubins --ranks 3
