#!/bin/bash
# NovaLM's decoder split over 3 GPUs of one SOL node (docs/DISTRIBUTED.md, P4b), as Megatron-LM splits it: llama.nova's
# kernels (ttir/llama-*.ttir) and llama_batch.nova's sum of parts (ttir/llamab-reduce_parts_b.ttir) compiled to cubins
# by Triton, then `novalm gpu-tp`: the split model's logits and tokens step by step against one GPU's, then each
# generating on its own (the same tokens, and each one's rate). SmolLM2-135M's 9 query heads on 3 KV heads split over
# 3 GPUs. From this directory on SOL:
#   sbatch run_tp_sol.sh PATH/smollm2-135m.nvw
# NovaLM's tool is built here with cargo (Rust: `module load rust`, or rustup in your home); cargo rebuilds only what
# changed. The output lands in nova-tp-<job id>.out here.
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
command -v cargo >/dev/null || module load rust 2>/dev/null || source "$HOME/.cargo/env"
cargo build --release --manifest-path ../../third_party/NovaLM/Cargo.toml --bin novalm
NOVALM=../../third_party/NovaLM/target/release/novalm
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
