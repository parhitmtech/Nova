#!/bin/bash
# Writes the Triton IR of every Nova kernel the SOL jobs run into ttir/, from examples/kernels, so a SOL node needs
# only Python with PyTorch (which brings Triton), not Nova's compiler. Run after changing a kernel or the export;
# CI checks that ttir/ is what this writes (docs/KERNELS.md).
#   NOVA_COMPILE=path/to/nova-compile bash gen_ttir.sh
set -e
cd "$(dirname "$0")"
NOVA_COMPILE=${NOVA_COMPILE:-../../../build/mlir/bin/nova-compile}
K=../../../examples/kernels
mkdir -p ttir
"$NOVA_COMPILE" $K/add.nova --emit=ttir -o ttir/add.ttir
for k in matmul matmul_tf32; do "$NOVA_COMPILE" $K/matmul.nova --emit=ttir --kernel=$k -o ttir/$k.ttir; done
for k in attention attention_tf32; do "$NOVA_COMPILE" $K/attention.nova --emit=ttir --kernel=$k -o ttir/$k.ttir; done
"$NOVA_COMPILE" $K/decode.nova --emit=ttir -o ttir/decode.ttir
for k in embed norm_matvec rmsnorm matvec matvec_head matvec_add swiglu_matvec_add rope_store attend_split attend_combine argmax_blocks argmax_final advance embed_bf16 norm_matvec_bf16 matvec_bf16 matvec_head_bf16 matvec_add_bf16 swiglu_matvec_add_bf16; do
    "$NOVA_COMPILE" $K/llama.nova --emit=ttir --kernel=$k -o ttir/llama-$k.ttir
done
# L8: the decode step for a batch of sequences
for k in embed_b rmsnorm_b matvec_b matvec_add_b swiglu_matvec_add_b matvec_part_b swiglu_part_b reduce_parts_b rope_store_b attend_split_b attend_combine_b argmax_blocks_b argmax_final_b gather_rows_b; do
    "$NOVA_COMPILE" $K/llama_batch.nova --emit=ttir --kernel=$k -o ttir/llamab-$k.ttir
done
# The matvec block shapes run_sweep.py times on a GPU
python3 make_sweep.py "$NOVA_COMPILE"
