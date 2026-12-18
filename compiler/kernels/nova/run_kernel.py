"""Run a Nova kernel on a GPU (SOL): Triton IR from nova-compile --emit=ttir, compiled by Triton, launched on PyTorch
tensors, checked against PyTorch and timed.

    nova-compile examples/kernels/add.nova --emit=ttir -o add.ttir
    python run_kernel.py add.ttir add [--size N]
    nova-compile examples/kernels/matmul.nova --emit=ttir --kernel=matmul -o matmul.ttir
    python run_kernel.py matmul.ttir matmul [--size 4096]

Each kernel Nova has so far has an entry below: how to make its inputs, its launch grid, and what PyTorch computes
for it. A matmul is compiled with each of a few launch configurations (warps, pipeline stages) and the fastest kept,
as Triton's autotuner does; its rate is set beside cuBLAS's (PyTorch's matmul), FP32 or TF32 as the kernel is.
(docs/KERNELS.md)
"""
import argparse
import sys

import torch
import triton
from triton.testing import do_bench


def add_case(n, _):
    x, y = torch.rand(n, device="cuda"), torch.rand(n, device="cuda")
    out = torch.empty_like(x)
    return {
        "args": (x, y, out, n),
        "grid": (triton.cdiv(n, 1024), 1, 1),
        "result": out,
        "reference": lambda: x + y,
        "rate": lambda ms: "%.0f GB/s" % (3 * n * 4 / ms / 1e6),  # two reads and a write of n floats
        "tolerance": 1e-6,
    }


def matmul_case(n, kernel, shape=None):
    m, nn, k = shape or (n, n, n)
    a, b = torch.randn(m, k, device="cuda"), torch.randn(k, nn, device="cuda")
    c = torch.empty(m, nn, device="cuda")
    tf32 = kernel.endswith("tf32")
    torch.backends.cuda.matmul.allow_tf32 = tf32  # cuBLAS on the same arithmetic
    return {
        "args": (a, b, c, m, nn, k),
        "grid": (triton.cdiv(m, 64), triton.cdiv(nn, 64), 1),
        "result": c,
        "reference": lambda: a @ b,
        "rate": lambda ms: "%.1f TFLOP/s" % (2 * m * nn * k / ms / 1e9),
        "tolerance": 1e-2 if tf32 else 1e-4,
        "configs": [(4, 2), (4, 3), (4, 4), (8, 3)],  # (warps, stages)
    }


def attention_case(n, kernel):
    h, d = 16, 64
    q, k, v = (torch.randn(h, n, d, device="cuda") for _ in range(3))
    o = torch.empty_like(q)
    scale = d ** -0.5
    tf32 = kernel.endswith("tf32")
    torch.backends.cuda.matmul.allow_tf32 = tf32
    ref = lambda: torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], scale=scale)[0]
    return {
        "args": (q, k, v, o, n, scale),
        "grid": (triton.cdiv(n, 64), h, 1),
        "result": o,
        "reference": ref,
        # two products of n x n x d per head; the exponentials not counted, as FlashAttention's papers count
        "rate": lambda ms: "%.1f TFLOP/s" % (4 * h * n * n * d / ms / 1e9),
        "tolerance": 1e-2 if tf32 else 1e-4,
        "configs": [(4, 1), (4, 2), (4, 3), (8, 2)],
    }


def decode_case(n, kernel):
    # 32 sequences of n tokens in a NovaLM-style pool (kv.rs: blocks x layers x 16 x kv_dim), shuffled blocks; 32
    # query heads on 8 key-value heads of 64, as a 7B model's grouped-query attention
    seqs, heads, kv_heads, layers, layer, d, bt = 32, 32, 8, 2, 1, 64, 16
    per = triton.cdiv(n, bt)
    blocks = seqs * per
    order = torch.randperm(blocks, device="cuda", dtype=torch.int32)
    tables = order.view(seqs, per).contiguous()
    pool_k = torch.randn(blocks, layers, bt, kv_heads * d, device="cuda")
    pool_v = torch.randn_like(pool_k)
    lens = torch.full((seqs,), n, device="cuda", dtype=torch.int32)
    q = torch.randn(seqs, heads, d, device="cuda")
    out = torch.empty_like(q)
    scale = d ** -0.5

    def reference():  # gather each sequence's keys and values into place, then attention
        k = pool_k[tables.long(), layer].reshape(seqs, per * bt, kv_heads, d)[:, :n]
        v = pool_v[tables.long(), layer].reshape(seqs, per * bt, kv_heads, d)[:, :n]
        k = k.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2)
        v = v.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2)
        return torch.nn.functional.scaled_dot_product_attention(q[:, :, None], k, v, scale=scale)[:, :, 0]

    return {
        "args": (q, pool_k, pool_v, tables, lens, out, n, per, layer, layers, heads, kv_heads, scale),
        "grid": (seqs, heads, 1),
        "result": out,
        "reference": reference,
        # decoding is memory-bound: the keys and values read, each once per query head that shares them
        "rate": lambda ms: "%.0f GB/s" % (2 * seqs * n * kv_heads * d * 4 / ms / 1e6),
        "tolerance": 1e-4,
        "configs": [(4, 1), (4, 2), (8, 2)],
    }


CASES = {"decode": decode_case, "add": add_case, "matmul": matmul_case, "matmul_tf32": matmul_case, "attention": attention_case,
         "attention_tf32": attention_case}


def run(path, kernel, size, shape=None):
    case = CASES[kernel](size, kernel, shape) if shape else CASES[kernel](size, kernel)
    best = None
    for warps, stages in case.get("configs", [(4, 3)]):
        compiled = triton.compile(path, options={"num_warps": warps, "num_stages": stages})
        launch = lambda: compiled[case["grid"]](*case["args"])
        launch()
        torch.cuda.synchronize()
        expected = case["reference"]()
        # Within a tolerance relative to the result's largest magnitude: TF32 keeps a 10-bit mantissa, and two TF32
        # implementations round at different points, so a sum of K products differs by about 2^-11 sqrt(K) of its
        # scale, which no absolute tolerance holds for every K
        diff = (case["result"] - expected).abs().max().item()
        scale = expected.abs().max().item() or 1.0
        if diff > case["tolerance"] * scale:
            print("MISMATCH (%d warps, %d stages): largest difference %g, %.1e of the largest value (allowed %.0e)"
                  % (warps, stages, diff, diff / scale, case["tolerance"]))
            return 1
        ms = do_bench(launch)
        if best is None or ms < best[0]:
            best = (ms, warps, stages)
    torch_ms = do_bench(case["reference"])
    ms, warps, stages = best
    where = "x".join(map(str, shape)) if shape else str(size)
    print("%s, %s on %s: matches PyTorch" % (kernel, where, torch.cuda.get_device_name()))
    print("  Nova kernel: %.3f ms, %s (%d warps, %d stages)" % (ms, case["rate"](ms), warps, stages))
    print("  PyTorch:     %.3f ms, %s; Nova at %.0f%%" % (torch_ms, case["rate"](torch_ms), 100 * torch_ms / ms))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("ttir")
    p.add_argument("kernel", choices=sorted(CASES))
    p.add_argument("--size", type=int, help="elements (add) or the side of square matrices (matmul)")
    a = p.parse_args()
    if a.kernel == "add":
        return run(a.ttir, a.kernel, a.size or 1 << 26)
    if a.kernel == "decode":  # 32 sequences at 1024 and 8192 tokens of context
        return run(a.ttir, a.kernel, a.size) if a.size else run(a.ttir, a.kernel, 1024) | run(a.ttir, a.kernel, 8192)
    if a.kernel.startswith("attention"):  # 16 heads of 64 at sequence lengths 1024 and 4096
        if a.size:
            return run(a.ttir, a.kernel, a.size)
        return run(a.ttir, a.kernel, 1024) | run(a.ttir, a.kernel, 4096)
    if a.size:
        return run(a.ttir, a.kernel, a.size)
    # The step-A table's cases (compiler/kernels/README.md): large, middle, and sides not multiples of the tile
    status = 0
    for shape in [(4096, 4096, 4096), (1024, 1024, 1024), (1000, 999, 1001)]:
        status |= run(a.ttir, a.kernel, 0, shape)
    return status


if __name__ == "__main__":
    sys.exit(main())
