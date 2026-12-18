"""On a GPU (SOL): every matvec variant of ttir/sweep (make_sweep.py), at 1, 2, 4 and 8 warps, timed on each projection
shape of SmolLM2-135M, checked against PyTorch, and set beside cuBLAS (torch.mv): which block shape each projection
should take (docs/KERNELS.md, L7).

    python run_sweep.py
"""
import glob
import os
import re
import sys

import torch
import triton
from triton.testing import do_bench

# SmolLM2-135M's projections: (rows, columns) of W in y = W x
SHAPES = {
    "q/k/v (joined)": (960, 576),
    "gate/up (joined)": (3072, 576),
    "output projection": (576, 576),
    "down projection": (576, 1536),
    "output layer": (49152, 576),
}
WARPS = [1, 2, 4, 8]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    variants = []
    for path in sorted(glob.glob(os.path.join(here, "ttir", "sweep", "matvec_r*_c*.ttir"))):
        r, c = map(int, re.search(r"_r(\d+)_c(\d+)", path).groups())
        for w in WARPS:
            try:
                variants.append((r, c, w, triton.compile(path, options={"num_warps": w, "num_stages": 1})))
            except Exception as e:  # a shape Triton cannot lay out on this many warps
                print("r%d c%d %d warps: not compiled (%s)" % (r, c, w, str(e).splitlines()[0][:60]))
    print("%s: %d variants" % (torch.cuda.get_device_name(), len(variants)))
    failed = False
    for name, (rows, cols) in SHAPES.items():
        W = torch.randn(rows, cols, device="cuda")
        x = torch.randn(cols, device="cuda")
        y = torch.empty(rows, device="cuda")
        want = W @ x
        gbs = lambda ms: rows * cols * 4 / ms / 1e6
        results = []
        for r, c, w, k in variants:
            launch = lambda: k[(triton.cdiv(rows, r), 1, 1)](W, x, y, rows, cols)
            launch()
            torch.cuda.synchronize()
            if (y - want).abs().max().item() > 1e-4 * want.abs().max().item():
                print("MISMATCH r%d c%d %d warps on %s" % (r, c, w, name))
                failed = True
                continue
            results.append((do_bench(launch, warmup=25, rep=100), r, c, w))
        results.sort()
        ref = do_bench(lambda: torch.mv(W, x), warmup=25, rep=100)
        print("\n%s, %d x %d (%.1f MB of f32): cuBLAS %.1f us, %.0f GB/s" % (name, rows, cols, rows * cols * 4 / 1e6,
                                                                        ref * 1e3, gbs(ref)))
        for ms, r, c, w in results[:5]:
            print("  %2d rows x %4d columns, %d warps: %6.1f us, %4.0f GB/s, %3.0f%% of cuBLAS's time"
                  % (r, c, w, ms * 1e3, gbs(ms), 100 * ref / ms))
        cur = [t for t in results if (t[1], t[2], t[3]) == (4, 1024, 4)]
        if cur:
            print("  (now: 4 rows x 1024 columns, 4 warps: %.1f us)" % (cur[0][0] * 1e3))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
