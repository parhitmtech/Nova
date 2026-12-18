"""The matvec variants run_sweep.py times on a GPU: one Nova kernel, y = W x, written for each block shape (rows a
program, columns a step), compiled by Nova to Triton IR in ttir/sweep/. gen_ttir.sh runs this; CI keeps the IR
current, so a SOL node needs no Nova compiler. (docs/KERNELS.md, L7: which shape the projections should use)

    python make_sweep.py NOVA_COMPILE
"""
import os
import subprocess
import sys
import tempfile

ROWS = [1, 2, 4, 8, 16]
COLS = [128, 256, 512, 1024, 2048]
MOST = 16384  # elements a block holds at most (rows x columns), so a program's tile stays in registers

TEMPLATE = """@kernel
def matvec_r{r}_c{c}(Tensor w, Tensor x, Tensor y, int rows, int cols):
    Block<int> r = tile.program_id(0) * {r} + tile.arange(0, {r})
    Block<int> c0 = tile.arange(0, {c})
    Block<float> acc = tile.zeros({r})
    for (int c = 0; c < cols; c += {c}):
        Block<int> cc = c + c0
        Block<float> wb = tile.load(w, tile.column(r) * cols + tile.row(cc), tile.column(r) < rows and tile.row(cc) < cols)
        acc = acc + tile.sum(wb * tile.row(tile.load(x, cc, cc < cols)), 1)
    tile.store(y, r, acc, r < rows)

ignite:
    print("a matvec variant for run_sweep.py")
"""


def shapes():
    return [(r, c) for r in ROWS for c in COLS if r * c <= MOST]


def main():
    nova_compile = sys.argv[1]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ttir", "sweep")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for r, c in shapes():
            src = os.path.join(tmp, "matvec_r%d_c%d.nova" % (r, c))
            with open(src, "w") as f:
                f.write(TEMPLATE.format(r=r, c=c))
            subprocess.run([nova_compile, src, "--emit=ttir", "-o", os.path.join(out, "matvec_r%d_c%d.ttir" % (r, c))],
                           check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
