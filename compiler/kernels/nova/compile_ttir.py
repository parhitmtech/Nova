"""Compile Triton IR that Nova wrote (nova-compile --emit=ttir) with Triton's own compiler, no GPU needed.

    python compile_ttir.py matmul.ttir [--arch 80] [--num-warps 4] [--num-stages 3] [--dump DIR] [--out DIR]

Triton parses the file with its dialects and takes it through Triton GPU IR and LLVM IR to PTX and a cubin, for
the GPU architecture given (sm_80, an A100, by default). Prints the kernel's PTX entry, the stages made, and what the
PTX holds of note: tensor-core instructions (mma) and asynchronous copies (cp.async, the software pipeline). With
--dump, writes each stage to DIR. With --out, writes the kernel as DIR/NAME.cubin and its launch facts as DIR/NAME.json
(warps, shared memory), which NovaLM's GPU forward pass loads (its src/gpu.rs). Exits non-zero if Triton rejects the
IR. (docs/KERNELS.md)
"""
import argparse
import os
import sys

import triton
from triton.backends.compiler import GPUTarget


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("ttir")
    p.add_argument("--arch", type=int, default=80, help="the CUDA compute capability, 80 for an A100")
    p.add_argument("--num-warps", type=int, default=4)
    p.add_argument("--num-stages", type=int, default=3)
    p.add_argument("--dump", help="a directory to write each stage's IR to")
    p.add_argument("--out", help="a directory to write NAME.cubin and NAME.json to, for NovaLM")
    a = p.parse_args()
    options = {"num_warps": a.num_warps, "num_stages": a.num_stages}
    kernel = triton.compile(a.ttir, target=GPUTarget("cuda", a.arch, 32), options=options)
    ptx = kernel.asm["ptx"]
    entries = [line.split()[2].rstrip("(") for line in ptx.splitlines() if line.startswith(".visible .entry")]
    mma = sum("mma.sync" in line for line in ptx.splitlines())
    copies = sum("cp.async.ca" in line or "cp.async.cg" in line for line in ptx.splitlines())
    print("triton %s, sm_%d: %s; stages %s" % (triton.__version__, a.arch, ", ".join(entries), ", ".join(sorted(kernel.asm))))
    print("ptx: %d mma, %d cp.async" % (mma, copies))
    if a.out:
        import json
        os.makedirs(a.out, exist_ok=True)
        name = kernel.metadata.name
        with open(os.path.join(a.out, name + ".cubin"), "wb") as f:
            f.write(kernel.asm["cubin"])
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump({"name": name, "num_warps": kernel.metadata.num_warps, "shared": kernel.metadata.shared}, f)
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        for stage, text in kernel.asm.items():
            mode = "wb" if isinstance(text, bytes) else "w"
            with open(os.path.join(a.dump, "kernel." + stage), mode) as f:
                f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
