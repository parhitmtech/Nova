"""Run Triton IR that Nova wrote on the CPU, with NumPy: a reference for what Nova's kernels compute, no GPU needed.

    python ttir_interp.py --check        each kernel of examples/kernels against NumPy (CI runs this)

Triton's compiler checks that Nova's IR is well formed and compiles (compile_ttir.py); this checks that it means the
right thing. It reads the forms nova-compile --emit=ttir writes (docs/KERNELS.md: tt.func, tt.get_program_id,
tt.make_range, tt.splat, tt.expand_dims, tt.trans, tt.broadcast, tt.addptr, tt.load, tt.store, tt.dot, tt.reduce, scf.for and
arith and math on blocks) and runs the kernel once per program of the launch grid, as a GPU would, in f32 and i32.
A load reads only where its mask is true. It is slow and exact: small problems only.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

F32, I32 = np.float32, np.int32
BF16 = np.uint16  # bf16 has no NumPy type: its bits, the upper half of an f32's


def to_bf16(x):
    """f32 to bf16 bits, rounded to nearest even, as PyTorch rounds"""
    bits = np.asarray(x, F32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(BF16)


class Ptr:
    """A pointer, or a block of pointers: a flat buffer and offsets into it"""

    def __init__(self, buf, offsets):
        self.buf, self.offsets = buf, offsets


def shape_of(t):  # tensor<64x32xf32> -> (64, 32); i32 -> ()
    m = re.match(r"tensor<([0-9x]+)x", t)
    return tuple(int(d) for d in m.group(1).split("x")) if m else ()


class Kernel:
    def __init__(self, text):
        lines = [l.strip() for l in text.splitlines()]
        head = next(i for i, l in enumerate(lines) if l.startswith("tt.func"))
        self.params = re.findall(r"(%arg\d+): ([^ ,){]+)", lines[head])
        self.body = []
        end = self.parse(lines, head + 1, self.body)
        assert lines[end] == "}", "a kernel ends with }"

    # A block of statements up to its closing }; returns the index of that line
    def parse(self, lines, i, out):
        while not lines[i].startswith("}"):
            line = lines[i]
            if " scf.for " in line or line.startswith("scf.for "):
                body = []
                i = self.parse(lines, i + 1, body)
                out.append(("for", line, body))
            elif '"tt.reduce"' in line:
                kind = "max" if "maxnumf" in lines[i + 2] else "sum"
                out.append(("reduce", line, kind, lines[i + 4]))
                i += 4  # ^bb0, the combining op, tt.reduce.return, then the closing line
            else:
                out.append(("op", line))
            i += 1
        return i

    def run(self, args, grid):
        for z in range(grid[2]):
            for y in range(grid[1]):
                for x in range(grid[0]):
                    env = {name: value for (name, _), value in zip(self.params, args)}
                    self.block(self.body, env, (x, y, z))

    def block(self, stmts, env, pid):
        for s in stmts:
            if s[0] == "op":
                self.op(s[1], env, pid)
            elif s[0] == "reduce":
                m = re.match(r'(%\S+) = "tt.reduce"\((%\S+)\) <\{axis = (\d+)', s[1])
                x, axis = env[m.group(2)], int(m.group(3))
                env[m.group(1)] = (x.max(axis=axis) if s[2] == "max" else x.sum(axis=axis, dtype=F32)).astype(F32)
            else:
                self.loop(s[1], s[2], env, pid)

    def loop(self, head, body, env, pid):
        m = re.match(r"(%\w+)(?::\d+)? = scf\.for (%\S+) = (%\S+) to (%\S+) step (%\S+)(?: iter_args\((.*?)\))?", head)
        if not m:
            m2 = re.match(r"scf\.for (%\S+) = (%\S+) to (%\S+) step (%\S+)", head)
            result, iv, lb, ub, st, carried = None, *m2.groups(), None
        else:
            result, iv, lb, ub, st, carried = m.groups()
        pairs = re.findall(r"(%\w+) = (%\w+)", carried or "")
        for a, init in pairs:
            env[a] = env[init]
        k = int(env[lb])
        while k < int(env[ub]):
            env[iv] = I32(k)
            self.block(body, env, pid)
            yield_line = next((l for l in reversed(body) if l[0] == "op" and l[1].startswith("scf.yield")), None)
            if yield_line:
                values = re.match(r"scf\.yield (.*?) :", yield_line[1]).group(1).split(", ")
                new = [env[v] for v in values]
                for (a, _), v in zip(pairs, new):
                    env[a] = v
            k += int(env[st])
        for i, (a, _) in enumerate(pairs):
            env[result if len(pairs) == 1 else "%s#%d" % (result, i)] = env[a]

    def op(self, line, env, pid):
        if line.startswith(("scf.yield", "tt.return")):
            return
        if line.startswith("tt.store "):
            m = re.match(r"tt\.store (%\S+), (%\S+)(?:, (%\S+))? :", line)
            p, v = env[m.group(1)], env[m.group(2)]
            mask = env[m.group(3)] if m.group(3) else np.ones(v.shape, bool)
            p.buf[p.offsets[mask]] = v[mask]
            return
        target, rest = line.split(" = ", 1)
        name, operands = rest.split(" ", 1)
        typ = operands.rsplit(" : ", 1)[1] if " : " in operands else ""
        val = lambda s: env[s.strip()]
        if name == "arith.constant":
            m = re.match(r"(dense<)?([^>: ]+)>? : (\S+)", operands)
            assert m, operands
            text, t = m.group(2), m.group(3)
            if "bf16" in t:  # a masked bf16 load's other value: only zero, whose bits are 0
                assert float(text) == 0.0, operands
                dtype, x = BF16, BF16(0)
            else:
                dtype = F32 if "f32" in t else (bool if "i1" in t else I32)
                x = dtype(float(text)) if dtype is F32 else (text == "true" if dtype is bool else I32(int(text)))
            env[target] = np.full(shape_of(t), x, dtype) if m.group(1) else x
        elif name == "tt.get_program_id":
            env[target] = I32(pid["xyz".index(operands[0])])
        elif name == "tt.make_range":
            s, e = int(re.search(r"start = (\d+)", operands).group(1)), int(re.search(r"end = (\d+)", operands).group(1))
            env[target] = np.arange(s, e, dtype=I32)
        elif name == "tt.splat":
            x, t = operands.split(" : ")[0], operands.split(" -> ")[1]
            v = val(x)
            env[target] = Ptr(v.buf, np.full(shape_of(t), 0, np.int64)) if isinstance(v, Ptr) else \
                np.full(shape_of(t), v, np.asarray(v).dtype)
        elif name == "tt.trans":  # tt.trans %x {order = array<i32: 1, 0>} : A x B -> B x A
            env[target] = np.ascontiguousarray(np.transpose(val(operands.split(" ")[0])))
        elif name == "tt.expand_dims":
            x, axis = operands.split(" ")[0], int(re.search(r"axis = (\d+)", operands).group(1))
            env[target] = np.expand_dims(val(x), axis)
        elif name == "tt.broadcast":
            x, t = operands.split(" : ")[0], operands.split(" -> ")[1]
            v = val(x)
            env[target] = Ptr(v.buf, np.broadcast_to(v.offsets, shape_of(t))) if isinstance(v, Ptr) else \
                np.broadcast_to(v, shape_of(t)).copy()
        elif name == "tt.bitcast":  # a pointer read as other elements: the buffer viewed as them
            x, t = operands.split(" : ")[0], operands.split(" -> ")[1]
            dtype = I32 if "i32" in t else (BF16 if "bf16" in t else F32)
            env[target] = Ptr(val(x).buf.view(dtype), val(x).offsets)
        elif name == "tt.addptr":
            p, o = [s.strip() for s in operands.split(" : ")[0].split(",")]
            env[target] = Ptr(val(p).buf, val(p).offsets + val(o).astype(np.int64))
        elif name == "tt.load":
            parts = [s.strip() for s in operands.split(" : ")[0].split(",")]
            p = val(parts[0])
            mask = val(parts[1]) if len(parts) > 1 else np.ones(p.offsets.shape, bool)
            other = val(parts[2]) if len(parts) > 2 else np.zeros(p.offsets.shape, p.buf.dtype)
            safe = np.where(mask, p.offsets, 0)
            env[target] = np.where(mask, p.buf[safe], other).astype(p.buf.dtype)
        elif name == "tt.dot":
            a, b, c = [s.strip() for s in operands.split(" : ")[0].split(",")[:3]]
            # tf32x3 (three tensor-core products of each input's high and low parts) is taken as exact f32
            tf32 = "inputPrecision = tf32 " in operands or operands.rstrip().endswith("inputPrecision = tf32")
            x, y = val(a), val(b)
            if tf32:  # inputs rounded to TF32's 10-bit mantissa
                x, y = round_tf32(x), round_tf32(y)
            env[target] = (val(c) + x.astype(np.float64) @ y.astype(np.float64)).astype(F32)
        elif name == "math.exp":
            env[target] = np.exp(val(operands.split(" : ")[0])).astype(F32)
        elif name == "math.sqrt":
            env[target] = np.sqrt(val(operands.split(" : ")[0])).astype(F32)
        elif name in ("arith.cmpi", "arith.cmpf"):
            pred, a, b = [s.strip() for s in operands.split(" : ")[0].split(",")]
            x, y = val(a), val(b)
            ops = {"slt": np.less, "sgt": np.greater, "sle": np.less_equal, "sge": np.greater_equal, "eq": np.equal,
                   "ne": np.not_equal, "olt": np.less, "ogt": np.greater, "ole": np.less_equal, "oge": np.greater_equal,
                   "oeq": np.equal, "une": np.not_equal}
            env[target] = ops[pred](x, y)
        elif name == "arith.select":
            c, a, b = [s.strip() for s in operands.split(" : ")[0].split(",")]
            env[target] = np.where(val(c), val(a), val(b))
        elif name == "arith.negf":
            env[target] = -val(operands.split(" : ")[0])
        elif name == "arith.extf":  # bf16 (its bits, as uint16) widened to f32: the bits in the upper half
            x = np.asarray(val(operands.split(" : ")[0]), BF16)
            env[target] = (x.astype(np.uint32) << 16).view(F32)
        elif name in ("arith.sitofp", "arith.fptosi"):
            x = val(operands.split(" : ")[0])
            env[target] = np.asarray(x).astype(F32 if name == "arith.sitofp" else I32)
        else:
            a, b = [s.strip() for s in operands.split(" : ")[0].split(",")]
            x, y = val(a), val(b)
            f = {"arith.addi": np.add, "arith.subi": np.subtract, "arith.muli": np.multiply, "arith.addf": np.add,
                 "arith.subf": np.subtract, "arith.mulf": np.multiply, "arith.divf": np.divide,
                 "arith.maxnumf": np.fmax, "arith.andi": np.logical_and, "arith.ori": np.logical_or,
                 "arith.remsi": np.fmod}.get(name)
            if name == "arith.divsi":
                r = np.trunc(np.asarray(x, np.float64) / np.asarray(y, np.float64)).astype(I32)
            elif f is None:
                raise NotImplementedError(name)
            else:
                r = f(x, y)
            if "f32" in typ:
                r = np.asarray(r, F32)
            elif "i32" in typ:
                r = np.asarray(r, I32)
            env[target] = r if np.ndim(r) else r[()]


def round_tf32(x):
    bits = np.asarray(x, F32).view(np.uint32)
    return ((bits + 0x1000) & np.uint32(0xFFFFE000)).view(F32)  # round to nearest, 10 mantissa bits kept


# ---- the examples, against NumPy -------------------------------------------------------------------------------

def emit(nova_compile, source, kernel):
    out = subprocess.run([nova_compile, source, "--emit=ttir", "--kernel=" + kernel, "-o", "-"],
                         check=True, capture_output=True, text=True)
    return Kernel(out.stdout)


def check(nova_compile, examples):
    rng = np.random.default_rng(1)
    failures = 0

    def report(what, got, want, tol):
        nonlocal failures
        err = float(np.max(np.abs(got - want)))
        ok = err <= tol
        failures += not ok
        print("%-34s largest difference %.2e (within %.0e): %s" % (what, err, tol, "ok" if ok else "FAILED"))

    # add: 3000 elements, three blocks of 1024, the last masked
    k = emit(nova_compile, os.path.join(examples, "add.nova"), "add")
    n = 3000
    x, y, out = rng.random(n, dtype=F32), rng.random(n, dtype=F32), np.zeros(n, F32)
    k.run([Ptr(x, None), Ptr(y, None), Ptr(out, None), I32(n)], ((n + 1023) // 1024, 1, 1))
    report("add, 3000", out, (x + y) * 2 if "2.0" in open(os.path.join(examples, "add.nova")).read() else x + y, 1e-6)

    # matmul: sides not multiples of the tile, so every edge is masked
    for kernel, tol in (("matmul", 1e-3), ("matmul_tf32", 3e-2)):
        k = emit(nova_compile, os.path.join(examples, "matmul.nova"), kernel)
        M, N, K = 70, 90, 45
        a, b, c = rng.standard_normal((M, K), F32), rng.standard_normal((K, N), F32), np.zeros(M * N, F32)
        k.run([Ptr(a.ravel(), None), Ptr(b.ravel(), None), Ptr(c, None), I32(M), I32(N), I32(K)],
              ((M + 63) // 64, (N + 63) // 64, 1))
        report("%s, %dx%dx%d" % (kernel, M, N, K), c.reshape(M, N), a.astype(np.float64) @ b, tol)

    # attention: 2 heads, 100 rows (two blocks of keys, the second masked)
    for kernel, tol in (("attention", 1e-4), ("attention_tf32", 3e-2)):
        k = emit(nova_compile, os.path.join(examples, "attention.nova"), kernel)
        H, N, D = 2, 100, 64
        q, kk, v = (rng.standard_normal((H, N, D), F32) for _ in range(3))
        o = np.zeros(H * N * D, F32)
        scale = F32(1 / np.sqrt(D))
        k.run([Ptr(q.ravel(), None), Ptr(kk.ravel(), None), Ptr(v.ravel(), None), Ptr(o, None), I32(N), scale],
              ((N + 63) // 64, H, 1))
        s = np.einsum("hnd,hmd->hnm", q.astype(np.float64), kk) * scale
        p = np.exp(s - s.max(axis=2, keepdims=True))
        want = np.einsum("hnm,hmd->hnd", p / p.sum(axis=2, keepdims=True), v)
        report("%s, %d heads x %d x %d" % (kernel, H, N, D), o.reshape(H, N, D), want, tol)
    # decode over a paged KV cache: each sequence's keys and values made first, then scattered into a pool of blocks
    # through a shuffled block table, as NovaLM's cache lays them out (kv.rs); the kernel reads them back through the
    # tables, and is compared with plain attention on the sequences' own keys and values
    k = emit(nova_compile, os.path.join(examples, "decode.nova"), "decode")
    lens, heads, kv_heads, layers, layer, D, BT = [5, 70, 130], 4, 2, 2, 1, 64, 16
    S, max_blocks = len(lens), max((n + BT - 1) // BT for n in lens)
    blocks = sum((n + BT - 1) // BT for n in lens) + 3  # a few spare
    kv_dim = kv_heads * D
    pool_k, pool_v = np.zeros((blocks, layers, BT, kv_dim), F32), np.zeros((blocks, layers, BT, kv_dim), F32)
    free = list(rng.permutation(blocks))
    tables = np.zeros((S, max_blocks), I32)
    seq_k, seq_v = [], []
    for s, n in enumerate(lens):
        kk, vv = rng.standard_normal((n, kv_heads, D), F32), rng.standard_normal((n, kv_heads, D), F32)
        seq_k.append(kk), seq_v.append(vv)
        for b in range((n + BT - 1) // BT):
            tables[s, b] = free.pop()
        for p in range(n):  # every layer holds something; only 'layer' is this one's
            pool_k[tables[s, p // BT], layer, p % BT] = kk[p].ravel()
            pool_v[tables[s, p // BT], layer, p % BT] = vv[p].ravel()
            pool_k[tables[s, p // BT], 1 - layer, p % BT] = 7.0  # the other layer: must not be read
    q = rng.standard_normal((S, heads, D), F32)
    out = np.zeros(S * heads * D, F32)
    scale = F32(1 / np.sqrt(D))
    k.run([Ptr(q.ravel(), None), Ptr(pool_k.ravel(), None), Ptr(pool_v.ravel(), None), Ptr(tables.ravel(), None),
           Ptr(np.array(lens, I32), None), Ptr(out, None), I32(max(lens)), I32(max_blocks), I32(layer), I32(layers),
           I32(heads), I32(kv_heads), scale], (S, heads, 1))
    want = np.zeros((S, heads, D))
    for s, n in enumerate(lens):
        for h in range(heads):
            kvh = h // (heads // kv_heads)
            sc = seq_k[s][:, kvh].astype(np.float64) @ q[s, h] * scale
            p = np.exp(sc - sc.max())
            want[s, h] = (p / p.sum()) @ seq_v[s][:, kvh]
    report("decode, paged, lengths 5/70/130", out.reshape(S, heads, D), want, 1e-4)
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("--check", action="store_true", help="run each example kernel against NumPy")
    p.add_argument("--nova-compile", default=os.path.join(here, "..", "..", "..", "build", "mlir", "bin", "nova-compile"))
    p.add_argument("--examples", default=os.path.join(here, "..", "..", "..", "examples", "kernels"))
    a = p.parse_args()
    if not a.check:
        p.print_help()
        return 0
    return 1 if check(a.nova_compile, a.examples) else 0


if __name__ == "__main__":
    sys.exit(main())
