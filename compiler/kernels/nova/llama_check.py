"""NovaLM's forward pass as Nova kernels, run on the CPU and checked against NovaLM (docs/KERNELS.md, L7).

    python llama_check.py --novalm PATH/novalm [--model m.nvw] [--tokens 5 17 9 ...]

The kernels of examples/kernels/llama.nova are compiled to Triton IR (nova-compile --emit=ttir) and run by
ttir_interp.py, in the order NovaLM's model.rs runs a token: embed, then per layer RMSNorm, the q, k and v
projections, RoPE, the key and value written into a paged pool (shuffled blocks, as NovaLM's cache), decode
attention over it, the output projection and the residual, RMSNorm, gate and up, SwiGLU, down and the residual;
then the final norm and the output layer. Each token's logits are compared with `novalm logits` on the same model:
the largest difference, and whether the next token (the argmax) is the same. Without --model, NovaLM's tiny random
model (novalm tiny) is used: small enough for CI, and its head dimension of 8 exercises the kernels' masks.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ttir_interp import F32, I32, Ptr, emit, to_bf16  # noqa: E402


def cdiv(a, b):
    return (a + b - 1) // b


def split_plan(capacity):
    """attend_split's parts, as NovaLM's gpu.rs chooses them: up to 16 parts of the cache's capacity, each a multiple
    of the kernel's 16 positions a step"""
    chunk = 16 * cdiv(cdiv(capacity, 16), 16)
    return chunk, cdiv(capacity, chunk)


def attend(run, q, pool_k, pool_v, table, lens, out, capacity, layer, layers, H, KV, D):
    """attend_split then attend_combine: decode attention over the paged pool, split along the sequence"""
    chunk, parts = split_plan(capacity)
    pm, pl, pacc = np.zeros(H * 16, F32), np.zeros(H * 16, F32), np.zeros(H * 16 * D, F32)
    P = lambda a: Ptr(a, None)
    run("attend_split", [P(q), P(pool_k), P(pool_v), P(table), P(lens), P(pm), P(pl), P(pacc), I32(chunk), I32(layer),
                         I32(layers), I32(H), I32(KV), I32(D), F32(1 / math.sqrt(D))], (parts, H, 1))
    run("attend_combine", [P(pm), P(pl), P(pacc), P(out), I32(parts), I32(D)], (H, 1, 1))
    return parts


ROWS = 1       # rows a layer projection's program takes (llama.nova's matvec kernels; NovaLM's gpu.rs ROWS)
HEAD_ROWS = 8  # and the output layer's (matvec_head)


class Llama:
    """The fused decode step, in the order NovaLM's src/gpu.rs launches it (and with its buffers): q, k and v's weights
    joined into one projection and gate and up into another, and nothing taken from the host per step: the position
    and length a state on the device (advance moves it on), RoPE's angles a table the kernels index by it, and the
    token kept on the device (argmax writes it, embed reads it). So every step's launches are the same, as the CUDA
    graph that replays them needs."""

    # The kernels that read a matrix: with bf16 matrices, their *_bf16 versions run instead (as gpu.rs launches them)
    MATRIX = {"embed", "norm_matvec", "matvec", "matvec_head", "matvec_add", "swiglu_matvec_add"}

    def __init__(self, nova_compile, source, weights_dir, bf16=False):
        names = ["embed", "norm_matvec", "rmsnorm", "matvec", "matvec_head", "matvec_add", "swiglu_matvec_add",
                 "rope_store", "attend_split", "attend_combine", "argmax_blocks", "argmax_final", "advance"]
        self.bf16 = bf16
        self.k = {n: emit(nova_compile, source, n + ("_bf16" if bf16 and n in self.MATRIX else "")) for n in names}
        # a matrix as the GPU holds it: f32, or bf16 bits (exact for a model stored in bf16)
        self.m = (lambda a: to_bf16(a)) if bf16 else (lambda a: a)
        self.c = json.load(open(os.path.join(weights_dir, "config.json")))
        self.w = lambda name: np.load(os.path.join(weights_dir, name + ".npy")).ravel().astype(F32)
        c = self.c
        self.hidden, self.layers = c["hidden_size"], c["num_hidden_layers"]
        self.heads, self.kv_heads = c["num_attention_heads"], c.get("num_key_value_heads", c["num_attention_heads"])
        self.hd = c.get("head_dim", self.hidden // self.heads)
        self.mlp, self.vocab = c["intermediate_size"], c["vocab_size"]
        self.eps, self.theta = F32(c.get("rms_norm_eps", 1e-5)), F32(c.get("rope_theta", 10000.0))
        self.tied = c.get("tie_word_embeddings", False)
        self.launches = 0
        self.joined = {}
        for l in range(self.layers):  # as gpu.rs joins them when it loads the model
            p = "model.layers.%d." % l
            self.joined[l] = (self.m(np.concatenate([self.w(p + "self_attn.%s_proj.weight" % x) for x in "qkv"])),
                              self.m(np.concatenate([self.w(p + "mlp.%s_proj.weight" % x) for x in ("gate", "up")])))

    def run(self, name, args, grid):
        self.launches += 1
        self.k[name].run(args, grid)

    def tables(self, positions):  # NovaLM's rope_angles for every position, in f32; and the lengths, p + 1
        half = self.hd // 2
        freq = F32(1) / np.power(self.theta, F32(2) * np.arange(half, dtype=F32) / F32(self.hd))
        a = np.arange(positions, dtype=F32)[:, None] * freq[None, :]
        return np.cos(a).astype(F32).ravel(), np.sin(a).astype(F32).ravel(), np.arange(1, positions + 1, dtype=I32)

    def logits(self, tokens):
        H, KV, D, L, hid = self.heads, self.kv_heads, self.hd, self.layers, self.hidden
        kv_dim, qkv_rows = KV * D, H * D + 2 * KV * D
        blocks = cdiv(len(tokens), 16) + 2
        pool_k, pool_v = np.zeros(blocks * L * 16 * kv_dim, F32), np.zeros(blocks * L * 16 * kv_dim, F32)
        table = np.random.default_rng(3).permutation(blocks).astype(I32)  # one sequence, its blocks shuffled
        capacity = len(tokens)
        cos, sin, _ = self.tables(capacity)
        embed = self.m(self.w("model.embed_tokens.weight"))
        head = embed if self.tied else self.m(self.w("lm_head.weight"))
        token = np.zeros(1, F32)  # the device's token: argmax writes it, embed reads it
        state = np.array([0, 1], F32)  # the position and the length after it
        x, xn, qkv, att = np.zeros(hid, F32), np.zeros(hid, F32), np.zeros(qkv_rows, F32), np.zeros(H * D, F32)
        gu, logits = np.zeros(2 * self.mlp, F32), np.zeros(self.vocab, F32)
        nb = cdiv(self.vocab, 1024)
        best, at = np.zeros(nb, F32), np.zeros(nb, F32)  # each block of logits' largest value and its first index
        P = lambda a: Ptr(a, None)
        out, argmaxes = [], []
        for t in tokens:
            token[0] = t  # the host writes the token while it feeds the prompt (here every one: logits are compared)
            self.run("embed", [P(embed), P(token), P(x), I32(hid)], (cdiv(hid, 64), 1, 1))
            for l in range(L):
                p = "model.layers.%d." % l
                wqkv, wgu = self.joined[l]
                self.run("norm_matvec", [P(x), P(self.w(p + "input_layernorm.weight")), P(wqkv), P(qkv),
                                         I32(qkv_rows), I32(hid), self.eps], (cdiv(qkv_rows, ROWS), 1, 1))
                self.run("rope_store", [P(qkv), P(cos), P(sin), P(state), P(pool_k), P(pool_v), P(table), I32(H),
                                        I32(KV), I32(D), I32(l), I32(L)], (H + KV, 1, 1))
                attend(self.run, qkv, pool_k, pool_v, table, state[1:], att, capacity, l, L, H, KV, D)
                self.run("matvec_add", [P(self.m(self.w(p + "self_attn.o_proj.weight"))), P(att), P(x), I32(hid), I32(H * D)],
                         (cdiv(hid, ROWS), 1, 1))
                self.run("rmsnorm", [P(x), P(self.w(p + "post_attention_layernorm.weight")), P(xn), I32(hid),
                                     self.eps], (1, 1, 1))
                self.run("matvec", [P(wgu), P(xn), P(gu), I32(2 * self.mlp), I32(hid)],
                         (cdiv(2 * self.mlp, ROWS), 1, 1))
                self.run("swiglu_matvec_add", [P(self.m(self.w(p + "mlp.down_proj.weight"))), P(gu), P(x), I32(hid),
                                               I32(self.mlp)], (cdiv(hid, ROWS), 1, 1))
            self.run("rmsnorm", [P(x), P(self.w("model.norm.weight")), P(xn), I32(hid), self.eps], (1, 1, 1))
            self.run("matvec_head", [P(head), P(xn), P(logits), I32(self.vocab), I32(hid)],
                     (cdiv(self.vocab, HEAD_ROWS), 1, 1))
            self.run("argmax_blocks", [P(logits), P(best), P(at), I32(self.vocab)], (nb, 1, 1))
            self.run("argmax_final", [P(best), P(at), P(token), I32(nb)], (1, 1, 1))
            self.run("advance", [P(state)], (1, 1, 1))
            out.append(logits.copy())
            argmaxes.append(int(token[0]))
        return out, argmaxes


def check_split(nova_compile, source):
    """attend_split and attend_combine at a longer context than the model check's, so that many parts are merged
    (and some are empty): 9 heads on 3 KV heads of 64, as SmolLM2, against NumPy's softmax attention"""
    k = {n: emit(nova_compile, source, n) for n in ("attend_split", "attend_combine")}
    run = lambda name, args, grid: k[name].run(args, grid)
    rng = np.random.default_rng(5)
    H, KV, D, L, layer = 9, 3, 64, 2, 1
    worst = 0.0
    for capacity, length in ((300, 300), (300, 45)):
        blocks = cdiv(capacity, 16)
        table = rng.permutation(blocks).astype(I32)
        pool_k = rng.standard_normal(blocks * L * 16 * KV * D).astype(F32)
        pool_v = rng.standard_normal(blocks * L * 16 * KV * D).astype(F32)
        q, out = rng.standard_normal(H * D).astype(F32), np.zeros(H * D, F32)
        parts = attend(run, q, pool_k, pool_v, table, np.array([length], F32), out, capacity, layer, L, H, KV, D)
        want = np.zeros(H * D, F32)
        for h in range(H):
            kvh = h // (H // KV)
            at = [((table[t // 16] * L + layer) * 16 + t % 16) * KV * D + kvh * D for t in range(length)]
            K = np.stack([pool_k[a:a + D] for a in at]).astype(np.float64)
            V = np.stack([pool_v[a:a + D] for a in at]).astype(np.float64)
            s = K @ q[h * D:(h + 1) * D] / math.sqrt(D)
            w = np.exp(s - s.max())
            want[h * D:(h + 1) * D] = (w / w.sum()) @ V
        worst = max(worst, float(np.max(np.abs(out - want))))
        print("split attention, %d of %d positions in %d parts: largest difference %.2e" % (length, capacity, parts,
                                                                                          float(np.max(np.abs(out - want)))))
    return worst <= 1e-5


def split_k(rows, cols, bb, target=216):
    """A batched projection's parts along its columns (split-K), as NovaLM's gpu_batch.rs chooses them: enough parts
    for about two programs a multiprocessor on an A100 (108), each part a multiple of the kernels' 64 columns.
    Returns (columns a part, parts)."""
    tiles, chunks = cdiv(rows, 16) * bb, cdiv(cols, 64)
    s = max(1, min(chunks, cdiv(target, tiles)))
    chunk = 64 * cdiv(chunks, s)
    return chunk, cdiv(cols, chunk)


def project(run, kind, w, x, y, rows, cols, B, chunk=None):
    """A batched projection, kind "matvec" (y = W x), "add" (y += W x) or "swiglu" (y += W silu(gate) * up): one
    kernel, or with split-K its parts then reduce_parts_b. chunk forces the parts' width (for the split check)."""
    bb = cdiv(B, 16)
    if chunk is None:
        chunk, parts = split_k(rows, cols, bb)
    else:
        parts = cdiv(cols, chunk)
    P = lambda a: Ptr(a, None)
    if parts == 1:
        name = {"matvec": "matvec_b", "add": "matvec_add_b", "swiglu": "swiglu_matvec_add_b"}[kind]
        run(name, [P(w), P(x), P(y), I32(rows), I32(cols), I32(B)], (cdiv(rows, 16), bb, 1))
        return parts
    scratch = np.zeros(parts * B * rows, F32)
    name = "swiglu_part_b" if kind == "swiglu" else "matvec_part_b"
    run(name, [P(w), P(x), P(scratch), I32(rows), I32(cols), I32(B), I32(chunk)], (cdiv(rows, 16), bb, parts))
    run("reduce_parts_b", [P(scratch), P(y), I32(rows), I32(B), I32(parts), I32(0 if kind == "matvec" else 1)],
        (cdiv(rows, 1024), B, 1))
    return parts


def check_projection_split(nova_compile, source):
    """The split-K kernels (matvec_part_b, swiglu_part_b, reduce_parts_b) against NumPy: 100 rows by 300 columns,
    5 sequences, in 3 parts of 128 columns (the tiny model's projections are too narrow to split)"""
    names = ["matvec_part_b", "swiglu_part_b", "reduce_parts_b", "matvec_b", "matvec_add_b", "swiglu_matvec_add_b"]
    k = {n: emit(nova_compile, source, n) for n in names}
    run = lambda name, args, grid: k[name].run(args, grid)
    rng = np.random.default_rng(11)
    rows, cols, B = 100, 300, 5
    w = rng.standard_normal(rows * cols).astype(F32)
    x = rng.standard_normal(B * cols).astype(F32)
    gu = rng.standard_normal(B * 2 * cols).astype(F32)
    y0 = rng.standard_normal(B * rows).astype(F32)
    W = w.reshape(rows, cols).astype(np.float64)
    g, u = gu.reshape(B, 2, cols)[:, 0].astype(np.float64), gu.reshape(B, 2, cols)[:, 1].astype(np.float64)
    want = {"matvec": (x.reshape(B, cols) @ W.T).ravel(),
            "add": y0 + (x.reshape(B, cols) @ W.T).ravel(),
            "swiglu": y0 + ((g / (1 + np.exp(-g)) * u) @ W.T).ravel()}
    worst = 0.0
    for kind in ("matvec", "add", "swiglu"):
        y = np.zeros(B * rows, F32) if kind == "matvec" else y0.copy()
        parts = project(run, kind, w, gu if kind == "swiglu" else x, y, rows, cols, B, chunk=128)
        worst = max(worst, float(np.max(np.abs(y - want[kind])) / np.max(np.abs(want[kind]))))
    print("split-K projections, %d rows by %d columns, %d sequences in %d parts: largest difference %.2e"
          % (rows, cols, B, parts, worst))
    return worst <= 1e-5


class BatchLlama(Llama):
    """llama_batch.nova's step for a batch of rows (L8), in the order NovaLM's batched GPU path launches it: each row
    one token of one sequence (its position and its sequence's block table in one shared paged pool). A sequence
    joins with part of its prompt as many rows in one step (prefill), then feeds one row a step, so steps mix prompt
    rows and decode rows."""

    NAMES = ["embed_b", "rmsnorm_b", "matvec_b", "matvec_add_b", "swiglu_matvec_add_b", "matvec_part_b",
             "swiglu_part_b", "reduce_parts_b", "rope_store_b", "attend_split_b", "attend_combine_b",
             "argmax_blocks_b", "argmax_final_b", "gather_rows_b"]

    def __init__(self, nova_compile, source, weights_dir):
        super().__init__(nova_compile, source.replace("llama_batch.nova", "llama.nova"), weights_dir)
        self.k = {n: emit(nova_compile, source, n) for n in self.NAMES}

    def logits(self, prompts, joins, prefill):
        """Sequence s joins at step joins[s] with its first prefill[s] tokens as rows of one step, then feeds the rest
        one a step. Every row goes through the output layer (gathered in reversed order, so gather_rows_b's indexing
        counts), so each sequence's logits at every position can be compared. Returns them, with the device's argmax
        at each position, and the steps taken."""
        H, KV, D, L, hid, V = self.heads, self.kv_heads, self.hd, self.layers, self.hidden, self.vocab
        kv_dim, qkv = KV * D, H * D + 2 * KV * D
        n = len(prompts)
        capacity = max(len(p) for p in prompts)
        max_blocks = cdiv(capacity, 16)
        pool_blocks = n * max_blocks + 3
        pool_k, pool_v = np.zeros(pool_blocks * L * 16 * kv_dim, F32), np.zeros(pool_blocks * L * 16 * kv_dim, F32)
        order = np.random.default_rng(4).permutation(pool_blocks).astype(I32)
        tables = order[:n * max_blocks].copy()  # sequence s's blocks: row s
        cos, sin, _ = self.tables(capacity)
        embed = self.w("model.embed_tokens.weight")
        head = embed if self.tied else self.w("lm_head.weight")
        chunk, parts = split_plan(capacity)
        P = lambda a: Ptr(a, None)
        out = [[] for _ in prompts]
        fed = [0] * n
        step = 0
        while any(f < len(p) for f, p in zip(fed, prompts)):
            rows = []  # (sequence, position, token)
            for s in range(n):
                if joins[s] > step or fed[s] == len(prompts[s]):
                    continue
                take = prefill[s] if fed[s] == 0 else 1
                for q in range(fed[s], min(fed[s] + take, len(prompts[s]))):
                    rows.append((s, q, prompts[s][q]))
            R = len(rows)
            if R == 0:
                step += 1
                continue
            tokens = np.array([t for _, _, t in rows], F32)
            pos = np.array([q for _, q, _ in rows], F32)
            seqs = np.array([s for s, _, _ in rows], I32)
            x, xn = np.zeros(R * hid, F32), np.zeros(R * hid, F32)
            qkvb, att = np.zeros(R * qkv, F32), np.zeros(R * H * D, F32)
            gu = np.zeros(R * 2 * self.mlp, F32)
            pm, pl, pacc = np.zeros(R * H * 16, F32), np.zeros(R * H * 16, F32), np.zeros(R * H * 16 * D, F32)
            self.run("embed_b", [P(embed), P(tokens), P(x), I32(hid)], (cdiv(hid, 64), R, 1))
            for l in range(L):
                p = "model.layers.%d." % l
                wqkv, wgu = self.joined[l]
                self.run("rmsnorm_b", [P(x), P(self.w(p + "input_layernorm.weight")), P(xn), I32(hid), self.eps],
                         (R, 1, 1))
                project(self.run, "matvec", wqkv, xn, qkvb, qkv, hid, R)
                self.run("rope_store_b", [P(qkvb), P(cos), P(sin), P(pos), P(seqs), P(pool_k), P(pool_v), P(tables),
                                          I32(H), I32(KV), I32(D), I32(l), I32(L), I32(max_blocks), I32(qkv)],
                         (H + KV, R, 1))
                self.run("attend_split_b", [P(qkvb), P(pool_k), P(pool_v), P(tables), P(pos), P(seqs), P(pm), P(pl),
                                            P(pacc), I32(chunk), I32(l), I32(L), I32(H), I32(KV), I32(D),
                                            I32(max_blocks), I32(qkv), F32(1 / math.sqrt(D))], (parts, H, R))
                self.run("attend_combine_b", [P(pm), P(pl), P(pacc), P(att), I32(parts), I32(H), I32(D)], (H, R, 1))
                project(self.run, "add", self.w(p + "self_attn.o_proj.weight"), att, x, hid, H * D, R)
                self.run("rmsnorm_b", [P(x), P(self.w(p + "post_attention_layernorm.weight")), P(xn), I32(hid),
                                       self.eps], (R, 1, 1))
                project(self.run, "matvec", wgu, xn, gu, 2 * self.mlp, hid, R)
                project(self.run, "swiglu", self.w(p + "mlp.down_proj.weight"), gu, x, hid, self.mlp, R)
            self.run("rmsnorm_b", [P(x), P(self.w("model.norm.weight")), P(xn), I32(hid), self.eps], (R, 1, 1))
            idx = np.arange(R - 1, -1, -1).astype(I32)  # every row, in reversed order
            O, nb = R, cdiv(V, 1024)
            gathered, logits = np.zeros(O * hid, F32), np.zeros(O * V, F32)
            best, at, chosen = np.zeros(O * nb, F32), np.zeros(O * nb, F32), np.zeros(O, F32)
            self.run("gather_rows_b", [P(xn), P(idx), P(gathered), I32(hid)], (cdiv(hid, 1024), O, 1))
            project(self.run, "matvec", head, gathered, logits, V, hid, O)
            self.run("argmax_blocks_b", [P(logits), P(best), P(at), I32(V), I32(nb)], (nb, O, 1))
            self.run("argmax_final_b", [P(best), P(at), P(chosen), I32(nb)], (O, 1, 1))
            for o, r in enumerate(idx):
                s, q, _ = rows[r]
                out[s].append((q, logits[o * V:(o + 1) * V].copy(), int(chosen[o])))
            for s, _, _ in rows:
                fed[s] += 1
            step += 1
        for s in range(n):
            out[s].sort(key=lambda e: e[0])
        return [[(lg, c) for _, lg, c in o] for o in out], step


def check_batch(a, root, model, dump):
    """Three sequences joining at steps 0, 3 and 7, each with the first 6, 5 or 4 tokens of its prompt in one step
    (prefill) and the rest one a step, prompts long enough to cross a block of 16 positions; each sequence's logits at
    every position against NovaLM's for its prompt alone"""
    rng = np.random.default_rng(9)
    vocab = json.load(open(os.path.join(dump, "config.json")))["vocab_size"]
    prompts = [rng.integers(1, min(vocab, 250), size=k).tolist() for k in (20, 17, 13)]
    joins, prefill = [0, 3, 7], [6, 5, 4]
    llama = BatchLlama(a.nova_compile, os.path.join(root, "examples", "kernels", "llama_batch.nova"), dump)
    got, steps = llama.logits(prompts, joins, prefill)
    worst, same, total = 0.0, 0, 0
    for s, prompt in enumerate(prompts):
        ref = subprocess.run([a.novalm, "logits", model] + [str(t) for t in prompt], check=True,
                             capture_output=True, text=True).stdout.split("\n")
        ref = [np.array([float(x) for x in line.split()], F32) for line in ref if line.strip()]
        for (g, chosen), r in zip(got[s], ref):
            worst = max(worst, float(np.max(np.abs(g - r)) / np.max(np.abs(r))))
            same += int(np.argmax(g) == np.argmax(r) == chosen)
            total += 1
    print("a batch of %d sequences (prompts of %s tokens, joining at steps %s with %s of them at once), %d steps"
          % (len(prompts), "/".join(str(len(p)) for p in prompts), "/".join(map(str, joins)),
             "/".join(map(str, prefill)), steps))
    print("largest difference from NovaLM's logits for each prompt alone, relative: %.2e (within %.0e)"
          % (worst, a.tolerance))
    print("the same next token at %d of %d positions (the argmax kernels' too)" % (same, total))
    ok = check_projection_split(a.nova_compile, os.path.join(root, "examples", "kernels", "llama_batch.nova"))
    return ok and worst <= a.tolerance and same == total


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, "..", "..", "..")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--novalm", required=True, help="NovaLM's command-line tool")
    p.add_argument("--nova-compile", default=os.path.join(root, "build", "mlir", "bin", "nova-compile"))
    p.add_argument("--model", help="a weights file (.nvw); NovaLM's tiny model if none")
    p.add_argument("--tokens", type=int, nargs="+", default=[5, 17, 9, 200, 33, 33, 101, 7])
    p.add_argument("--tolerance", type=float, default=1e-4, help="relative to the logits' largest magnitude")
    p.add_argument("--bf16", action="store_true",
                   help="the matrices in bf16, through the *_bf16 kernels (the tiny model then stored in bf16 too)")
    p.add_argument("--batch", action="store_true",
                   help="llama_batch.nova (L8): three sequences in one batch, each against NovaLM's logits alone")
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        model = a.model
        if not model:
            model = os.path.join(tmp, "tiny.nvw")
            subprocess.run([a.novalm, "tiny", model] + (["1", "--bf16"] if a.bf16 else []), check=True,
                           capture_output=True)
        dump = os.path.join(tmp, "weights")
        subprocess.run([a.novalm, "dump", model, dump], check=True, capture_output=True)
        if a.batch:
            ok = check_batch(a, root, model, dump)
            print("ok" if ok else "FAILED")
            return 0 if ok else 1
        ref = subprocess.run([a.novalm, "logits", model] + [str(t) for t in a.tokens], check=True,
                             capture_output=True, text=True).stdout.split("\n")
        ref = [np.array([float(x) for x in line.split()], F32) for line in ref if line.strip()]
        llama = Llama(a.nova_compile, os.path.join(root, "examples", "kernels", "llama.nova"), dump, a.bf16)
        got, argmaxes = llama.logits(a.tokens)
    worst, same = 0.0, 0
    for pos, (g, r) in enumerate(zip(got, ref)):
        err = float(np.max(np.abs(g - r)) / np.max(np.abs(r)))
        worst = max(worst, err)
        same += int(np.argmax(g) == np.argmax(r) == argmaxes[pos])  # the device's argmax too
    name = os.path.basename(a.model) if a.model else "NovaLM's tiny model"
    print("%s (%d layers, hidden %d, %d heads on %d KV heads of %d), %s matrices: %d tokens" %
          (name, llama.layers, llama.hidden, llama.heads, llama.kv_heads, llama.hd, "bf16" if a.bf16 else "f32",
           len(a.tokens)))
    print("largest difference from NovaLM's logits, relative: %.2e (within %.0e)" % (worst, a.tolerance))
    print("the same next token at %d of %d positions (the argmax kernel's too); %d launches a token"
          % (same, len(a.tokens), llama.launches // len(a.tokens)))
    ok = check_split(a.nova_compile, os.path.join(root, "examples", "kernels", "llama.nova"))
    ok = ok and worst <= a.tolerance and same == len(a.tokens)
    print("ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
