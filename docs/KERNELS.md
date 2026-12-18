# GPU kernels in Nova

Nova's `@kernel` functions are GPU kernels written on blocks of values, as Triton's are. They are lowered through
Nova's own MLIR pipeline to Triton IR, and Triton's compiler takes them from there to PTX. This is step D of
[ROADMAP.md](ROADMAP.md). It joins the two tracks the project had kept apart: the compiler (front end, `nova`
dialect, lowering) and the GPU kernels (`compiler/kernels/`, CUDA and Triton matmuls measured against cuBLAS).

Status:
- **D1 built:** vector kernels, with program ids, ranges, masked loads and stores, and elementwise arithmetic.
- **D2 built:** 2D blocks, `tile.dot`, and loops; the matmul is written in Nova (§4).
- **D3 built:** reductions, `exp`, `maximum` and `where`; FlashAttention's forward pass is written in Nova (§5).
- **Checked on the CPU:** every kernel's Triton IR runs in a NumPy interpreter against NumPy (§3).
- **D4 built:** `tile.load_int`, and decode attention over NovaLM's paged KV cache, written in Nova (§6).
- **L7, the CPU-checkable part, built:** NovaLM's whole decode step written as Nova kernels, checked against NovaLM
  on SmolLM2-135M (§7).
- **L7, on a GPU:** NovaLM launches these kernels through the CUDA driver. On an A100 it generates SmolLM2-135M's
  tokens exactly as its CPU path does, 73 of 73 (§7).
- **Next:** speed, starting with launches and occupancy (§7, §8).

## 1. A kernel

```
@kernel
def add(Tensor x, Tensor y, Tensor out, int n):
    int pid = tile.program_id(0)
    Block<int> offsets = pid * 1024 + tile.arange(0, 1024)
    Block<bool> inside = offsets < n
    Block<float> a = tile.load(x, offsets, inside)
    Block<float> b = tile.load(y, offsets, inside)
    tile.store(out, offsets, a + b, inside)
```

A launch runs the kernel once per *program* on a grid; `tile.program_id(0)` is this one's index. A `Block<T>` holds
one value per lane, and its size is fixed when the kernel is compiled (`tile.arange(0, 1024)`, a power of two, as
Triton's must be). Arithmetic and comparisons apply lane by lane, and a scalar meeting a block is the same in every
lane. `tile.load(x, offsets, mask)` reads the elements of a Tensor parameter at a block of offsets, giving 0 where
the mask is false; `tile.store` writes them. That is Triton's programming model: blocks, not threads, with the
compiler deciding how a block is spread over a program's threads (its layouts).

The check pass knows kernels:
- a kernel takes Tensor, int and float parameters and returns nothing;
- `tile.*` exists only inside kernels;
- block arithmetic needs numbers of one kind (`Block<int> + Block<float>` is an error that says to convert);
- `tile.arange` takes constant bounds;
- Nova code cannot call a kernel (it is launched, not called).

The interpreter skips kernels, so a program with kernels still runs there.

## 2. Through MLIR to Triton IR

```
Nova @kernel ──nova-lower──▶ tile dialect ──--tile-to-ttir──▶ Triton IR (text) ──triton.compile──▶ TTGIR ▶ LLVM IR ▶ PTX
```

**The tile dialect** (`include/Tile/`) is Nova's level above Triton IR:
- **the kernel:** a `func.func` marked `tile.kernel`, with Tensor parameters as `!tile.ptr<f32>`, ints as `i32` and
  floats as `f32` (Triton's types; a double literal in a kernel is `f32`);
- **blocks:** builtin ranked tensors, and arithmetic on them is plain `arith`, elementwise, as in Triton;
- **its own ops:** only what is not arithmetic: `tile.program_id`, `tile.arange`, `tile.splat`, `tile.load` and
  `tile.store`;
- **verifiers:** a range's length matches its type and is a power of two, offsets and masks have one shape, and a
  pointer's element type is what is loaded or stored.

**Triton IR as text.** Triton is built on its own MLIR and LLVM, pinned to versions of its own. Linking its dialects
into Nova (LLVM 20) would tie Nova's build to Triton's. So `--tile-to-ttir` writes Triton IR as text, the way a
front end writes C, and Triton's compiler parses it with its own dialects (`triton.compile` on a `.ttir` file).
The forms are Triton's own, as its dumps show them (`compiler/kernels/triton/ir/`):
- a kernel is a `tt.func` whose pointer arguments are marked `tt.divisibility = 16` (PyTorch aligns its data);
- `tile.program_id` and `tile.arange` become `tt.get_program_id` and `tt.make_range`;
- a load or store through a pointer becomes `tt.splat` of the pointer to a block of pointers, `tt.addptr` of the
  offsets, then `tt.load` (masked lanes get 0, `tt.load`'s *other*) or `tt.store`.

The cost of text is no type-checked link between the two. Tests cover it: Triton's compiler itself is the check (§3).

## 3. Tools and tests

```
nova-lower add.nova                          the tile dialect
nova-compile add.nova --emit=ttir -o add.ttir   Triton IR (without --emit=ttir the kernels are left out)
nova-translate --tile-to-ttir kernels.mlir   the same, from the tile dialect
python compiler/kernels/nova/compile_ttir.py add.ttir [--dump DIR]   Triton's compiler: TTGIR, LLVM IR, PTX, cubin
python compiler/kernels/nova/run_kernel.py add.ttir add   on a GPU: launched on PyTorch tensors, checked and timed
sbatch compiler/kernels/nova/run_sol.sh      all of it on a SOL A100 (from the IR committed in ttir/: gen_ttir.sh
                                             writes it, CI keeps it current, so SOL needs no Nova compiler)
```

Checked locally and in CI:
- `test/Tile/ops.mlir`: the dialect's text and its verifier's errors;
- `test/Tile/ttir.mlir`: the Triton IR written;
- `test/Kernel/add.nova`: Nova to the tile dialect and to Triton IR, with the host program still running;
- `test/Kernel/errors.nova`: the check pass's errors;
- `test/Kernel/triton.nova`: Triton 3.2's own compiler takes Nova's IR to a cubin for sm_80 with no GPU. CI
  installs Triton for this; locally it runs when `NOVA_TRITON_PYTHON` names a Python that has Triton.
- `test/Kernel/semantics.nova`: what the IR computes. `compiler/kernels/nova/ttir_interp.py` reads the forms Nova
  writes and runs a kernel on the CPU with NumPy, program by program over the launch grid, in f32 and i32. It reads
  only where a load's mask is true and rounds `tt.dot`'s inputs for TF32. Each example kernel is compared with
  NumPy, at sizes whose edges are masked:

| Kernel | Problem | Largest difference |
|---|---|---|
| `add` | 3000 elements | 0 |
| `matmul` | 70 x 90 x 45 | 1.7e-6 |
| `matmul_tf32` | 70 x 90 x 45 | 1.0e-2 (TF32's rounding) |
| `attention` | 2 heads x 100 rows x 64 | 8.7e-8 |
| `attention_tf32` | 2 heads x 100 rows x 64 | 3.2e-4 |
| `decode` | 3 sequences (5, 70, 130 tokens) in a paged pool, 4 query heads on 2 KV heads | 2.9e-7 |

So both halves are checked without a GPU: Triton accepts the IR and compiles it, and the IR means the right thing.
Speed on a GPU is measured on SOL (§8).

## 4. The matmul in Nova (D2)

```
@kernel
def matmul_tf32(Tensor a, Tensor b, Tensor c, int M, int N, int K):
    Block<int> rm = tile.program_id(0) * 64 + tile.arange(0, 64)
    Block<int> rn = tile.program_id(1) * 64 + tile.arange(0, 64)
    Block<int> rk = tile.arange(0, 32)
    Block<float> acc = tile.zeros(64, 64)
    for (int k = 0; k < K; k += 32):
        Block<int> ka = k + rk
        Block<float> x = tile.load(a, tile.column(rm) * K + tile.row(ka), tile.column(rm) < M and tile.row(ka) < K)
        Block<float> y = tile.load(b, tile.column(ka) * N + tile.row(rn), tile.column(ka) < K and tile.row(rn) < N)
        acc = tile.dot_tf32(x, y, acc)
    tile.store(c, tile.column(rm) * N + tile.row(rn), acc, tile.column(rm) < M and tile.row(rn) < N)
```

(`examples/kernels/matmul.nova`, with `matmul`, the same in exact FP32.) What D2 added for it:
- **2D blocks.** Nova has no `x[:, None]`, so `tile.column(b)` and `tile.row(b)` make a 1D block N x 1 or 1 x N
  (`tt.expand_dims`). An N x 1 and a 1 x M block broadcast against each other to N x M (`tt.broadcast` on each), so
  `tile.column(rm) * K + tile.row(ka)` is the 64 x 32 block of A's offsets, and `and` joins two masks.
- **The block product.** `tile.dot(a, b, acc)` is `tt.dot` in exact FP32, and `tile.dot_tf32` the same on tensor
  cores (`inputPrecision = tf32`), with sides of at least 16, as Triton's.
- **`tile.zeros(m, n)`**, a dense constant.
- **Loops.** `for (int k = a; k < b; k += step)` in a kernel is an `scf.for` on i32 that carries the variables its
  body assigns (here the accumulator) as `iter_args`, written in the form Triton's dumps have. Other loops are an
  error for now.
- **Tidier IR.** `--emit=ttir` merges common subexpressions first (`tile.column(rm)` is written three times) and takes
  `--kernel=NAME`, since Triton compiles one kernel per module.

What Triton's compiler then does with it, as checked in CI (`test/Kernel/triton.nova`):
- the loop is software-pipelined, the next K step's tiles copied with `cp.async` while this one computes;
- the TF32 kernel's PTX has 32 tensor-core `mma.sync.aligned.m16n8k8 ... tf32` instructions, and the FP32 one none;
- this is what step A's pipelined CUDA kernel does by hand, here from 12 lines of Nova.

On SOL, `run_kernel.py` compiles each with four launch configurations (4 or 8 warps, 2 to 4 stages), keeps the
fastest, checks against PyTorch, and sets its rate beside cuBLAS's on step A's cases (4096³, 1024³, 1000 x 999 x
1001). Those numbers are not measured yet; they go here, next to step A's table, once run.

## 5. FlashAttention in Nova (D3)

```
for (int start = 0; start < N; start += 64):
    Block<int> keys = start + tile.arange(0, 64)
    Block<float> kt = tile.load(k, head + tile.row(keys) * 64 + tile.column(dims), tile.row(keys) < N)
    Block<float> s = tile.dot(qb, kt, tile.zeros(64, 64)) * scale
    s = tile.where(tile.row(keys) < N, s, -1.0e30)
    Block<float> mnew = tile.maximum(m, tile.max(s, 1))
    Block<float> p = tile.exp(s - tile.column(mnew))
    Block<float> alpha = tile.exp(m - mnew)
    l = l * alpha + tile.sum(p, 1)
    Block<float> vb = tile.load(v, head + tile.column(keys) * 64 + tile.row(dims), tile.column(keys) < N)
    acc = tile.dot(p, vb, acc * tile.column(alpha))
    m = mnew
```

(`examples/kernels/attention.nova`: the loop of `attention`. `attention_tf32` has both products on tensor cores.)
Each program takes 64 rows of Q of one head and walks the keys and values 64 at a time. The N x N scores are never
held. Per row it keeps a running maximum m and a running sum l of the exponentials. When a block of keys raises a
row's maximum, what came before is scaled by `exp(m_old - m_new)`, the online softmax (Milakov and Gimelshein,
2018) that FlashAttention (Dao et al., 2022) tiles.

What D3 added for it:
- **Reductions.** `tile.max(b, axis)` and `tile.sum(b, axis)` are `tt.reduce`, written in its generic form with
  the combining op (`arith.maxnumf`, `arith.addf`) in its region, as Triton's front end writes it.
- **Elementwise ops.** `tile.exp` is `math.exp`, `tile.maximum` is `arith.maxnumf`, and `tile.where(mask, a, b)` is
  `arith.select`.
- **Broadcasting.** Masks and stored values broadcast to the offsets' shape, so a 64 x 1 mask of rows covers a
  64 x 64 block.
- **K transposed by loading.** K^T is loaded with its offsets transposed (`tile.row(keys) * 64 + tile.column(dims)`),
  so no transpose op is needed.

Triton compiles both (CI): the loop over keys is pipelined (48 `cp.async`), and the TF32 kernel has 128 `mma`
instructions for its two products. The NumPy interpreter matches exact attention to 8.7e-8 (§3). On SOL,
`run_kernel.py` sets it beside PyTorch's `scaled_dot_product_attention` (16 heads, sequences of 1024 and 4096). Not
yet run.

What it leaves out, as FlashAttention's first version did not:
- causal masking (a `where` on `rows >= keys`, and stopping the loop at the diagonal);
- fp16 and bf16 inputs (Nova's blocks are f32 for now);
- a head dimension other than 64.

## 6. Decode attention over a paged KV cache (D4)

Generating a token runs attention for one query row per sequence, against every key and value the sequence has. In
NovaLM those live in a paged pool (L3): blocks of 16 positions shared by all sequences, each sequence a block table.
The kernel reads them where they are, in NovaLM's own layout (`kv.rs`). Position p of layer l is in block
`table[p / 16]`, at `((block * layers + l) * 16 + p % 16) * kv_dim + kv_head * 64`:

```
for (int start = 0; start < max_len; start += 64):
    Block<int> t = start + dims
    Block<bool> live = t < len
    Block<int> block = tile.load_int(tables, s * max_blocks + t / 16, live)
    Block<int> base = ((block * layers + layer) * 16 + t % 16) * (kv_heads * 64) + kvh * 64
    Block<float> kb = tile.load(keys, tile.column(base) + tile.row(dims), tile.column(live))
    Block<float> sc = tile.sum(tile.row(qv) * kb, 1) * scale
    ...                                    # the online softmax of D3, over one row
    acc = acc * alpha + tile.sum(p * vb, 0)
```

(`examples/kernels/decode.nova`.) One program per (sequence, query head), with grouped-query attention: query head h
reads key-value head `h / (heads / kv_heads)`. What D4 added:
- **`tile.load_int`.** It reads int32 data (the block tables, the lengths) through a Tensor parameter: `tt.bitcast`
  of the pointer, then a load that gives 0 where masked.
- **A gather in the loop.** Each position's block is looked up as the loop walks the sequence: a gather through the
  block table, no copy of the sequence into place first. That is PagedAttention's point.
- **No matrix product.** With one query row there is none to give `tt.dot` (it needs 16 rows). The scores are
  `sum(q * K, 1)` and the output `sum(p * V, 0)`, elementwise and reduced.
- **Lengths in a block.** Each sequence's length comes in as a block of one value (`lens[s + 0 * dims]`), so a
  sequence shorter than `max_len` masks its tail.

The NumPy check (§3) is independent of the layout's formula. It makes each sequence's keys and values first, scatters
them into a pool through shuffled block tables, writes a value of 7 into the layer the kernel must not read, and
compares the kernel with plain attention on the originals: 2.9e-7. Triton compiles it. Its PTX has no `cp.async`:
the loads are gathers through the table, which Triton's pipeliner leaves synchronous. That is a cost to measure on
SOL, and the place a hand-tuned PagedAttention kernel prefetches the next block's number.

On SOL, `run_kernel.py` sets it beside PyTorch gathering each sequence into place and calling
`scaled_dot_product_attention`: 32 sequences, 32 query heads on 8 KV heads, contexts of 1024 and 8192, reported as
GB/s of keys and values read. Not yet run.

Limits, as NovaLM's cache has them: blocks of 16 positions, head dimension 64, f32 keys and values. NovaLM's
SmolLM2-135M has a head dimension of 64; a larger model would need a second size.

## 7. NovaLM's decode step as Nova kernels (L7, on the CPU)

`examples/kernels/llama.nova` is everything NovaLM's `model.rs` does for one token, as kernels in its layout and
arithmetic:

| Kernel | Does | Its form |
|---|---|---|
| `embed` | the token's row of the embedding table | the token read from the device (the last argmax), `int(...)` of a block |
| `norm_matvec` | `y = W (RMSNorm(x) * w)`: q/k/v (one joined matrix) | each program recomputes the norm (`tile.sqrt`), then 1 row over 1024 columns at a time, 8 warps |
| `rmsnorm` | `RMSNorm(x) * w` once, one program | the input of gate/up and of the output layer |
| `matvec` | `y = W x`: gate/up (joined) | 1 row a program, 1024 columns at a time, 8 warps |
| `matvec_head` | the same for the output layer (49,152 rows for SmolLM2) | 8 rows a program, 8 warps |
| `rope_store` | every head rotated (`rotate_half`), and this position's key and value into the paged pool | q's heads and k's side by side, one launch; the angles a table indexed by position; the programs of k's heads also write the rotated key and its value, in NovaLM's `kv.rs` layout |
| `attend_split` | decode attention over the pool, split along the sequence | program (part, head) takes a part of the positions, 16 at a time, and leaves its largest score, sum of weights and weighted values; up to 16 parts; any head dimension up to 64 (masked) |
| `attend_combine` | each head's parts summed | rescaled to the largest score of all parts, as FlashAttention's online softmax does between blocks |
| `matvec_add` | `y += W x`: the output projection into the residual | 1 row a program, 1024 columns at a time, 8 warps |
| `swiglu_matvec_add` | `y += W (silu(gate) * up)`: the down projection into the residual | SwiGLU computed as the projection reads its input; 1 row a program, 1024 columns, 8 warps |
| `argmax_blocks`, `argmax_final` | the next token, on the device | each block of 1024 logits' largest value and its first index in parallel, then the blocks: the first index of the largest value, as NovaLM's argmax; one number comes back |
| `advance` | the position and the length, one on | the state `rope_store` and `attend_split` read |

A layer is 8 launches. The first GPU version, with a kernel per operation (`rmsnorm`, `matvec`, `swiglu`,
`residual`), took 16, and its measurements below are of that version.

The sizes are arguments and blocks are 64 wide and masked, so one file serves any Llama. 
`compiler/kernels/nova/llama_check.py` runs them in `model.rs`'s order on the CPU, through their Triton IR and the NumPy
interpreter:
- **Inputs:** the weights as `novalm dump` writes them, a paged pool with shuffled blocks, and RoPE's angles
  computed as NovaLM computes them.
- **The comparison:** each position's logits against `novalm logits` on the same model.

| Model | Layers, hidden, heads (KV), head dim | Tokens | Largest difference, relative | Same next token |
|---|---|---|---|---|
| NovaLM's tiny model (in CI) | 2, 32, 4 (2), 8 | 8 | 5.3e-7 | 8 of 8 |
| SmolLM2-135M (locally, 38 s) | 30, 576, 9 (3), 64 | 5 | 2.6e-6 | 5 of 5 |

The differences are summation order (NovaLM sums in eight lanes, a kernel in blocks of 64), well inside f32. So a
GPU run of these kernels needs only the launches. That remains:
- the weights copied to the GPU once;
- Triton's compiled kernels loaded from NovaLM (Rust, through the CUDA driver) and launched in this order;
- the pool on the GPU;
- the L4 scheduler batching sequences per step (the grids gain a sequence axis, which `attend` has already).

**The GPU side** (NovaLM's `src/gpu.rs`, written, not yet run on a GPU):
- **No CUDA at build time.** The CUDA driver API is opened at run time (`dlopen("libcuda.so.1")`), so NovaLM keeps
  no dependencies and builds anywhere.
- **The kernels as cubins.** `compile_ttir.py --out DIR` writes each kernel as `NAME.cubin` with its launch facts in
  `NAME.json` (warps and shared memory; Triton 3.2's kernels take exactly their arguments, no hidden scratch).
- **The forward pass.** The weights go to the device as f32 once, and the KV pool lives there in `kv.rs`'s layout.
  `GpuModel::forward` launches the kernels in `model.rs`'s order, about 12 launches a layer.
- **The check.** `novalm gpu-check MODEL KERNELS` runs the GPU's forward pass beside the CPU's, step by step. It
  compares every step's logits and next token, and prints both one's tokens per second.
- **The SOL job.** `compiler/kernels/nova/run_llama_sol.sh MODEL` compiles the eight kernels on the node and runs
  the check.
- **The reference.** `compiler/kernels/nova/run_reference_sol.sh` (`reference_llm.py`) decodes the same prompt in
  PyTorch on the same GPU, f32 and bf16, four ways: Hugging Face `transformers` as most people run it (eager), and
  one decoding step written out in PyTorch as gpt-fast writes it, on the same weights (a static KV cache written in
  place, the next token chosen on the GPU), run eagerly, captured as one CUDA graph, and compiled by `torch.compile`
  (TorchInductor's Triton kernels) then captured: the strongest single-sequence PyTorch path. transformers' own
  compiled path fails on torch 2.6 with transformers 4.57 (its cache update counts as a mutated input, so CUDA graphs
  are skipped, and `generate` keeps an output a later replay overwrites). Rates are per decoding step, and each
  configuration's tokens are compared with transformers' (f32 is gpu-check's text).

Compiling every kernel to a cubin found a bug the CPU check could not: Triton's GPU lowering has no rule for
`arith.negf` on blocks (Triton's own front end writes `0 - x`), and SwiGLU's `exp(-g)` used it. The export now
writes negation as `0 - x`, and CI compiles all eight kernels to cubins, not just one.

**On the GPU** (`run_llama_sol.sh` on SOL, one A100-SXM4-80GB, SmolLM2-135M, a 12-token prompt then greedy
decoding, the GPU and the CPU side by side):

| | |
|---|---|
| Weights to the GPU | 0.82 s |
| Logits against the CPU's | within 7.7e-6 (relative), every step |
| Next token | the same at 73 of 73 steps, and the same text |
| CPU (one thread) | 57.6 tokens/s |
| GPU | 72.8 tokens/s, 483 kernel launches a token |

Every kernel, written in Nova and compiled through MLIR to Triton IR and by Triton to a cubin, gives the CPU's
answer on a real model. The speed is overhead, not arithmetic:
- **Launches.** 483 per token at batch 1, each a few microseconds of fixed cost.
- **Idle multiprocessors.** `matvec`'s 64 rows a program make 9 programs for a 576-row projection, on 108
  multiprocessors.
- **Host round trips.** RoPE's angles and the length are copied in every token, and all 49,152 logits copied out
  for the argmax.

What has been done about it (the fused kernels in the table above, and NovaLM's `gpu.rs` to match):
1. **Fewer launches.** q, k and v are one projection and gate and up another, their weights joined when NovaLM loads
   them. RMSNorm, the residual adds and SwiGLU ride with the projections, and RoPE is one launch for q's and k's
   heads. 483 launches a token become 213 for SmolLM2.
2. **Occupancy.** 16 rows a program: a 576-row projection is 36 programs, and q/k/v together 60.
3. **On the device.** RoPE's angles and the lengths are tables indexed by a pointer offset, and the token stays there
   (argmax writes it, embed reads it). A generated token costs the host four bytes, not 49,152 logits.

`novalm gpu-check` now also generates on the GPU alone, reading back only each chosen token, and requires the
CPU's tokens. The CPU check (`llama_check.py`, the same fused sequence) matches NovaLM on its tiny model and on
SmolLM2-135M.

Measured on the same A100 (SOL, SmolLM2-135M):

| | First version | Fused, token on the device |
|---|---:|---:|
| Kernel launches a token | 483 | 213 |
| GPU tokens/s | 72.3 | **157.8** |
| Against the CPU (55-58 tokens/s on one thread) | 1.3x | 2.9x |
| Logits, next tokens | within 7.7e-6, 73 of 73 | within 7.7e-6, 73 of 73; generated on the GPU alone, the CPU's tokens |

6.3 ms a token is still not bandwidth: reading every f32 weight once is about 0.4 ms on an A100. It is about 30 µs a
launch. Small grids run their loops one chunk after another, nothing overlaps from kernel to kernel, and the host
waits on each token's four bytes.

**One CUDA graph per step.** A graph replays its launches with the arguments they were
recorded with, so nothing in a step may come from the host:
- **The position on the device.** The position and the length after it are a two-float state there. `rope` indexes
  its angle tables by it, `kv_store` finds the block through the block table and the slot, `attend` reads the
  length, and `advance`, the step's last launch, moves both on.
- **A fixed bound for attention.** Its loop runs to the cache's capacity, positions past the length masked, since a
  loop's bound cannot be read from the device.
- **The token on the device already** (`argmax` and `embed`).

NovaLM's `GpuModel::capture` records one step's 214 launches from its stream (`cuStreamBeginCapture`) into a graph,
and `step` then replays it (`cuGraphLaunch`): one launch a token. `gpu-check` generates both ways and requires the
CPU's tokens from each. `llama_check.py` runs the same state-driven sequence against NovaLM on the CPU.

Measured on the A100 (SOL):

| | Launches a token | Tokens/s | Tokens |
|---|---:|---:|---|
| Fused | 214 | 155.3 | the CPU's |
| Fused, one CUDA graph a step | 1 | 161.5 | the CPU's |

The graph gains 4%, so launch overhead was not what held it back. The time is in the kernels: about 6 ms a token
over 214 of them, some 28 µs each. A projection is a few dozen programs (36 for 576 rows), each walking the columns
64 at a time. Every step waits on its load before the next, since Triton's pipeliner stages the loads that feed
`tt.dot`, not these (0 `cp.async` in every kernel's PTX). So it is memory latency, one load at a time, with most of
the GPU idle.

The next change followed from that: the projections' blocks are 1024 columns wide,
so a projection of 576 columns is one step (it was 9) and the down projection two (it was 24), and a program takes
4 rows, so a 576-row projection is 144 programs in flight (it was 36). The 4 x 1024 tiles spill no registers (no
local loads or stores in the PTX). `PROFILE=1 sbatch run_llama_sol.sh ...` adds each kernel's GPU time from NVIDIA's
`nsys`, to confirm where a token's time goes.

Measured on the A100 (SOL, SmolLM2-135M), every version giving the CPU's tokens:

| Version | Launches a token | Tokens/s |
|---|---:|---:|
| First: a kernel per operation | 483 | 72.3 |
| Fused, the token on the device | 214 | 155.3 |
| Fused, one CUDA graph a step | 1 | 161.5 |
| **Projections 1024 columns at a time, 4 rows a program** | 214 | **349.0** |
| The same, one CUDA graph a step | 1 | 384.3 |
| Two-stage argmax | 214 | 357.0 |
| The same, one CUDA graph a step | 1 | 393.4 |
| **The sweep's shapes: 1 row a program (8 for the output layer), 8 warps** | 215 | **437.2** |
| The same, one CUDA graph a step | 1 | 517.0 |
| RMSNorm once for gate/up and the output layer | 246 | 532.1 |
| The same, one CUDA graph a step | 1 | 629.1 |
| Attention split along the sequence | 276 | 588.0 |
| The same, one CUDA graph a step | 1 | 729.6 |
| **RoPE and the KV write in one kernel (`rope_store`)** | 246 | **609.9** |
| **The same, one CUDA graph a step** | 1 | **742.3** |
| **The same, bf16 matrices** (one job with f32's 597.1 / 738.0) | 246 | **603.4** |
| **The same, one CUDA graph a step** | 1 | **750.2** |
| CPU, one thread (the reference) | | 56-58 |

The wide blocks gave 2.4x, where the graph had given 4%: the cost was each program's chain of loads, as the graph's
result had said. 384 tokens/s is 2.6 ms a token, 5.3x the first version and 6.8x one CPU thread. Reading every f32
weight once is about 0.36 ms on an A100, so there is still a large gap to the bandwidth bound.

Still to do, by expected payoff:
- **The profile** (`nsys`, from SOL's NVIDIA HPC SDK module), 50 steps, about 2.5 ms of GPU time a token:

| Kernel | Share | Calls a step | Mean | |
|---|---:|---:|---:|---|
| `norm_matvec` | 52% | 61 | 21 µs (190 µs the output layer) | q/k/v, gate/up, the output layer |
| `matvec_add` | 15% | 30 | 12.8 µs | the output projection, 576 x 576 |
| `swiglu_matvec_add` | 14% | 30 | 11.6 µs | the down projection, 576 x 1536 |
| `attend` | 10% | 30 | 8.2 µs | |
| `argmax` | 3% | 1 | 81 µs | one program over 49,152 logits |
| the rest | 5% | | ~2 µs each | |

  The projections are 81%, and far from bandwidth: `matvec_add` moves 1.3 MB in 12.8 µs, 0.1 TB/s of the A100's
  1.5, and the whole step about 14% of it. Every projection takes 11-21 µs however small, a fixed latency: each
  program loads x, reduces it (for the norm), loads its weights and reduces again across 1024 columns, and with 4
  rows a program the x load and the norm are repeated in every one.
- **Done since:** `argmax` in two stages (the blocks of logits in parallel, then the blocks), and a sweep of the
  projection's block shape to run on SOL: `make_sweep.py` writes the same matvec in Nova for 24 shapes (1-16 rows a
  program, 128-2048 columns a step). All are checked against NumPy on the CPU, and `run_sweep_sol.sh` times them at
  1, 2, 4 and 8 warps on SmolLM2's five projection shapes against cuBLAS (`torch.mv`). Its result, on an A100:

| Projection | Fastest shape | Its time | The 4 x 1024 shape's |
|---|---|---:|---:|
| q/k/v, 960 x 576 | 1 row x 1024, 4 warps | 9.0 µs | 16.1 µs |
| gate/up, 3072 x 576 | 1 x 1024, 4 warps | 14.0 µs | 18.6 µs |
| output, 576 x 576 | 1 x 1024, 8 warps | 8.0 µs | 15.1 µs |
| down, 576 x 1536 | 1 x 2048, 8 warps (1 x 1024: 10.7) | 10.3 µs | 25.0 µs |
| output layer, 49,152 x 576 | 8 x 1024, 8 warps | 91.2 µs | 159.5 µs |

  These match or beat cuBLAS. The kernels now take them: one row a program at 1024 columns for the layers'
  projections, a separate `norm_matvec_head` at 8 rows for the output layer, 8 warps for all four (one
  compiled kernel serves projections that preferred 4 and 8). One row a program repeats the x load and the norm
  in every program, but the programs are many and short, and each row's 1024 columns are spread over all the warps.
- **Measured with those shapes** (`PROFILE=1`, 50 steps, about 2.0 ms of GPU time a token, down from 2.5): 517
  tokens/s with the graph, 9x one CPU thread.

| Kernel | Share | Calls a step | Mean | Before | Sweep's plain matvec |
|---|---:|---:|---:|---:|---:|
| `norm_matvec` (q/k/v, gate/up) | 44% | 60 | 14.5 µs (8.9-19.8) | 21 µs | 9.0 / 14.0 µs |
| `norm_matvec_head` | 14% | 1 | **275 µs** | 190 µs | 91 µs |
| `swiglu_matvec_add` | 13% | 30 | 8.8 µs | 11.6 µs | 10.7 µs |
| `attend` | 13% | 30 | 8.7 µs | 8.2 µs | |
| `matvec_add` | 8% | 30 | 5.2 µs | 12.8 µs | 8.0 µs |
| `kv_store`, `rope` | 8% | 60 | 2.3-2.8 µs | | |
| `argmax_blocks` + `argmax_final` | 0.4% | 2 | 7 µs together | 81 µs | |

  The projections without a norm beat the sweep. The two with one did not: the output layer got slower (275 µs
  against 190 at 4 rows) and gate/up took about 20 µs against the sweep's 14. With one row (or 8) a program, the
  output layer is 6,144 programs and gate/up 3,072, each loading x and reducing it again for the norm.
- **Done since:** the norm computed once where the rows are many: `rmsnorm` (one program) writes the normalized x,
  and gate/up (`matvec`) and the output layer (`matvec_head`) are the plain matvec the sweep timed. A launch more a
  layer and one at the end (246 a token for SmolLM2; one graph either way). q/k/v keep their norm inside
  (`norm_matvec`, 960 rows, 8.9 µs, at the sweep's time).
- **Measured with the norm once** (`PROFILE=1`, 50 steps, about 1.5 ms of GPU time a token): 629 tokens/s with the
  graph, 11x one CPU thread, the CPU's tokens (logits within 4.0e-6).

| Kernel | Share | Calls a step | Mean | |
|---|---:|---:|---:|---|
| `matvec` | 20% | 30 | 9.8 µs | gate/up (with `rmsnorm`, 13.1 µs; it was about 20) |
| `norm_matvec` | 17% | 30 | 8.6 µs | q/k/v |
| `attend` | 16% | 30 | 8.1 µs | 9 programs (one a head) on 108 multiprocessors |
| `swiglu_matvec_add` | 16% | 30 | 8.1 µs | |
| `matvec_add` | 9% | 30 | 4.7 µs | |
| `rmsnorm` | 7% | 31 | 3.3 µs | |
| `matvec_head` | 5% | 1 | **76 µs** | 275 µs with the norm inside; the sweep's 91 |
| `kv_store`, `rope` | 9% | 60 | 2.1-2.3 µs | |

  The projections are now 67% of the time, at the sweep's speed or better. Next: `attend` split along the sequence
  as well as by head (flash-decoding: each program a part of the keys, the parts combined at the end), fewer small
  launches (`rmsnorm`, `rope`, `kv_store` are 16% together and do little work), and bf16 weights.
- **Done since: attention split along the sequence** (flash-decoding). `attend_split` gives program (part, head)
  a part of the positions and leaves three partial results: its largest score, its sum of weights and its weighted
  values. `attend_combine` rescales each head's parts to the largest score of all and sums them. The parts are up
  to 16, each a multiple of 16 positions, so SmolLM2's 9 heads become up to 144 programs. One program a head walked
  every position in turn, and its loop runs to the cache's capacity (a loop's bound cannot be read from the
  device), so attention grew with the cache: the split matters more the longer the context. Positions past the
  length weigh nothing, even in a part with none live. `llama_check.py` checks the split against NumPy at 300
  positions in 10 parts, full and with only 45 live.
- **Measured with the split:** 729.6 tokens/s with the graph (from 629.1), 588.0 without (from 532.1), the CPU's
  tokens (logits within 4.0e-6), 12.8x one CPU thread. The profile shows attention about as before (`attend_split`
  5.4 µs and `attend_combine` 2.5 µs a layer, against 8.1), because it runs 16 new tokens: the old kernel's cache
  then fit in one 64-position step, where the timed run's took two. The gain is in the timed run, and grows with
  the context. The profile should run the timed run's length.
- **Next: fewer small launches.** `rmsnorm`, `attend_combine`, `kv_store` and `rope` are 21% of the time, 2-3 µs
  each for little work.
- **Done since:** `rope` and `kv_store` are one kernel, `rope_store`: the programs of k's heads write the key they
  have just rotated, and its value, into the pool, so a layer is 8 launches (246 a token for SmolLM2). And the
  profile now runs the timed run's length, so the two agree.
- **Split-K for the widest projections** (the 49,152-row output layer, the down projection), and loads staged
  ahead.
- **Done since: bf16 weights.** The projections were 67% of the time and read every weight as four bytes. A new
  `tile.load_bf16(x, offsets[, mask])` reads a Tensor parameter's memory as bf16: the compiler casts the pointer
  (`tt.bitcast` to `!tt.ptr<bf16>`), loads, and widens each element to f32 (`arith.extf`), so the arithmetic is
  unchanged and only the bytes read are halved. `llama.nova` has a `_bf16` version of each kernel that reads a
  matrix (`embed`, `norm_matvec`, `matvec`, `matvec_head`, `matvec_add`, `swiglu_matvec_add`); the norms' weights,
  the activations and the KV cache stay f32. NovaLM's `GpuModel::new(.., bf16)` uploads the matrices as bf16 and
  launches those kernels. SmolLM2 is stored in bf16, so its bf16 matrices hold exactly the values the CPU computes
  with, and `gpu-check` runs a bf16 model twice: with f32 matrices, then with bf16. In CI, `llama_check.py --bf16`
  runs the bf16 kernels on NovaLM's tiny model stored in bf16 (`novalm tiny OUT 1 --bf16`) against NovaLM's
  logits, and the interpreter reads bf16 as the upper half of an f32's bits.
- **Measured** (one job, both precisions, the CPU's tokens in each, logits within 4.0e-6): `rope_store` takes 2.5 µs
  where `rope` and `kv_store` took 4.4, so 742.3 tokens/s with the graph (from 729.6). bf16 matrices give 750.2
  against f32's 738.0 in the same job, 2%:

| Kernel | f32 | bf16 | Bytes it reads |
|---|---:|---:|---|
| `matvec` (gate/up) | 9.89 µs | 9.58 µs | 7.1 MB, 3.5 MB |
| `norm_matvec` (q/k/v) | 8.58 µs | 8.59 µs | 2.2 MB, 1.1 MB |
| `swiglu_matvec_add` (down) | 7.93 µs | 8.08 µs | 3.5 MB, 1.8 MB |
| `matvec_add` (output projection) | 4.70 µs | 4.56 µs | 1.3 MB, 0.7 MB |
| `matvec_head` (output layer) | 76.5 µs | 74.7 µs | 113 MB, 57 MB |

  Halving the bytes left the times as they were: gate/up reads 720 GB/s in f32 and 370 GB/s in bf16 in the same
  time. So at SmolLM2's size the projections are not bound by bandwidth but by a fixed cost a kernel: even
  `advance`, which does nothing, takes 2 µs, and a projection's thousands of programs run in a few waves, each a
  short chain of dependent steps (load, multiply, reduce across warps, store). With 246 launches a token those costs
  are most of the 1.35 ms. The sweep found these shapes at cuBLAS's speed, so per-kernel tuning has little left; what
  is left is fewer, larger kernels (a layer's attention or MLP block in one), which Triton makes hard without a
  grid-wide barrier.

  The output layer is the exception: in f32 it reads 113 MB in 76.5 µs, 1.48 TB/s, near the A100's peak, so it is
  bound by bandwidth and bf16 should halve it. It reads only 760 GB/s in bf16. The likely cause is the block shape,
  chosen for f32: 1024 columns over 8 warps is 4 elements a thread, a 16-byte load in f32 but an 8-byte one in bf16.
  The bf16 kernels want their own sweep, with 8 elements a thread (2048 columns, or 4 warps).
- **The reference** (`run_reference_sol.sh`, the same A100, torch 2.6, transformers 4.57, tokens/s a decoding step):

| | f32 | bf16 |
|---|---:|---:|
| `transformers`, eager `generate` | 38.3 | 41.2 |
| PyTorch step (gpt-fast style, the same weights), eager | 41.3 | 38.5 |
| PyTorch step, one CUDA graph | 299.8 | 294.3 |
| PyTorch step, `torch.compile`, one CUDA graph | 452.0 | 539.9 |
| **Nova's kernels (NovaLM), one CUDA graph** | **742.3** | **750.2** |

  Every f32 configuration gives the same tokens: transformers', the PyTorch step's and gpu-check's. Nova's kernels are
  1.64x the best PyTorch path in f32 and 1.39x in bf16, where PyTorch computes in bf16 and its text drifts (the
  three bf16 step configurations differ from transformers' bf16 text and from each other), while NovaLM reads bf16
  weights into f32 arithmetic and keeps the CPU's tokens. The CUDA graph alone takes the PyTorch step from 41 to 300
  tokens/s: eager decoding is bound by Python launching hundreds of operations a step. TorchInductor's fusion then
  gives 1.5x more. Nova's kernels go further where the profiles pointed: attention split along the sequence, the
  next token in two stages on the device, RMSNorm once, and block shapes from a sweep against cuBLAS. transformers'
  own compiled path fails on these versions (an import TorchDynamo cannot capture; with graph breaks allowed, its
  cache update counts as a mutated input, so CUDA graphs are skipped, and `generate` keeps an output a later replay
  overwrites), so the step is written out as gpt-fast writes it.
- **Batching:** the L4 scheduler's sequences become `attend`'s grid axis, and the projections `tile.dot` (tensor
  cores).

### L8: a batch of sequences

L7 decodes one sequence; serving decodes many. `examples/kernels/llama_batch.nova` is the same step for a batch:
each kernel takes B sequences, each with its own position, token and block table into one shared paged pool, so
sequences can join and leave between steps (continuous batching) and a step takes the first B.

| Kernel | Grid | What changes from L7 |
|---|---|---|
| `embed_b`, `rmsnorm_b` | (.., B) | one sequence per program on the second axis |
| `matvec_b`, `matvec_add_b`, `swiglu_matvec_add_b` | (rows/16, B/16) | a program computes a 16 x 16 tile of the output, 16 rows by 16 sequences, as a matrix product (`tile.dot`, exact f32): [16 x 64] of weights by [64 x 16] of inputs at a time, so a step reads each weight once for every 16 sequences |
| `rope_store_b` | (heads + KV heads, B) | each sequence's position, and its own blocks |
| `attend_split_b`, `attend_combine_b` | (parts, heads, B), (heads, B) | each sequence's length and block table |
| `argmax_blocks_b`, `argmax_final_b`, `advance_b` | (.., B) | a next token and a position per sequence |

What batching buys: a step's bytes are mostly weights, which a single sequence reads in full for one token; a batch
reads them once for B tokens. And the fixed cost of each launch, which the single-sequence profile showed to
dominate, is paid once for B tokens. A layer is 9 launches whatever B is: the q/k/v projection takes its input from
`rmsnorm_b` rather than folding the norm in, as with one row a program a norm would be recomputed rows x B times.

`llama_check.py --batch` runs three sequences of NovaLM's tiny model that join the batch at steps 0, 3 and 7, with
prompts long enough to cross a 16-position block, and compares each one's logits at every position with NovaLM's
forward pass for its prompt alone: within 8.2e-7, every one of the 50 next tokens the same, 24 launches a step.

**L8.2: serving on the GPU.** NovaLM's `gpu_batch.rs` runs these kernels. `GpuBatch` holds the weights, one paged
pool and up to `max_batch` slots; a step writes each slot's token (a prompt's, or the one it generated last), runs
the kernels (one CUDA graph per batch size, captured the first time that size steps) and reads back the B chosen
tokens. `serve` admits a request when a slot is free and its worst case (prompt and all it may generate) fits in the
free blocks, as the L4 scheduler's Reserve policy does, so nothing is preempted; prompts are fed a token a step, so a
request joins while others generate (continuous batching), and a finished request's slot and blocks go back.

`novalm gpu-serve MODEL KERNELS` (on SOL, `run_serve_sol.sh MODEL`) serves 32 requests of different lengths (prompts of
4 to 27 tokens, 16 to 63 to generate). Every request's tokens must equal its tokens decoded alone on the CPU; at a
batch of 8 every step's logits are compared too; then the same requests are timed at batch sizes 1 to 32.

The first SOL run caught a bug in `serve`, not in the kernels: at batch 1 every request gave the CPU's tokens, at
larger batches only some did. When a request finished, the last slot was moved into its place, and the loop then
gave the moved sequence the finished slot's token. Every slot now takes its own token first, and finished ones
leave afterwards, from the highest slot down. `serve` drives a small `Batcher` trait, so NovaLM's tests run it on the
CPU with a stand-in whose next token hashes each sequence's whole history: every request must get its tokens alone
at batches of 1 to 12 (the old loop fails this test).

**Measured after the fix** (SOL, one A100, SmolLM2-135M, 32 requests): every request gives the CPU's tokens at every
batch size, and at a batch of 8 every step's logits are within 1.0e-5 of the CPU's.

| Batch | Steps | Mean batch | Tokens/s fed | Generated/s |
|---:|---:|---:|---:|---:|
| 1 | 1696 | 1.0 | 111.4 | 81.9 |
| 2 | 854 | 2.0 | 219.0 | 161.2 |
| 4 | 436 | 3.9 | 424.2 | 312.2 |
| 8 | 244 | 7.0 | 742.5 | 546.3 |
| 16 | 141 | 12.0 | 1161.3 | 854.5 |
| 32 | 79 | 21.5 | 1322.9 | 973.5 |

Batching works (32 sequences give 12 times the throughput of one), but a step is slow: 9 ms at a batch of 1, where
L7's single-sequence step takes 1.35 ms. That first version gave each projection program one row of weights and
16 sequences, so it re-read the 16 sequences' inputs for every row: the 49,152-row output layer was 49,152 programs
each reading a [16 x 576] block. The projections are now 16 x 16 tiles computed with `tile.dot` (exact f32, which
Triton software-pipelines with `cp.async`), 16 times fewer programs each reading an input block once for 16 rows.
The profile of that run was empty because every step is a CUDA graph; `run_serve_sol.sh` now passes
`--cuda-graph-trace=node` so that Nsight Systems records the kernels inside the graphs.

**With the tiles** (#81, the same requests, every one the CPU's tokens, logits within 3.6e-5):

| Batch | Tokens/s fed | Before |
|---:|---:|---:|
| 1 | 193.7 | 111.4 |
| 2 | 383.0 | 219.0 |
| 4 | 747.4 | 424.2 |
| 8 | 1327.8 | 742.5 |
| 16 | 2272.6 | 1161.3 |
| 32 | **3227.9** | 1322.9 |

At 32 that is 4.3 times L7's single sequence. The profile (now of the kernels inside the graphs) puts 90% of the time
in the projections, each far slower than its L7 counterpart:

| Kernel | Share | Mean | L7 (one sequence) | Why |
|---|---:|---:|---:|---|
| `matvec_b` (q/k/v, gate/up, output layer) | 43% | 36 µs (up to 919) | | inputs loaded with a stride |
| `swiglu_matvec_add_b` (down, 576 x 1536) | 36% | 63 µs | 8 µs | 36 tiles on 108 multiprocessors, 24 steps each |
| `matvec_add_b` (output projection) | 12% | 21 µs | 4.7 µs | 36 tiles |

Two changes follow. **`tile.trans`**, a new tile operation (`tt.trans`): a block's inputs are loaded along their
contiguous axis, [16 sequences x 64 columns], and turned for `tile.dot`, where loading them as [64 x 16] read each
4-byte element through its own 32-byte memory sector. And **split-K** for the projections with few rows: NovaLM's
`split_k` splits a projection's columns until there are about two programs a multiprocessor (the down projection's 36
tiles become 6 parts, 216 programs), `matvec_part_b` and `swiglu_part_b` sum one part each into a scratch buffer,
and `reduce_parts_b` adds the parts and the residual. `llama_check.py --batch` checks the parts against NumPy (100
rows by 300 columns, 5 sequences, 3 parts: 1.1e-7), as the tiny model's projections are too narrow to split.

**With split-K and `tile.trans`** (#82, every request the CPU's tokens, logits within 1.5e-5):

| Batch | Tokens/s fed | Before |
|---:|---:|---:|
| 1 | 261.2 | 193.7 |
| 2 | 512.6 | 383.0 |
| 4 | 996.4 | 747.4 |
| 8 | 1766.5 | 1327.8 |
| 16 | 3014.8 | 2272.6 |
| 32 | **3782.3** | 3227.9 |

Split-K brought the down projection from 63 µs to 22.6 µs (`swiglu_part_b`). The output layer, still one
`matvec_b` launch, then stood out: 346 µs a step on average, up to 921 µs, where reading its 113 MB of weights once
for each block of 16 sequences takes about 75 µs. Exact f32 `tile.dot` runs on the ordinary FP32 units ("0 mma" in
the PTX), and at a batch of 32 that layer is 1.8 GFLOP a step, so the arithmetic, not memory, bounds it.

**`tile.dot_tf32x3`**: the batched projections now multiply on tensor cores in Triton's "tf32x3" precision: each f32
input is split into its TF32 high part and the remainder, and three tensor-core products (high x high, high x low,
low x high) give close to f32 accuracy, where plain TF32 (10 mantissa bits) would change the tokens. The PTX now has
48 `mma` instructions a projection. The NumPy interpreter takes tf32x3 as exact f32, so its accuracy is checked on
the GPU: `gpu-serve` compares every request's tokens with the CPU's, and every step's logits at a batch of 8.

**Measured on tensor cores** (#83): every request the CPU's tokens, logits within 1.15e-5 (tf32x3 is as close to the
CPU as exact f32 was).

| Batch | Tokens/s fed | Before |
|---:|---:|---:|
| 1 | 406.9 | 261.2 |
| 2 | 793.6 | 512.6 |
| 4 | 1538.0 | 996.4 |
| 8 | 2713.7 | 1766.5 |
| 16 | 4603.4 | 3014.8 |
| 32 | **6410.5** | 3782.3 |

At 32 that is 4.8 times the first correct batched run and 8.6 times L7's single sequence. The output layer fell from
346 to 163 µs a step, the split projections from 21.5 to 12.2 µs (`matvec_part_b`) and 22.6 to 12.5 µs
(`swiglu_part_b`). `reduce_parts_b`, split-K's separate sum, is now 14% of the time (about 3 µs a launch, four a
layer); folding it into the kernel that reads its result (`rmsnorm_b`, `rope_store_b`) would win most of that back.

**Prompts in one pass (prefill).** A step is now a list of rows, each one token of one sequence: its position and
its sequence (`seqs`, whose block table it uses). A decoding sequence is one row; a new request's prompt is many rows
of its first step. The projections need no change, as their batch axis already counted rows: a 27-token prompt is 27
more rows of the tensor-core products. `rope_store_b` writes every row's key and value before `attend_split_b` runs,
and a row attends up to its own position, so a prompt attends causally within itself. Only the rows that need a next
token (each sequence's last row in the step) go through the output layer: `gather_rows_b` collects them first, so a
27-token prompt does not compute 27 rows of 49,152 logits. Positions come from the host with the rows (`advance_b` is
gone). A step of decoding rows only is still replayed as a CUDA graph; a step with prompt rows is launched directly.

NovaLM's `serve` gives decoding sequences their row first and the row budget left (256 a step) to prompts, up to
`prefill` tokens a sequence a step. `llama_check.py --batch` now joins its three sequences with 6, 5 and 4 prompt
tokens in one step, so steps mix prompt rows and decode rows, and gathers every row in reversed order: every
position's logits within 6.5e-7 of NovaLM alone, all 50 tokens the same, in 17 steps instead of 20. `gpu-serve`
times the same requests with prompts whole and one token a step, with each request's time from admission to its
first token.

**Measured** (SOL, one A100, SmolLM2-135M, 32 requests; every run's requests the CPU's tokens, every output's logits
within 3.3e-6 at a batch of 8):

| Batch | Prompts whole: steps | tokens/s | first token | One token a step: steps | tokens/s | first token |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1248 | 545.4 | 3.35 ms | 1696 | 405.2 | 36.87 ms |
| 2 | 633 | 1055.5 | 3.47 ms | 854 | 735.4 | 43.83 ms |
| 4 | 323 | 1999.8 | 3.91 ms | 436 | 1363.5 | 44.35 ms |
| 8 | 180 | 3414.4 | 5.07 ms | 244 | 2396.3 | 45.14 ms |
| 16 | 107 | 5288.3 | 10.31 ms | 141 | 4130.1 | 46.57 ms |
| 32 | 63 | **7294.1** | 26.02 ms | 79 | 6228.6 | 59.13 ms |

The first token comes 11 times sooner at a batch of 1 and 2.3 times at 32, and with fewer steps the throughput rises
too: 7,294 tokens/s at 32, 9.8 times L7's single sequence and 5.5 times the first correct batched run. That closes
L8. Left for later: `reduce_parts_b`, split-K's separate sum, is 15% of the time and could be folded into the kernel
that reads it; and prompt rows attend one by one, which a FlashAttention-style prefill kernel (D3's) would do better
for long prompts.

## 8. On the GPU: the first measurements

`run_sol.sh` on SOL: one A100-SXM4-80GB, Triton 3.2, PyTorch 2.6. The best of a few launch configurations (warps,
stages) for each. Every kernel matches PyTorch within its tolerance (relative to the result's scale: 1e-4 in FP32,
1e-2 in TF32).

| Kernel | Problem | Nova | Reference | Nova / reference |
|---|---|---:|---:|---:|
| `add` | 64M floats | 1730 GB/s | PyTorch 1754 GB/s | 99% |
| `matmul` (FP32) | 4096³ | 15.4 TFLOP/s | cuBLAS 19.0 | 81% |
| | 1024³ | 10.9 | cuBLAS 16.0 | 68% |
| | 1000 x 999 x 1001 | 10.1 | cuBLAS 14.9 | 68% |
| `matmul_tf32` | 4096³ | 42.3 | cuBLAS TF32 131.7 | 32% |
| | 1024³ | 31.6 | cuBLAS TF32 60.6 | 52% |
| | 1000 x 999 x 1001 | 29.1 | cuBLAS TF32 29.3 | 99% |
| `attention` (FP32), 16 heads of 64 | N = 1024 | 5.5 | `scaled_dot_product_attention` 16.6 | 33% |
| | N = 4096 | 6.8 | 21.4 | 32% |
| `attention_tf32` | N = 1024 | 35.4 | (the same FP32 SDPA) 16.6 | 213% |
| | N = 4096 | 57.3 | 21.5 | 266% |
| `decode`, 32 sequences, 32 query heads on 8 KV heads | 1024 context | 512 GB/s | gather + SDPA 77 GB/s | 665% |
| | 8192 context | 548 GB/s | 79 GB/s | 690% |

What they say:
- **The near-peak cases.** `add` runs at the A100's memory bandwidth, as PyTorch does. The FP32 matmul reaches 81%
  of cuBLAS at 4096³, step A's hand-pipelined CUDA kernel's 82% (`compiler/kernels/README.md`), from a dozen
  lines of Nova.
- **Below step A's Triton matmul (95%).** That kernel orders its programs for L2 reuse and is autotuned over tile
  sizes, where Nova's has one 64 x 64 x 32 tile and tries only warps and stages.
- **TF32 at 4096 (32%) is the largest gap.** 64 x 64 tiles are too small to keep tensor cores busy: step A's Triton
  TF32 matmul reached 84% with 128 x 256 tiles. On sizes that are not multiples of the tile, cuBLAS loses as much
  as Nova does (99%).
- **FP32 attention (33%)** has the same cause, 64-row blocks, against a well-tuned memory-efficient kernel.
- **Two comparisons flatter Nova.** `attention_tf32`'s 213-266% sets TF32 beside PyTorch's FP32 kernel (PyTorch's
  SDPA does not switch to TF32 in FP32), so it is not like for like. `decode`'s 665-690% is against the plain
  approach of gathering each sequence's keys and values into place first, not against a PagedAttention kernel such
  as vLLM's.
- **Decode against the hardware.** 548 GB/s is about 27% of the A100's ~2 TB/s. Each program serves one query head,
  so every key and value block is read by the 4 query heads that share it (grouped-query attention), and the
  block-table gathers are not pipelined (0 `cp.async`, as expected in §6).

Next, by the size of the gap:
- **TF32 matmul:** 128 x 128 or 128 x 256 tiles, and a grouped program order (L2).
- **Decode:** one program per KV head, its 4 query heads together, so a key is read once instead of 4 times.
- **Attention:** 128-row query blocks.

## 9. Decisions

| Decision | Chosen | Not chosen, and why |
|---|---|---|
| How Nova reaches Triton | Triton IR as text, compiled by Triton | Linking Triton's dialects: ties Nova to Triton's pinned LLVM. Emitting Triton's Python DSL: a detour through Python's AST, and its errors would point at generated Python |
| Kernel syntax | `@kernel def` with a `tile` module, like `qpu` | A new `kernel` keyword: the annotation machinery (`@memory`, `@fidelity`) already carries per-function facts through the parser and the lowering |
| Block values | Builtin ranked tensors and `arith` | Ops of Nova's own for block arithmetic: Triton IR uses arith on tensors, so the export is one to one |
| Block sizes | Fixed at compile time, powers of two | Sizes from arguments: Triton specializes on them anyway (`tl.constexpr`); D2's autotuning picks among compiled sizes |
| Scalars in kernels | int as i32, float as f32 | i64 and f64, as Nova's host code: GPU indices are 32-bit and f64 is 1/64 of the A100's FP32 rate |

## 10. What comes next

- **L7, the rest:** NovaLM on the GPU with these kernels, token for token against its CPU path.
