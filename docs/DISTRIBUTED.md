# Distributed training and inference in Nova (P1–P5)

Nova's compiler already knows two things that distributed training needs: when each gradient is produced (autodiff is
a compiler pass, [MEMORY_BUDGETS.md](MEMORY_BUDGETS.md)), and how many bytes each step needs (peak memory is a formula
of the program's sizes). This phase uses both: collectives of our own, data parallelism in the language, memory
budgets that choose how to shard, and tensor parallelism as a compiler pass.

| Step | What | Checked against |
|---|---|---|
| **P1** | Collectives across the GPUs of one node: all-reduce, reduce-scatter, all-gather, by a ring of our own | NCCL, opened at run time, as cuBLAS was for the matmul |
| **P2** | Data parallelism in the language: the compiler splits each training step's rows across ranks and sums the gradients in buckets, overlapped with the backward pass | the same training on one rank with the whole batch |
| **P3** | Memory budgets that choose ZeRO-style sharding when a step does not fit each rank | the budget's formula against measured peaks |
| **P4** | Tensor parallelism: sharding annotations or the compiler's own choice, a propagation pass on the `nova` dialect, collectives inserted, a communication cost model; NovaLM inference on 3 GPUs | one rank's numbers; the same tokens as one GPU |
| **P5** | Several nodes (MPI over InfiniBand), topology-aware collectives | scaling curves |

The bar is the same as everywhere in the project: a distributed result must equal the single-GPU result. Integers
must match exactly. Float sums may differ only by the order in which they were added, and the tests say so.

## P1. Collectives

### What a collective does

N GPUs each hold a buffer of the same length.

- **All-reduce:** every GPU ends with the element-wise sum of all N buffers. Data parallelism needs this for gradients.
- **Reduce-scatter:** the sum is split into N chunks, and GPU i ends with only chunk i.
- **All-gather:** each GPU holds one chunk, and every GPU ends with all N chunks.

All-reduce is a reduce-scatter followed by an all-gather. That is how the ring computes it, and it is what ZeRO
(P3) uses directly: reduce-scatter the gradients, update a shard, all-gather the weights.

### The ring

The GPUs form a ring, 0 → 1 → … → N−1 → 0, and the buffer is cut into N chunks. In reduce-scatter step s
(s = 0 … N−2), GPU i sends chunk (i − s − 1) mod N to GPU i+1, which adds it into its own copy of that chunk. After
N−1 steps, GPU i holds the complete sum of chunk i. The all-gather then passes those complete chunks around the
ring for another N−1 steps, GPU i sending chunk (i − s) mod N at step s, each GPU copying instead of adding.

**Why a ring.** Each GPU sends and receives 2(N−1)/N of the buffer in total, whatever N is, and every link is busy
at every step. So the time approaches 2 × bytes / link bandwidth as N grows, which is the lower bound for
bandwidth-bound all-reduce. The alternatives:

| Algorithm | Data each GPU moves | Steps | When it wins |
|---|---|---|---|
| Ring | 2(N−1)/N × bytes | 2(N−1) | large buffers: gradients, the usual case |
| Tree (or double binary tree, NCCL's) | about 2 × bytes | 2 log N | small buffers and many GPUs, where the ring's 2(N−1) step latencies dominate |
| All-to-all (each GPU sums its chunk from all others at once) | 2(N−1)/N × bytes | 2 | a fully connected switch (NVSwitch) with enough bandwidth per pair |

We build the ring first, then measure where it loses to NCCL (small buffers) and decide from the measurements whether
a tree is worth adding.

**Bus bandwidth.** NCCL reports `busbw = bytes / time × 2(N−1)/N` for all-reduce: the data each link actually
carried. It is comparable across N, and its ceiling is the link's bandwidth. We report the same figure.

### Layers, and why

1. **The schedule** (`ring.c`, plain C, no GPU). For a collective, N, and a buffer length, the list of steps: at
   step s, which chunk (offset and length) each rank sends to its neighbor, and whether the receiver adds or copies.
   Keeping this separate means the algorithm is tested in CI on the CPU, with N simulated ranks as N host buffers
   and integer data, so the result is exact.
2. **The transport** (`dist.cu`, CUDA). It carries out a schedule on real GPUs. Each GPU has its own stream. A
   reduce step launches a kernel on the receiving GPU that reads the sender's chunk directly through peer access
   (NVLink, or PCIe) and adds it in place. A copy step is a peer copy. An event per step keeps each GPU from reading
   a chunk before its neighbor has written it.
3. **The reference** (NCCL). `libnccl.so.2` is opened at run time (PyTorch's wheel ships one), so nothing links
   against it, as NovaLM opens the CUDA driver. The benchmark runs the same buffers through both and compares sums
   and bandwidth.

**One process for all the GPUs (for now).** PyTorch's DDP runs one process per GPU, and the processes exchange
memory handles. Within one node, one process that drives every GPU is simpler: device pointers on all GPUs share
one address space (UVA), and with peer access enabled a kernel on GPU i can read GPU j's memory directly. Between
nodes (P5) that stops working, and ranks become processes with MPI. The schedule layer does not change: only the
transport does. That is why the schedule is a separate layer.

**Chunks in pieces.** A chunk of a large buffer is moved in pieces (a few MB each), so GPU i+1 can start adding the
first piece while the second is still arriving. This is pipelining within a step, and it is what keeps a ring near
the link's bandwidth. The schedule describes chunks; the transport chooses the piece size, and the benchmark sweeps it.

### What P1 delivers

- `compiler/mlir/runtime/gpu/dist/`: `ring.h` and `ring.c` (the schedule), `ring_check.c` (CPU check, run in CI
  plain and under ASan and UBSan), `dist.cu` (the transport), `dist_bench.cu` (all-reduce, reduce-scatter and
  all-gather at sizes from 4 KB to 1 GB, against NCCL), and `run_dist_sol.sh` (a SOL job on one node with 4 A100s).

### Results on SOL

The node (sg236) has four A100-SXM4-80GB, every pair joined by four NVLinks (`nvidia-smi topo -m` shows NV4), and
InfiniBand ports up to 200 Gb/s (HDR), which P5 will use. Every result below is exact: each GPU's buffer is compared
element by element with the expected sum, for our ring and for NCCL (from PyTorch's pip wheel). The figures are bus
bandwidth in GB/s, the median of 20 runs (5 at 64 MB and above), with pieces of 4 MB.

| Operation | Size | Ring, 2 GPUs | NCCL, 2 GPUs | Ring, 4 GPUs | NCCL, 4 GPUs |
|---|---|---|---|---|---|
| all-reduce | 64 KB | 2.1 | 2.8 | 1.1 | 2.6 |
| all-reduce | 1 MB | 24.7 | 18.7 | 14.1 | 27.2 |
| all-reduce | 16 MB | 65.0 | 57.8 | 69.1 | 127.5 |
| all-reduce | 1 GB | 68.5 | 73.9 | 75.0 | 221.1 |
| reduce-scatter | 1 MB | 22.6 | 11.8 | 13.3 | 15.8 |
| reduce-scatter | 1 GB | 69.7 | 63.7 | 75.6 | 206.7 |
| all-gather | 1 MB | 22.4 | 11.6 | 13.5 | 15.6 |
| all-gather | 1 GB | 69.2 | 66.6 | 75.6 | 205.3 |

**Two GPUs: level with NCCL.** The pair's four NVLinks carry at most 100 GB/s each way, and both reach about 70% of
that at 1 GB. From 1 to 4 MB our ring is 1.2 to 1.9 times faster on all three operations; NCCL's all-reduce is
3% to 8% faster at 256 MB and above.

**Four GPUs: one ring uses a third of the links.** Our ring stays near 75 GB/s while NCCL reaches 221. Each GPU has
12 NVLinks, four to each of the other three, but a ring sends only to its next neighbor, so it can use 4 of them: at
most 100 GB/s, of which it reaches 75%. NCCL runs several rings at once (its channels), each over different links,
and so uses most of the 12. Below 1 MB NCCL is faster too: its low-latency protocols beat our 2(N − 1) steps, each
ordered by events. Both are what the next steps address: several rings over different links (the topology awareness
of P5), and a protocol for small buffers if P2's gradient buckets turn out to need one.

**A bug the reference caught.** The first run on SOL reported NCCL's all-reduce wrong at 256 KB to 4 MB. With two
ranks the sum is the same in either order, so the check was at fault: the benchmark filled each buffer with
`cudaMemcpy` from pageable host memory, which can return before the copy reaches the GPU, and both the ring and NCCL
run on non-blocking streams that do not wait for it. The benchmark now synchronizes each GPU after filling it.

## P2. Data parallelism

Each rank runs the same training step on its share of the batch's rows, and the ranks sum their gradients, so every
rank takes the same step as one rank on the whole batch. `nova-compile --data-parallel=4` compiles a program this
way. The compiler decides everything: which rows each rank takes, which tensors are summed over the ranks, how the
gradients are grouped into buckets, and where each bucket's sum starts and where the program waits for it. The
runtime only carries that out.

### Where the ranks run

The outline above planned GPUs. Compiled Nova tensor code runs on the C runtime on the CPU (only `@kernel`
functions run on a GPU), so P2's ranks are threads of one process, as P1's GPUs are driven by one process. What P2
is about, the compiler's part, is the same either way. When compiled tensor code runs on a GPU, the ranks' sums go
through P1's transport instead.

### Which steps can be split

Micro-batching ([MEMORY_BUDGETS.md](MEMORY_BUDGETS.md), part 9) already proves when a training step's gradient is
the sum of its rows' gradients: its data has a row per example, every op keeps the rows apart up to the loss, and
the loss adds them up or averages them. Data parallelism needs exactly that proof, so it uses the same analysis
(`splittable`). Micro-batching runs the pieces one after another; data parallelism runs them on different ranks at
once. A step whose rows mix (a transpose of the data, the batch's mean row subtracted) is an error, never a wrong
gradient, and so are rows that do not split evenly over the ranks.

### The passes

1. **`--nova-data-parallel`**, before autodiff. For each step, rank r takes rows r·k to (r + 1)·k of each data
   tensor (k = rows / N, with `nova.rank` and `nova.slice_rows`), the step's ops run on them, and a mean loss is
   scaled by k / rows. After the backward, `nova.sync_grads` sums each weight's gradient over the ranks; a loss
   that is used afterwards is summed too (`nova.all_reduce`). Each print goes inside `scf.if (rank == 0)`. Since it
   runs before autodiff, autodiff differentiates the sharded step, scaling included.
2. **`--nova-grad-buckets`**, after autodiff. There, each weight's gradient is a series of `nova.accumulate_grad`,
   and the last one is where it is final. In the order the gradients become final, they are gathered until a
   bucket holds `--bucket` bytes (25 MiB by default), and the bucket's sum starts right there
   (`nova.grads_all_reduce`) while the rest of the backward pass runs. Where `nova.sync_grads` was, the program
   waits for every bucket (`nova.grads_wait`). The last layer's gradients are final first, so its bucket goes first.
   This is PyTorch DDP's schedule. DDP finds it with hooks while the program runs; here it is read off the IR, and
   the compiler reports each bucket:

   ```
   remark: gradient bucket 0: 1 tensor, 256 bytes, summed over the ranks from here, while the backward pass goes on
   remark: gradient bucket 1: 1 tensor, 4096 bytes (4.0 KiB), summed over the ranks after the backward pass
   ```

3. **The driver** renames `main` and writes a new `main` that runs it as N ranks (`nova_spmd`). Each rank keeps its
   own memory budget, as each GPU would have its own memory.

### The runtime

`runtime/nova_ranks.c`. Each rank is two threads: one runs the program, the other communicates. A bucket's sum goes
on the communication thread's queue, so the program goes on with the backward pass; `nova_grads_wait` waits until
the queue is empty. The sum is P1's ring all-reduce on host memory (`ring.c`, the same schedule the GPU transport
runs), with a barrier after each step: at a step, the chunk a rank writes is never the one its successor reads, so a
barrier per step is all the order it needs. Every rank starts the same sums in the same order, so they always meet.
Memory counts and budgets are per thread, so each rank's peak is its own.

### Results

The training step of `micro-batch.nova` (a 16 → 32 → 1 network on 64 rows) gives the same losses and weights as one
rank on the whole batch, to the last digit printed, at 2, 4 and 8 ranks and with every bucket size. Each of 4 ranks
needs 32,136 bytes at its peak, against 67,336 for the whole batch, since it holds a quarter of the activations.
Continuous integration checks this (`test/Run/data-parallel.nova`, `test/Analysis/data-parallel.mlir`) and runs the
ranks under ThreadSanitizer at 2, 4 and 8 ranks with buckets down to one gradient each. ThreadSanitizer found the one
race of the prototype: every rank wrote the program's file name at the start of its `main`, so the new `main` now
writes it once, before the ranks start.

Left for later: `@distributed` as an attribute of the program rather than a flag; rows that do not divide evenly;
steps inside a function other than `main`; and ranks on GPUs, once compiled tensor code runs there.

## P3. Sharding chosen by the budget

With `--data-parallel=N`, every rank holds a whole copy of the weights, the gradients and the optimizer's state. ZeRO
(Rajbhandari et al.) notices that each rank's optimizer step needs only a share of the gradient's sum and of the
state: so rank r keeps 1/N of the optimizer's state (stage 1), then also 1/N of each gradient (stage 2), then also
1/N of each weight (stage 3). For stages 1 and 2 the communication does not grow: a reduce-scatter (each rank gets its
share of the sum) and an all-gather (each rank's updated share to every rank) move exactly the bytes of one
all-reduce. Stage 3 gathers each weight before each use instead, half as much communication again.

### An optimizer with state

Nova had only `grad_step`, plain SGD, which keeps nothing between steps, so stage 1 would have had nothing to
shard. P3 adds `adam_step(w, lr)`: Adam with PyTorch's defaults (betas 0.9 and 0.999, eps 1e-8, bias corrected),
in the interpreter and in compiled code. Its two moments take twice the weights' memory, made at the first step.
The interpreter and the runtime do the same operations in the same order, so the differential test compares them
exactly. The memory analysis counts the moments from the `requires_grad` mark on, as it counts the gradient: a
training loop's second step has them from its first.

### The budget chooses the stage

With `--data-parallel` and `--memory-budget`, the budget is each rank's, as each GPU has its own memory. When the
program does not fit, the `--nova-zero` pass compiles copies of it at stages 1 and 2 and reads each one's peak from
the same analysis the budgets use; the first that fits is the program's stage (`nova.zero` on `main`), so stage 3's
extra communication is paid only when the earlier stages do not fit. If none fits, it takes the stage that needs
least, and recomputation goes on from there. `--zero=N` chooses a stage instead. The analysis counts, per stage:

| | weights | gradients | Adam's moments |
|---|---|---|---|
| stage 0 | whole | whole | whole |
| stage 1 | whole | whole | a share |
| stage 2 | whole | a share, and the whole from its first `accumulate_grad` to the sync | a share |
| stage 3 | a share, and each gather of the whole for as long as it lives | as stage 2 | a share |

A share is the ring's longest chunk, ceil(size / N), so the formula is never below the program.

ZeRO is legal only when each rank's optimizer step needs nothing but its share, so the pass checks the program first
and names the reason when it cannot shard: a `tensor_grad` or `zero_grad` of a weight (each rank holds only a share of
the gradient), a weight read between the optimizer's steps (each rank has updated only its share until the weights
are gathered), or a weight with no optimizer step after its backward. Stage 3 also refuses a weight changed after its
mark by anything but the optimizer (or given to a call or a loop): the change would go to a gathered copy, which is
freed.

### Stage 3: each weight gathered around its use

At stage 3 a pass after autodiff (`--nova-shard-weights`) shards each weight right after its mark
(`nova.shard_weight`: the rank keeps its share and frees the rest) and puts a `nova.gather_weight` before every op that
reads it, in the forward pass and in the backward pass autodiff wrote. Each gather is a new SSA value with one use, so
the reference counting that frees tensors releases it right after that use. A weight is whole only around each use:
gathered for the forward pass, freed, gathered again for the backward pass. That is ZeRO-3's schedule, and no pass
plans it: it follows from SSA and reference counting. The pass must run after autodiff: before it, the forward pass
would read a gathered copy, and the gradient would go to the copy.

```
nova.requires_grad %2
nova.shard_weight %2
...
%9 = nova.gather_weight %2
%10 = nova.matmul %8, %9
nova.release %9
...
%19 = nova.gather_weight %3
%20 = nova.matmul_grad_lhs %18, %11, %19      (g w2^T: needs the weight's values)
nova.release %19
%22 = nova.matmul_grad_rhs %18, %11, %3       (a^T g: only the weight's shape, so no gather)
```

The first version also gathered the weight for `nova.matmul_grad_rhs`, the weight's own gradient aᵀg. The runtime
showed that op reads only the weight's shape, which a compact weight keeps, so it gets no gather: a third fewer
gathers in the backward pass. The analysis runs the same pass before it counts, so each gather is counted for as long
as it lives.

### What the passes and the runtime do

- `--nova-grad-buckets` reads the stage. At stages 1 and 2, after the optimizer's last step it inserts
  `nova.params_all_gather` of the step's weights.
- The runtime reduce-scatters each bucket instead of all-reducing it. Rank r owns share r of each tensor (the same
  chunks as P1's schedule), so ownership does not depend on how the buckets were grouped. A bucket is laid out by
  rank (every tensor's share 0, then every tensor's share 1, ...), so rank r's shares are one chunk of the ring; the
  host ring now takes explicit chunk boundaries.
- `adam_step` and `grad_step` update a sharded tensor's share only, with moments of the share's size.
- At stage 3 a weight is compact: its data holds only the rank's share, while its shape and gradient stay whole, so
  shape-only readers and the gradient's buckets do not change. A gather is an all-gather on the ring into a new
  tensor, counted against the budget like any other.
- At stage 2 the communication thread keeps the share of the summed gradient and frees the full gradient as soon as
  its bucket is scattered. A rank's two threads therefore count into one pair of memory counts, updated atomically.

### Results

`adam.nova`'s training (a 16 → 32 → 1 network on 64 rows, Adam, five steps) gives one rank's losses and weights to the
last digit printed at every stage, and each rank's peak is exactly what the compiler predicts:

| Run | Each rank's peak |
|---|---|
| one rank, the whole batch | 76,040 bytes |
| 4 ranks, stage 0 | 40,840 |
| 4 ranks, stage 1 | 34,312 |
| 4 ranks, stage 2 | 31,048 |
| 4 ranks, stage 3 | 27,784 |
| 4 ranks, a budget of 27,000: stage 3 and recomputation | 25,736 |

Stage 1 saves 6,528 bytes, three quarters of Adam's 8,704. With a budget of 36,000 bytes the compiler picks stage 1,
with 32,000 stage 2, with 30,000 stage 3, and says why:

```
remark: each rank can need 40840 bytes (39.9 KiB), over its budget of 36000 bytes (35.2 KiB): ZeRO's stage 1 shards
the optimizer's state over the 4 ranks, so each can need 34312 bytes (33.5 KiB), with the same communication (a
reduce-scatter and an all-gather in place of each all-reduce)
```

Training with `grad_step` (`data-parallel.nova`) gives one rank's weights at every stage too. CI checks these
(`test/Run/adam.nova`, `test/Run/zero.nova`, `test/Run/data-parallel.nova`, `test/Analysis/zero.mlir`), runs
`adam.nova` against the interpreter, and runs stages 0 to 3 under ThreadSanitizer.

Left for later: gathering a layer's weights while the layer before it runs (prefetching), with each collective waited
for on its own rather than after everything queued before it; and sharding on GPUs, with compiled tensor code there.

## P4. Tensor parallelism

Data parallelism gives each rank some of the rows; tensor parallelism gives each rank a block of the weights. Each
rank then holds less of the model and does a share of each matrix product, at the cost of communication inside every
layer. P4 is in two parts: P4a, tensor parallelism as compiler passes on the `nova` dialect, checked on CPU threads as
P2 and P3 are; and P4b, NovaLM's decoder split across GPUs on SOL.

### Layouts

Under `--tensor-parallel=N` every value has one of three layouts, as in GSPMD and Shardy:

- **whole**: every rank has all of it;
- **split** along a dimension: rank r has block r (rows, or columns);
- **partial**: every rank has a tensor of the whole's shape, and the whole is their sum (what a row-parallel matrix
  product leaves).

`shard(w, dim)` in Nova names a split (on one rank, and in the interpreter, it is a copy). The pass
`--nova-tensor-parallel`, before autodiff, works out every other value's layout in the order the program runs. A
matrix product of a whole value and a column-split weight is column-split, with no communication (Megatron-LM's
column-parallel layer); of a column-split value and a row-split weight, it is partial (the row-parallel layer).
Activations keep their tensor's layout, and a bias added to a split value is split to match. Where an op needs a whole
tensor (a loss, a read, a print) and has a split one, the pass puts in `nova.tp_all_gather`; a partial one,
`nova.tp_all_reduce`. Each collective is made once, and every later op that needs the whole uses it.

### The cost model

When a column-split value meets a weight not yet split, there are two ways on: split the weight along its rows (the
product is partial, summed with an all-reduce where it is next needed whole), or gather the value (an all-gather). The
pass counts the bytes each moves (2(N−1)/N of the product for the all-reduce, (N−1)/N of the value for the
all-gather), takes the smaller, and says so:

```
remark: the weight of line 49 is split along its rows, to match the left side, split along its columns: the ranks sum
this product (an all-reduce of 512 bytes) instead of gathering the left side (16384 bytes (16.0 KiB))
```

So given only the first layer's weight split along its columns, the compiler splits the second along its rows: the
two-layer split Megatron-LM writes by hand. With a wide second weight (a 32 KiB product) it gathers the 16 KiB value
instead.

### The compiler's own choice

With no `shard()`, the pass chooses. It tries each weight (each tensor `requires_grad` marks) split along its rows
and along its columns, where the ranks divide them; propagates each on a copy of the program, the cost model making
its choices inside each; and keeps the plan that leaves each rank the least of the weights (memory is what tensor
parallelism is for), and of those the one whose collectives move the fewest bytes in a training step:

```
remark: no tensor is named by shard(), so the compiler splits the weight of line 18 along its columns: of the splits it
tried, this one leaves each rank the least of the weights (1152 bytes (1.1 KiB) of 4608 bytes (4.5 KiB)) and moves 768
bytes in each training step
```

On the test network it finds the same split as the one named by hand. Mainstream frameworks ask for the split
(Megatron-LM's layers, PyTorch's DTensor plans) or for a few annotations that are then propagated (JAX); searching
every op's layout jointly, as Alpa does with an integer program, is the step past this, which tries one seed weight at
a time and lets propagation and the cost model do the rest.

### Gradients

Autodiff differentiates the program with its collectives, which are each other's adjoints: an all-reduce's gradient
is its result's (whole on every rank, each rank's part counted once); an all-gather's is this rank's block of its
result's (`nova.tp_slice`); a slice's is the ranks' blocks joined. Under Megatron's split each rank's weight
gradients are then exactly those of its blocks, with no communication in the backward pass at all.

### Results (P4a)

`tensor-parallel.nova` trains micro-batch.nova's network with a bias and Adam, its first weight named by
`shard(w1, 1)`. At 2, 4 and 8 ranks the losses and weights are one rank's to the last digit printed (and the
interpreter's), and each rank needs less memory:

| Ranks | Peak per rank |
|---|---|
| 1 | 93,448 bytes |
| 2 | 51,336 |
| 4 | 30,280 |
| 8 | 19,752 |

`tensor-parallel-auto.nova` is the same program with no `shard()`: the compiler's choice gives the same numbers and the
same memory. CI checks both, the IR the pass writes (`test/Analysis/tensor-parallel.mlir`: the layouts, both of the
cost model's choices, the backward pass with no collective, the automatic choice), and runs the ranks under
ThreadSanitizer.

Left for later: tensor and data parallelism together (a 2-D mesh of ranks), splits of tensors of rank above 2, sizes
the ranks do not divide, and searching several seed weights at once.

## P4b and P5, in outline

- **P4b. NovaLM on GPUs.** SmolLM2-135M's decoder split as Megatron-LM splits it, with P1's transport for the
  all-reduces: each attention block's heads and each MLP's columns, then rows. SmolLM2 has 9 query heads on 3
  key/value heads, so it splits over 3 GPUs. Checked against one GPU: the same tokens.
- **P5. Several nodes.** Ranks become processes (MPI), the transport sends over InfiniBand between nodes and NVLink
  within one, and the ring is ordered so that each node's GPUs are adjacent (topology awareness). Possibly pipeline
  parallelism. This depends on SOL giving multi-node GPU jobs.
