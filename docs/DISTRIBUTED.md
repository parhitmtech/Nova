# Distributed training and inference in Nova (P1–P5)

Nova's compiler already knows two things that distributed training needs: when each gradient is produced (autodiff is
a compiler pass, [MEMORY_BUDGETS.md](MEMORY_BUDGETS.md)), and how many bytes each step needs (peak memory is a formula
of the program's sizes). This phase uses both: collectives of our own, data parallelism in the language, memory
budgets that choose how to shard, and tensor parallelism as a compiler pass.

| Step | What | Checked against |
|---|---|---|
| **P1** | Collectives across the GPUs of one node: all-reduce, reduce-scatter, all-gather, by a ring of our own | NCCL, opened at run time, as cuBLAS was for the matmul |
| **P2** | Data parallelism in the language: the compiler splits each training step's rows across ranks and sums the gradients in buckets, overlapped with the backward pass | the same training on one rank with the whole batch |
| **P3** | Memory budgets that choose ZeRO-style sharding when a step does not fit on one GPU | the budget's formula against measured peaks |
| **P4** | Tensor parallelism: sharding annotations, a propagation pass on the `nova` dialect, collectives inserted, a communication cost model; NovaLM inference on 2–4 GPUs | the same tokens as one GPU |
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

## P3–P5, in outline

- **P3. Sharding chosen by the budget.** When `@memory(80 GiB)` does not fit, the compiler tries ZeRO's stages in
  order: shard the optimizer state (stage 1), then the gradients (stage 2), then the weights (stage 3, gathered
  layer by layer when needed). It picks the first that fits, from the same peak-memory formula, and reports the
  communication it adds.
- **P4. Tensor parallelism.** A tensor's layout across GPUs is part of its type, for example split along its
  columns over a mesh of 4. A propagation pass on the `nova` dialect works out every other value's layout, and
  inserts a collective wherever an operation's inputs disagree (an all-reduce after a row-split matmul, an
  all-gather before an operation that needs the whole tensor). This is what GSPMD and Shardy do for XLA, and what
  MLIR's mesh dialect describes. A cost model (bytes moved over link bandwidth, against the compute saved) chooses
  between layouts. The first program is NovaLM's decoder on 2–4 GPUs, with its projections split as Megatron-LM
  splits them, giving exactly the tokens of one GPU.
- **P5. Several nodes.** Ranks become processes (MPI), the transport sends over InfiniBand between nodes and NVLink
  within one, and the ring is ordered so that each node's GPUs are adjacent (topology awareness). Possibly pipeline
  parallelism. This depends on SOL giving multi-node GPU jobs.
