# Distributed training and inference in Nova (P1–P5)

Nova's compiler already knows two things that distributed training needs: when each gradient is produced (autodiff is
a compiler pass, [MEMORY_BUDGETS.md](MEMORY_BUDGETS.md)), and how many bytes each step needs (peak memory is a formula
of the program's sizes). This phase uses both: collectives of our own, data parallelism in the language, memory
budgets that choose how to shard, and tensor parallelism as a compiler pass.

| Step | What | Checked against |
|---|---|---|
| **P1** | Collectives across the GPUs of one node: all-reduce, reduce-scatter, all-gather, by a ring of our own | NCCL, opened at run time, as cuBLAS was for the matmul |
| **P2** | Data parallelism in the language: the autodiff pass inserts gradient all-reduces, in buckets, overlapped with the backward pass | the same training on one GPU with the whole batch |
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

## P2–P5, in outline

- **P2. Data parallelism.** `@distributed(gpus=4)` on a training step. Each GPU runs the same step on its share of
  the batch. The autodiff pass knows when each parameter's gradient is final in the backward pass, so it groups
  gradients into buckets of about 25 MB and starts each bucket's all-reduce as soon as the bucket is complete, while
  the rest of the backward pass runs. PyTorch does this with hooks at run time; here it is scheduled at compile time.
  Checked against one GPU running the whole batch: the same loss and the same updated weights, to reduction-order
  tolerance.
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
