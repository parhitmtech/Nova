# Memory budgets: knowing at compile time whether a program fits

A design for an applied-research project in Nova and NovaQuantum. Status: **M1, Q1 and M2 built**:
- the peak report (`--memory-report`), with tensors freed by reference counting;
- qubit limits and allocate-once;
- `--memory-budget` and `@memory` budgets, checked at compile time or at run time;
- autodiff in the compiler (`--nova-autodiff`), and recomputation and micro-batching to fit.

M0 (the failure collection) and M3 (fallback plans and guards) are not built. Each milestone below lists what it
builds and how it is tested.

## 1. The problem

Running out of memory is among the most common ways an ML job fails, and it usually fails late: after the queue wait,
after loading the model, at the first backward pass or the first long sequence. Two different failures hide behind
"out of memory", and they need different answers:

| Failure | What happens | Can the program react? |
|---|---|---|
| **GPU out of memory** | An allocation on the device fails: PyTorch raises `torch.OutOfMemoryError`, a CUDA call returns `cudaErrorMemoryAllocation`. | Yes: it is an error the program sees. It can free memory, switch to a plan that needs less, and retry. |
| **Host out of memory: SIGKILL** | The process's host memory passes a limit: the Linux OOM killer, or the job's cgroup limit under SLURM ("oom-kill event", "exceeded job memory limit"). The kernel sends SIGKILL. | No: SIGKILL cannot be caught. The only answer is to see it coming and act before it arrives. |

What makes memory run out is mostly **shapes and the order of operations, not values**:

- the peak in the backward pass, where saved activations and new gradients are alive together;
- optimizer state allocated lazily at the first step (Adam's two moments), so a job fails at step 1, not step 0;
- sizes that vary: a longer sequence, a larger evaluation batch, a growing KV cache;
- the allocator: fragmentation, and memory a caching allocator holds but does not use;
- leaks: references kept to tensors (or to a whole autograd graph) that should have died.

Exploding gradients are a different problem. They change values (to inf or NaN), not sizes, so they do not by
themselves use more memory. They get their own, smaller track here (section 5.6).

Because the memory a program needs follows from shapes and operation order, a compiler that sees both can say
before the job starts how much memory it will need, and whether it fits.

## 2. Goals

1. **Know before running.** The compiler computes a program's peak memory, as a formula in the sizes it does not
   know yet (batch, sequence length), and reports which tensors are alive at the peak, with source lines.
2. **Budgets in the language.** A program states its budget (`@memory(80 GiB)`); the compiler proves it fits, proves
   it cannot, or says it cannot tell, and says why in Nova's diagnostic style.
3. **Make it fit.** Where it does not fit, the compiler can change the program to need less: recompute activations
   instead of keeping them, split a batch into micro-batches, move tensors to host memory.
4. **Degrade instead of dying.** The compiler prepares plans that need less memory ahead of time; at run time, a
   program near its limit switches to one instead of crashing, and a step either completes or leaves no trace.
5. **The same idea for quantum programs.** A statevector's size is exact at compile time; budgets, errors and the
   choice of how to simulate follow from it.

Not goals: a new allocator for PyTorch; training 36B-parameter models in Nova (the analysis is tested on Nova
programs and, for scale, on measurements of real PyTorch jobs; see section 7).

A note on scale, from the example that started this. Full training of a 36B-parameter model needs about 16 bytes
per parameter (bf16 weights and gradients, fp32 Adam moments and master weights): about 576 GB, far beyond one
80 GB A100, so it does not fit by any arrangement. LoRA on 4-bit weights (about 18 GB of weights) can. And A100s have
no FP8 tensor cores (those start with Hopper). Telling these cases apart before the job starts is the point.

## 3. Where Nova stands

What the design builds on, and what it has to work around:

- **The `nova` dialect** (`compiler/mlir/`, ROADMAP step C) has tensors, tensor ops with memory effects (`MemAlloc`,
  `MemRead`, `MemWrite`), functions and structured control flow (`scf.if`, `scf.while`).
- **Tensor types carry no shape.** `!nova.tensor<f64>` is a reference to a tensor "whose rank and sizes are known at
  run time" (`NovaOps.td`). Sizes enter as SSA values: `nova.zeros %rows, %cols`. So shapes must be *inferred*
  (section 5.1). This is the central design decision.
- **Tensors are references.** They can be shared (`q = p`), changed in place (`nova.set`), and stored in objects and
  containers, which are reference-counted. So a buffer's lifetime is not one SSA value's lifetime (section 5.2).
- **Autograd runs in the interpreter**, on a tape. Moving it into the dialect, so the backward pass is IR the
  compiler can see, is already planned (step C: "autograd as a transformation on the `nova` dialect"). The analysis of
  forward code does not need it; the analysis of a training step does (milestone M2).
- **A known leak**: freed `tensor_heap` entries are never reused, so long training runs outgrow the 256 MB worker
  limit (ROADMAP section 0). A first, concrete runtime fix for this project.
- **NovaQuantum's simulators grow the state one qubit at a time.** The CPU runtime `realloc`s; the GPU runtime
  (`runtime/gpu/statevector.cu`) allocates the doubled state, copies, then frees the old one. Growing to n qubits
  on the GPU therefore needs 1.5 times the final state for a moment: going from 31 to 32 qubits needs 32 GiB + 64 GiB
  = 96 GiB at once, more than an A100's 80 GB, although the final 64 GiB state would fit. Not so on the CPU under
  Linux: measured at 26 and 28 qubits, `realloc` grows a block this large in place (glibc remaps its pages), and the
  peak is the final state; growing is only slower (18–50% in those runs). The qubit count is known at compile
  time, so this peak is avoidable (section 6). The simulators also stop at a fixed count (30 qubits on the CPU, 32 on
  the GPU) with a runtime error, after the program has started.

## 4. Prior work to survey

Memory planning is not new; what this project adds has to be stated against it. To read and confirm before any
claim of novelty:

| Work | What it does | Relation |
|---|---|---|
| XLA buffer assignment and heap simulation; JAX's `compiled.memory_analysis()` | Plans buffers for a whole compiled program; reports its memory before running | Static and exact for static shapes. Closest in spirit to M1. |
| TVM and IREE memory planning; MLIR's bufferization and buffer deallocation | Lifetimes and buffer reuse inside a compiler | The machinery M1 can build on in MLIR |
| Chen et al. 2016, *Training deep nets with sublinear memory cost* | Gradient checkpointing | The basic recomputation trade-off in M2 |
| Checkmate (Jain et al., MLSys 2020) | Optimal rematerialization by integer programming | How M2 can choose what to recompute |
| DTR (Kirisame et al., ICLR 2021) | Rematerialization decided at run time, by heuristics | The runtime alternative to M2's compile-time choice |
| POET, MONeT | Rematerialization combined with paging or operator choice | Wider search spaces for M2 |
| ZeRO, ZeRO-Offload, ZeRO-Infinity | Sharding and offloading optimizer state, gradients, weights | Offload as a fallback in M2 and M3 |
| PyTorch's memory snapshots, expandable segments, selective activation checkpointing | Tools and allocator options for the same failures | The baseline practice M0 measures |
| DNNMem (Gao et al., ESEC/FSE 2020); studies of failed deep-learning jobs | Estimating a model's GPU memory; how often jobs fail and why | Ground truth for "how common", and an estimator to compare against |
| Resource-aware type systems (automatic amortized resource analysis, RAML); refinement types | Resource bounds checked by a type system | Precedent for budgets as part of a program's type |
| Qiskit Aer memory limits, cuStateVec multi-GPU, MPS simulators, circuit cutting | Fitting quantum simulation into memory | The representation choices in section 6 |

The likely contribution is the combination, at the language level: budgets written in the program and checked
with source-level diagnostics; peak memory as a symbolic function of shapes (so "the largest batch that fits" is
computed, not searched for); and fallbacks prepared at compile time that the runtime uses. Whether that is new is
what the survey decides.

## 5. Design: Nova

### 5.1 Shapes: inferred, symbolically

**Decision: a shape analysis over the `nova` dialect, before any change to the type.** Each tensor value gets a
shape: a rank and, per dimension, a symbolic expression in the program's integer SSA values (constants, function
arguments, loop-invariant values). `nova.zeros %r, %c` has shape `[r, c]`; `nova.matmul` of `[b, n, k]` and `[k, m]`
has `[b, n, m]` (with broadcasting as `MatmulPlan` does it); element-wise ops keep their operand's shape.

Where the analysis cannot tell (a shape that depends on data, on a loop-carried value, on a container's contents), the
dimension is *unknown*, and everything depending on it says so rather than guessing.

Alternatives:
- **Shaped types now** (`!nova.tensor<?x?xf64>`, as `tensor` and `memref` do). The right end state: the verifier
  then checks shapes, and lowering to `linalg` needs them. But it changes every op and every test at once, and
  reference semantics mean a tensor's shape can change through an alias (a write through `q` is a write to `p`), so
  the type would have to describe the reference, not the value. Later, once the analysis shows what is needed.
- **Shapes only at run time** (instrument the allocator, record the peak). Measures one run; says nothing about the
  next run's sizes, and only after the memory is spent. Used as the check on the analysis (section 7), not as the
  analysis.

### 5.2 Lifetimes: from SSA values to buffers

A buffer is made by an op with `MemAlloc` and freed when its reference count reaches zero. Its lifetime ends after the
last use of *any* value that may refer to it. So:

1. **Alias analysis.** Which values may refer to the same buffer: assignment, passing as an argument, returning,
   `scf` results and block arguments. Within a function this is exact for the SSA dataflow.
2. **Escape.** A tensor stored in an object field or a container escapes: its lifetime is bounded by the container's,
   which is conservatively the end of the enclosing function, or unknown if the container is returned.
3. **Liveness** over the structured control flow: a buffer is live from its allocation to the last use of its alias
   set. In an `scf.while`, a buffer allocated in the body and dead by the end of the iteration does not accumulate;
   one carried across iterations does.

Conservative errors are allowed in one direction only: the analysis may say a buffer lives longer than it does (the
peak it reports is then an upper bound), never shorter.

### 5.3 Peak memory

At each program point, the live buffers' sizes are summed; the peak is the maximum over program points. Sizes are
symbolic (`8 * b * n * m` bytes for `f64`), so the peak is a maximum of sums of products: kept as an expression,
simplified where dimensions are related, and evaluated when the sizes are given.

What the compiler reports (`nova-opt --nova-memory-report`, and later the IDE):

```
peak: 8*(b*n*k + k*m + 2*b*n*m) bytes, at line 42
  with b = 64, n = 4096, k = 4096, m = 4096: 24.1 GiB
  live at the peak: x (line 30), w (line 31), h (line 41), y (line 42)
largest b with peak <= 80 GiB: 213
```

Calls: a function's peak is summarized as a formula in its parameters' shapes (computed once, used at every call),
so the analysis is interprocedural without inlining. Recursion gets the unknown bound.

### 5.4 Budgets in the language

A budget is attached to a function or to `ignite`:

```python
@memory(80 GiB)
def train_step(Model m, Tensor x, Tensor y):
    ...
```

The compiler gives one of three answers:

| Answer | When | Result |
|---|---|---|
| **Fits** | The peak's upper bound is within budget for every size the program allows | Compiles; the bound is in the report |
| **Does not fit** | The bound exceeds the budget for the sizes given (constants, or declared ranges) | A compile-time error, with the peak and the tensors alive there |
| **Cannot tell** | A size is unknown | A warning naming the size; the compiler inserts a run-time check of the budget before the allocation that could exceed it |

Sizes the compiler cannot see can be given ranges (`@sizes(b <= 64, seq <= 8192)`), so "fits" can be proved for all
of them. A diagnostic in Nova's style (ERRORS.md):

```
error: train_step needs up to 91.3 GiB, over its budget of 80 GiB
  --> model.nova:42:18
   |
42 |     Tensor a = softmax(q @ transpose(k))
   |                        ^^^^^^^^^^^^^^^^ the peak: 64 x 4096 x 4096 scores (8.0 GiB) with 11 other tensors live
   = help: recompute the attention scores in the backward pass (-1 copy), or split the batch in 2
```

The syntax is a proposal. Nova has no annotations yet: `@` is only the matmul operator. A line starting with `@`
before a `def` is still unambiguous (no statement starts with a binary operator), so the parser can tell the two
apart; the alternative is a clause on the function itself (`def train_step(...) within 80 GiB:`). Either way the
budget belongs to a function, where the peak is, not to a type.

### 5.5 Making it fit (M2)

When a training step does not fit, three transformations trade time for memory. All need the backward pass as IR
(autograd in the dialect, step C):

- **Recompute (rematerialization).** Keep fewer forward activations and recompute them in the backward pass. Choosing
  which, to fit the budget at the least extra compute, is the problem Checkmate solves exactly (by integer
  programming) and greedy heuristics solve approximately. Start greedy, compare with the exact solution on small
  graphs.
- **Micro-batches.** When the peak grows with the batch size `b`, split the step into `k` micro-batches and
  accumulate gradients: the peak formula gives the smallest `k` that fits, directly.
- **Offload.** Move tensors not needed for a while to host memory and back. Only when the first two do not suffice:
  it costs bandwidth, and it moves the risk from GPU memory to host memory (the SIGKILL case).

### 5.6 At run time (M3)

- **Fallback plans.** The compiler emits the step in versions ordered by memory: as written; with recomputation; with
  micro-batches. When an allocation fails (the catchable case), the runtime frees the step's memory and runs the step
  again with the next version, instead of stopping.
- **Steps that complete or leave no trace.** A step writes parameters and optimizer state only at its end, so a step
  abandoned for lack of memory changes nothing, and running it again is safe.
- **Seeing SIGKILL coming.** The runtime reads its cgroup's memory use and limit (cgroup v2: `memory.current`,
  `memory.max`, `memory.events`) and, past a threshold, saves a checkpoint and switches to a plan that needs less host
  memory, before the kernel acts.
- **Numerical guards** (the exploding-gradient track): a check for inf and NaN fused into the backward pass the
  compiler generates, gradient-norm clipping as one op, and a step skipped (not applied) when the check fails.

## 6. Design: NovaQuantum

A statevector of n qubits holds 2ⁿ amplitudes of 16 bytes (complex double): 30 qubits need 16 GiB, 32 need 64 GiB, 33
need 128 GiB. In the `qnova` dialect qubits are linear SSA values, so the number alive at once is read off the IR:

1. **Count the qubits** a program allocates, through functions, branches and loops (a loop that allocates qubits per
   iteration gives a count in the loop bound). This gives the peak exactly: no aliasing, no reference counting.
2. **Allocate once.** With the count known, the runtime allocates the final state at the start instead of doubling it
   qubit by qubit. That removes the GPU's 1.5x peak of section 3: 32 qubits then fit on an 80 GB A100 (64 GiB),
   where growing to them needs 96 GiB. Confirmed on SOL's A100-SXM4-80GB (`runtime/gpu/reserve_sol.sh`): grown to 32
   qubits, the runtime runs out of device memory; reserved, it runs, with 65,965 MiB in use at most (the 64 GiB
   state and CUDA's own memory).
3. **Budgets and errors at compile time.** `@memory` on a circuit, and the simulator's limit, checked before running:

   ```
   error: this circuit uses 33 qubits; its statevector needs 128 GiB, over the 80 GB of an A100
   ```

4. **Choosing how to simulate.** Past one GPU: split the state across GPUs (cuStateVec-style), or simulate as a
   matrix product state with a bounded bond dimension (exact for low entanglement, approximate otherwise), or cut the
   circuit. The compiler can choose from the qubit count and the circuit's structure, and say which it chose.

For hardware, the resource is not bytes but qubits, connectivity and circuit depth (the neutral-atom scheduler already
works with these); budgets on them follow the same pattern and are a later step.

## 7. Evaluation

- **M0: a collection of real failures.** On SOL, a set of PyTorch jobs that run out of memory for each cause in section
  1, each reproducible from one script, with the peak measured (`torch.cuda.max_memory_allocated`, memory snapshots)
  and the failure recorded (exception or SIGKILL). It shows which causes a compiler can address and which it cannot
  (fragmentation, for one, is the allocator's).
- **Accuracy of the analysis.** For Nova programs: the predicted peak against the peak the runtime measures (a
  counter of live bytes in the interpreter and the native runtime), on the golden tests and benchmarks, at several
  sizes. The bound must never be below the measurement; how far above is the quality measure.
- **Budgets and fitting.** Programs that do not fit, made to fit by M2: the memory saved and the time it costs,
  against Checkmate's optimum on small graphs.
- **NovaQuantum.** The 32-qubit case on an A100 before and after allocating once; compile-time errors for circuits
  over the limit, tested like the existing quantum error tests.

Testing follows the repository's practice: lit/FileCheck tests for the analysis pass and its report, golden tests
for diagnostics, and differential tests (interpreter against native) for anything that changes what runs.

## 8. Milestones

| | What | Builds on | Tested by |
|---|---|---|---|
| **M0** | The collection of failures on SOL; the measured-peak counter in Nova's runtimes; the `tensor_heap` reuse fix | — | Scripts and logs; a long-training golden test that stays under the worker limit |
| **M1** | Shape analysis, lifetimes and the peak report (`--nova-memory-report`) on the `nova` dialect | Step C1 | FileCheck tests; predicted vs measured peaks |
| **Q1** | Qubit counting, allocate-once, compile-time statevector limits | `qnova` dialect | Quantum error tests; the 32-qubit case on SOL |
| **M2** | `@memory` budgets and diagnostics; recomputation and micro-batching | M1, autograd in the dialect | Golden diagnostics; memory saved vs time spent |
| **M3** | Fallback plans, steps that complete or leave no trace, the cgroup guard, numerical guards | M2 | Fault injection: forced allocation failures and lowered cgroup limits |

M1 and Q1 are the first deliverable: both build on code that exists.

## 9. Open questions

- How precise must aliasing be before the bound is useful? Measure on the benchmarks before refining.
- Where does the analysis meet the allocator? A caching allocator's reserved memory is above the live bytes; the
  budget should be checked against reserved memory, which needs a model of the allocator (or an allocator Nova
  controls).
- Symbolic maxima can grow large (one term per program point). Keep the dominant terms only, with a proof the rest
  are smaller? Or evaluate at the declared ranges?
- `@memory` on a function, a block, or a type? A function first, since the peak is a property of an execution.

## 10. After this: the KV cache

A KV cache in inference grows with every token; serving systems page it (PagedAttention), compress it (quantized
caches) or evict from it (sliding windows, heavy-hitter retention), mostly at run time. With the peak formula of M1 in
hand, the next question is which of those a compiler can decide or prepare ahead: cache sizes and page layouts from
the budget, the point at which to switch strategy, kernels specialized for each. A separate design, after M3.
