<div align="center">

<img src="docs/assets/novaquantum-hero.svg" alt="NovaQuantum: an SSA-based compiler on MLIR and LLVM. Nova programs go through the front end, the nova dialect in SSA form and the llvm dialect to native executables. Quantum circuits in the qnova dialect are decomposed into neutral-atom native gates, optimized, routed by moving atoms, scheduled into hardware layers, and checked on a statevector simulator." width="100%">

[![CI](https://github.com/parhitmtech/NovaQuantum/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/parhitmtech/NovaQuantum/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/compiler-C%2B%2B17-a5a2ff?style=flat-square)
![MLIR and LLVM 20](https://img.shields.io/badge/MLIR%20%C2%B7%20LLVM-20-f2c879?style=flat-square)
![Neutral atoms](https://img.shields.io/badge/quantum-neutral%20atoms-76dac4?style=flat-square)
![CUDA and Triton](https://img.shields.io/badge/GPU-CUDA%20%C2%B7%20Triton-f5a6b1?style=flat-square)
![Tests](https://img.shields.io/badge/tests-lit%20%C2%B7%20differential-7cb8f2?style=flat-square)
[![VS Code Marketplace](https://img.shields.io/badge/VS%20Code%20Marketplace-Nova%20Quantum%20Compiler-007acc?style=flat-square&logo=visualstudiocode)](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-quantum)
[![VS Code Marketplace](https://img.shields.io/badge/VS%20Code%20Marketplace-Nova%20Compiler-007acc?style=flat-square&logo=visualstudiocode)](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-programming-language)

**[Install](#install)** · [Native code](#nova-to-native-code) · [Quantum](#quantum-circuits-for-neutral-atom-machines) ·
[GPU kernels](#gpu-kernels-written-in-nova) · [Try it](#try-it) · [The language](#the-nova-language) ·
[Technical report](docs/paper/NovaQuantum_Research_Paper.pdf) · [Roadmap](docs/ROADMAP.md)

</div>

NovaQuantum is a compiler written from scratch in C++ on top of MLIR and LLVM. It compiles three kinds of code:

- **Nova programs to native code.** Nova is a statically typed language with Python's syntax, made for machine
  learning. The compiler checks every program's types before it runs, turns it into SSA form in MLIR (using a tensor
  dialect of its own), and then uses LLVM to build a native executable. In CI, every compiled program must behave
  exactly like Nova's interpreter.
- **Quantum circuits to neutral-atom machines.** You write circuits in Nova with a `qubit` type and `qpu` gates. They
  compile to `qnova`, a dialect where each qubit is an SSA value. The compiler breaks gates down into the machine's
  native gates, optimizes them, moves atoms to bring qubits together, and groups the work into the parallel layers
  the hardware runs. A simulator checks every compiled circuit against the original.
- **GPU kernels to Triton.** A `@kernel` function works on blocks of values, as in Triton. The compiler lowers it
  through its own `tile` dialect to Triton IR, and Triton turns that into GPU code. A 12-line matrix multiply written
  in Nova comes out software-pipelined, and on tensor cores in TF32.

Around these three:

- **Memory limits checked at compile time.** The compiler works out a program's peak memory as a formula of its
  sizes. A budget such as `@memory(80 GiB)` is proved or refuted before the program runs. Gradients are computed
  inside the compiler, and a training step that is over budget is made to fit by recomputing values or splitting
  the batch.
- **Circuits that respect a real machine.** A JSON file describes the machine. The compiler uses it to plan atom
  moves, to place atoms in entangling and storage zones, and to check `@fidelity(0.95)` budgets. It also computes
  exact gradients of circuits.
- **Language models and vector search in Nova** (`lm_*`, `vdb_*`), backed by two Rust libraries written for this
  project: [NovaLM](https://github.com/parhitmtech/NovaLM) for model weights, inference and a paged KV cache, and
  [NovaDB](https://github.com/parhitmtech/NovaDB), a vector database.

You can also use it in the browser. The **NovaComp cloud IDE** compiles quantum programs and OpenQASM circuits in a
locked-down sandbox, runs them, and shows the results along with gate counts and hardware timing.

The project grew out of [Nova](https://github.com/parhitmtech/Nova) and keeps its full history: the language, its
interpreter, the hand-written CUDA and Triton kernels, and the cloud IDE all live here.

The [technical report](docs/paper/NovaQuantum_Research_Paper.pdf) covers the design, how each result is checked,
and the measurements ([LaTeX source](docs/paper/novaquantum.tex)).

## Install

Both compilers come as VS Code extensions. Everything they need, LLVM and MLIR included, is inside, so there is
nothing else to install. They run on Linux (x64) and Windows (x64).

| Extension | What it does | Install |
|---|---|---|
| **Nova Quantum Compiler** | Compiles quantum circuits in Nova or OpenQASM 3 for neutral-atom machines. Shows each circuit's cost above it and the circuit at every stage, runs it on the simulator, and exports OpenQASM. | [Marketplace](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-quantum) · `code --install-extension parhitmathur.nova-quantum --pre-release` |
| **Nova Compiler** | The Nova language: errors as you type, quick fixes, hover, completion, Run, a step debugger (F5) and a REPL. Installed with Nova Quantum Compiler. | [Marketplace](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-programming-language) · [Open VSX](https://open-vsx.org/extension/parhitmathur/nova-programming-language) |

[Getting started](docs/GETTING_STARTED.md) walks from installing to a first program and
[a first quantum circuit](docs/GETTING_STARTED.md#7-a-first-quantum-program). To build from source, see
[Try it](#try-it).

## Nova to native code

```
prog.nova ─▶ front end ─▶ nova + scf + arith + func (SSA) ─▶ runtime calls ─▶ llvm dialect ─▶ LLVM IR ─▶ executable
             types,       if results as phis, loop            dialect           MLIR's own       clang -O2
             generics     variables as block arguments        conversion        conversions      + C runtime
```

- **SSA from a checked tree.** Each variable maps to the SSA value it currently holds. The results of an `if` act as
  phi nodes, and loop variables travel as block arguments. Structured regions have no jumps, so `break`, `continue`
  and `return` become flags. A generic function becomes one `func.func` for each set of argument types.
- **A tensor dialect written in TableGen.** Each operation declares how it touches memory (allocate, read, write)
  and whether it can fail at run time. That lets MLIR's standard passes (CSE, loop-invariant code motion,
  canonicalization) optimize it without changing what the program does.
- **Conversion to LLVM.** A type converter turns tensors into pointers everywhere they appear, with one rewrite
  pattern per operation. `nova-compile` runs the whole pipeline in one process, so run-time errors point at the
  right line of Nova source.
- **Differential testing in CI.** Every program runs both compiled and interpreted, and the output and exit status
  must match. All 60 programs that compile natively match. This found two real bugs: the interpreter printed a
  tensor's handle instead of its values, and integer division by zero was undefined behavior in LLVM. Division now
  goes through an explicit check, which the optimizer removes when the divisor is a nonzero constant.

| Benchmark | Interpreter | Nova native | Speedup | Same program in C, clang -O2 |
|---|---|---|---|---|
| `calls` (naive fib(30), 1.3M calls) | 633 ms | 2.9 ms | **215×** | 2.5 ms |
| `int_loop` (3M iterations) | 159 ms | 1.0 ms | **157×** | 2.1 ms (64-bit ints) |
| `fibonacci` (fib(35)) | 53 ms | 26 ms | 2.1× | 34 ms |

Median of 7 runs, including process start (`compiler/mlir/utils/benchmark.py`). The interpreter caches the results
of pure functions, so for fib(35) it skips most of the 30M calls that native code makes.

## Quantum circuits for neutral-atom machines

Circuits are written in Nova, using a `qubit` type and gates from the built-in `qpu` module:

```python
ignite:                                 # quantum teleportation: examples/quantum/teleport.nova
    qubit a = qpu.alloc()
    qubit b = qpu.alloc()
    qubit c = qpu.alloc()
    qpu.ry(a, 2.0943951023931953)       # the state to send: |1> with probability 0.75
    qpu.h(b)
    qpu.cx(b, c)                         # b and c entangled
    qpu.cx(a, b)
    qpu.h(a)
    bool m1 = qpu.measure(a)
    bool m2 = qpu.measure(b)
    if (m2):                             # classical feedback
        qpu.x(c)
    if (m1):
        qpu.z(c)
    qpu.probs(c)                         # |0>: 0.2500  |1>: 0.7500, whatever was measured
```

They compile to `qnova`, where each qubit is an SSA value. When a gate changes a qubit variable, the compiler
creates a new SSA value, exactly as it does for ordinary variables. A loop carries a qubit as a block argument, and
an `if` returns it as a result:

```mlir
%bit, %a1 = qnova.measure %a0
%c1 = scf.if %bit -> (!qnova.qubit) {   // the corrected qubit: a phi on the circuit's wire
  %x = qnova.x %c0
  scf.yield %x : !qnova.qubit
} else {
  scf.yield %c0 : !qnova.qubit
}
```

- **No copying of quantum states, checked twice.** The type checker rejects code that would copy a qubit: assigning
  one, passing one to a function, or giving the same qubit to one gate twice. In the IR, a verifier checks that
  each qubit value is used at most once on every path.
- **The machine's native gates.** `--qnova-decompose` rewrites gates such as `h`, `cx`, `cp` and `swap` into the
  laser pulses a neutral-atom machine actually runs: Raman rotations and the Rydberg `cz`.
- **Optimization on SSA.** Gates that undo each other cancel, rotations merge, and diagonal gates move past `cz`.
  Gates that cannot affect any measurement are removed.
- **Scheduling for the hardware.** Atoms sit on a grid. Instead of inserting SWAP gates, the compiler **moves atoms**
  with optical tweezers. Work is packed into layers, and `cz` gates that run together are kept far enough apart
  that they do not disturb each other.
- **Down to timed instructions.** A third dialect, `atom`, is the machine's instruction stream: loading atoms,
  laser pulses, tweezer moves, and one global Rydberg pulse per layer, each with a start time and a duration
  (`nova-compile --hardware`).
- **Checked on a simulator.** A statevector simulator runs every circuit as written and as compiled, and CI
  requires the same probabilities. It also runs the timed hardware program. That check caught a scheduler bug in
  which two atoms collided, a bug invisible at the gate level
  ([QUANTUM.md](docs/QUANTUM.md#the-hardware-layer-timed-instructions-the-atom-dialect)).
- **OpenQASM 3 in and out, checked against Qiskit.** Circuits can be exported to and imported from OpenQASM.
  Qiskit's own simulator agrees with Nova in **all 88 comparisons**
  ([BENCHMARKS.md](docs/BENCHMARKS.md#against-qiskit-through-openqasm)).
- **In the cloud IDE.** The IDE sends quantum programs to `nova-compile --run`, which compiles them in memory with
  LLVM's JIT and runs them on the simulator.
- **On the GPU.** A CUDA statevector simulator can replace the CPU one (`nova-compile --gpu`). On an A100 it matches
  the CPU to 10⁻¹⁷ and runs at **1.6 TB/s, 77–81% of peak memory bandwidth**. That is **256–529× faster** than one
  CPU core at 20–24 qubits. A 28-qubit circuit of 695 gates takes 3.1 s
  ([BENCHMARKS.md](docs/BENCHMARKS.md#the-statevector-simulator-on-a-gpu)).

| Circuit | Qubits | Native gates | After optimizing | Saved | Atom moves | Layers | Gate time | Move time | Matches original |
|---|---|---|---|---|---|---|---|---|---|
| GHZ | 12 | 57 | 45 | 21% | 7 | 26 | 10.9 µs | 80.0 µs | yes |
| QFT, then its inverse | 8 | 764 | 4 | **99%** | 0 | 1 | 1.0 µs | 0 | yes |
| random, 120 gates | 8 | 483 | 355 | **27%** | 26 | 244 | 109.5 µs | 725.2 µs | yes |
| random, 300 gates | 12 | 1026 | 867 | 15% | 72 | 496 | 219.3 µs | 1727.4 µs | yes |

Moving atoms takes 3–8 times as long as all the gates, so on this machine model the routing decides the run time.
The last column checks both the native circuit and the hardware program. The design, with the physics behind each
rewrite, is in [docs/QUANTUM.md](docs/QUANTUM.md).

### Machine files, fidelity budgets and gradients

[docs/QUANTUM_MACHINE.md](docs/QUANTUM_MACHINE.md) replaces the single built-in machine model with one read from a
file. Every step is measured:

- **A machine file.** `--machine=m.json` sets the grid, the zones, distances, tweezer limits, timings and error
  rates.
- **Moving many atoms at once.** Moves in a layer are grouped into sweeps that the tweezers can make together.
- **Zones as register allocation.** Slots in the entangling zone are treated as registers and the storage zone as
  memory. The atom needed furthest in the future is sent back to storage first. This halves the moves on QFT-8 and
  on random circuits. On a chain of CX gates it makes the circuit slower, and the design doc explains why.
- **Fidelity budgets.** The compiler estimates a circuit's fidelity from the machine's error rates. A circuit under
  its `@fidelity(0.95)` budget is a compile error that says where the fidelity is lost.
- **Gradients.** `qpu.gradient(energy(theta))` computes exact gradients with the parameter-shift rule. The shifted
  runs share their common start, which saves 35% of the gates at 16 qubits.

## GPU kernels written in Nova

```python
@kernel                                   # examples/kernels/matmul.nova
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

- **Type-checked like the rest of Nova.** Blocks have types (`Block<int>`, `Block<float>`, `Block<bool>`), and the
  checker enforces the rules: block sizes must be constant powers of two, masks must be `bool`, and kernels are
  launched, not called.
- **Lowered through MLIR.** `nova-compile --emit=ttir` lowers kernels to the `tile` dialect and then writes Triton
  IR. It writes the IR as text on purpose: Triton ships its own version of LLVM, so linking against it is not an
  option.
- **Checked in CI.** Triton compiles Nova's matmul for an A100. The loop comes out software-pipelined, and the TF32
  version runs on tensor cores.
- **FlashAttention, and decoding from a paged cache.** `attention.nova` is FlashAttention's forward pass, and
  `decode.nova` reads keys and values through NovaLM's paged KV cache. A NumPy interpreter of the Triton IR checks
  every kernel's numbers in CI.
- **A whole language model.** `llama.nova` is every step of a Llama model's forward pass for one token, written as
  13 kernels, with bf16 versions of the six that read weights. On SmolLM2-135M it reproduces NovaLM's CPU
  results to within 5e-6, with the same next token every time.
- **Measured on an A100.** Vector add reaches 99% of PyTorch's bandwidth, and the FP32 matmul 81% of cuBLAS at
  4096³. Every kernel matches PyTorch. The TF32 matmul (32% of cuBLAS) and FP32 attention (33% of PyTorch's) still
  need larger tiles. Details are in [docs/KERNELS.md](docs/KERNELS.md#8-on-the-gpu-the-first-measurements).

### NovaLM on the GPU

NovaLM runs SmolLM2-135M on an A100 using only these Nova kernels. It produces exactly the CPU's tokens, and it got
faster step by step:

| Version | Tokens per second |
|---|---:|
| NovaLM on the CPU, one thread | 57 |
| First GPU version, one kernel per operation | 72 |
| Kernels fused, next token picked on the GPU | 155 |
| Wider blocks of work per kernel, one CUDA graph per token | 384 |
| Block shapes chosen by a sweep against cuBLAS | 517 |
| RMSNorm computed once instead of in every program | 629 |
| Attention split along the sequence as well as by head | 730 |
| RoPE and the KV-cache write in one kernel | **742** |
| The same with bf16 weights | **750** |

Each step was guided by a profile: first launch overhead, then memory latency inside the kernels, then the shape of
each kernel's work. bf16 weights halve the bytes read but gain only 2%: at this model's size each kernel's time is
mostly a fixed cost of a few microseconds, not memory traffic. Getting much faster needs fewer, larger kernels.

Against PyTorch on the same A100 (torch 2.6, transformers 4.57), decoding the same prompt:

| | f32 | bf16 |
|---|---:|---:|
| Hugging Face `transformers`, the usual way (eager) | 38 | 41 |
| A PyTorch decoding step, compiled by `torch.compile`, as one CUDA graph | 452 | 540 |
| **Nova's kernels, as one CUDA graph** | **742** | **750** |

Nova's kernels are 1.6 times as fast as the best PyTorch path in f32, with the same tokens. In bf16 they are 1.4
times as fast, and they keep the CPU's tokens, because they read bf16 weights into f32 arithmetic, where PyTorch's bf16
computes in bf16 and drifts to other text.

## Memory budgets, language models and vector search

- **Peak memory at compile time** ([docs/MEMORY_BUDGETS.md](docs/MEMORY_BUDGETS.md)).
  `nova-compile --memory-report` gives each function's peak memory as a formula of its sizes. `--memory-budget=8GiB`
  and `@memory(80 GiB)` are proved, refuted, or checked at run time.
- **Gradients in the compiler.** Automatic differentiation runs as a compiler pass (`--nova-autodiff`) and gives the
  same gradients as the interpreter.
- **Fitting a budget.** A training step that is over budget is made to fit by recomputing tensors instead of keeping
  them, or by splitting the batch into micro-batches whose size is solved from the memory formula. Quantum states
  count against the same budget.
- **NovaLM** (Rust). Stores a model's weights in one memory-mapped file, runs inference that matches Hugging Face
  `transformers` on SmolLM2-135M, and keeps a paged KV cache whose blocks are shared between requests with the same
  prompt. Serving stays within a memory budget. For reinforcement learning, rollouts share their prompts, and the
  sampler's log-probabilities equal the trainer's exactly.
- **NovaDB** (Rust). An HNSW vector database with a memory-mapped file format, int8 compression, deletes and tags.
  At 100,000 vectors, int8 cuts memory from 62.6 MiB to 26.0 MiB with recall near 0.97.
- **Both in Nova.** `vdb_open`, `vdb_add` and `vdb_search` work in the interpreter and in compiled code. `lm_open`,
  `lm_generate` and `lm_embed` work in the interpreter. `examples/rag.nova` embeds passages, stores them in NovaDB,
  finds the closest ones to a question, and answers from them.

## Built to be used

People use a compiler through its error messages and its editor support, so both get the same care as the
compiler itself:

- **Clear errors.** Every error and warning has a code (such as `E0502`) explained in
  [docs/ERRORS.md](docs/ERRORS.md), and points at the exact expression. After a syntax error the parser recovers, so
  one run reports every mistake. Run-time errors show the failing expression and the calls that led to it.
- **A fuzzed front end.** libFuzzer feeds random input to the scanner, parser and type checker in CI. It found one
  crash, which is fixed, and then ran 387,899 inputs without a problem in 10 minutes.
- **A language server built on the compiler** (`nova-lsp`). The editor shows exactly the compiler's errors, in about
  a millisecond per edit, with hover, go to definition, completion and quick fixes.
- **VS Code extensions** ([editors/vscode](editors/vscode)), tested inside a real VS Code in CI.

## Try it

You need LLVM and MLIR 20 (with `clang-20`), CMake, Ninja and `lit`. On Ubuntu, install them from apt.llvm.org.

```bash
git clone https://github.com/parhitmtech/NovaQuantum.git && cd NovaQuantum
cmake -G Ninja -S compiler/mlir -B build/mlir -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir \
      -DLLVM_EXTERNAL_LIT=$(command -v lit)
ninja -C build/mlir check-nova                                        # the lit tests

build/mlir/bin/nova-compile compiler/mlir/test/Run/tensors.nova -o t && ./t      # Nova to a native executable
build/mlir/bin/nova-compile compiler/mlir/test/Run/quantum.mlir --qnova-stats -o q && ./q   # a circuit
build/mlir/bin/nova-opt compiler/mlir/test/Run/quantum.mlir --qnova-to-native     # see the compiled circuit
build/mlir/bin/nova-compile examples/quantum/teleport.nova --run --qnova-stats    # compile in memory and run
build/mlir/bin/nova-compile examples/quantum/ghz.qasm --run --hardware --qnova-stats  # OpenQASM, with timing

make -C compiler                                                      # the interpreter, for the checks below
python3 compiler/mlir/utils/difftest.py --build build/mlir --interpreter compiler/build/nova compiler/tests
python3 compiler/mlir/utils/qbench.py --build build/mlir              # the quantum table above
python3 compiler/mlir/utils/benchmark.py --build build/mlir --interpreter compiler/build/nova \
        compiler/benchmarks/compare/*.nova                            # the native-code table above
```

## The Nova language

Nova is a compiled, statically typed language for machine learning. It reads like Python, and it has tensors,
gradients and GPU-cluster training built in. **NovaComp** is the cloud IDE around it: a browser editor that runs Nova
in sandboxed containers, streams the output back, and includes an AI coding assistant.

| | |
|---|---|
| **Syntax** | Python's layout: indentation, `def`, `class`, `if` / `elif` / `else`, `while`, `for`, `switch`. An `ignite:` block is where the program starts. |
| **Types** | Checked before the program runs: `int`, `float`, `double`, `bool`, `string`, `Tensor`, structs, classes, `vector<T>`, `map<K, V>`. A type error is a compile error. |
| **Functions** | Can return several values (`int q, int r = divmod(17, 5)`). A function without parameter types is generic: it is compiled once for each combination of argument types, like a C++ template. |
| **Objects** | Structs, and classes with methods, constructors, inheritance and virtual calls. Generic classes such as `Box<T>`. Objects are freed by reference counting. |
| **Tensors and ML** | Tensors of 1 to 6 dimensions with `+ - * / @`, indexing, slicing and broadcasting; automatic gradients; and `novatorch.nn`, `optim` and `data` in the standard library. |
| **Ways to run** | Compiled to a native executable (`nova-compile`), compiled in memory and run at once (`nova-compile --run`), interpreted with a REPL and a step debugger, in the browser IDE, or as GPU training jobs on a SLURM cluster (`sol.finetune`). |

Where Nova's behavior differs from Python's (integer division, 32-bit `int`, block scoping, references, type errors
at compile time), each difference is listed in [docs/PYTHON.md](docs/PYTHON.md).

An interactive page, [`docs/showcase/index.html`](docs/showcase/index.html), walks through the compiler and shows
the architecture and benchmarks.

```python
orbit novatorch.nn

def scale(x, k):                  # no types written: compiled once per combination of argument types
    return x * k

ignite:                           # the program starts here
    Linear layer = Linear(2, 3)
    Tensor h = relu(layer.forward(randn(4, 2)))
    print(h.rows)                 # 4

    Tensor W = randn(3, 2)
    requires_grad(W)
    Tensor loss = mse_loss(ones(4, 3) @ W, zeros(4, 2))
    backward(loss)                # gradients
    print(tensor_grad(W).rows)    # 3

    print(scale(1.5, 2.0))        # 3.000000
```

## Why Nova

Python is the language of machine learning, but it is dynamically typed and slow, so the real work happens in
C++ and CUDA libraries that Python cannot see into. Nova makes tensors a built-in type that the compiler
understands. That opens the door to things a library cannot do: checking tensor code before it runs, compiling
tensor operations together, and running the same program on a laptop or a GPU cluster.

## What is in the repository

| Part | What it does |
|---|---|
| **Language** | Indentation-based syntax, static types, several return values, generic functions and classes, structs, classes and inheritance, `vector<T>` and `map<K, V>`, and modules through `orbit`. |
| **Tensors and ML** | Tensors of 1 to 6 dimensions, activations, losses, automatic gradients, and `novatorch.nn`, `optim` and `data`. |
| **Compiler** | C++17: a lexer, a flat parse tree, a type checker, lowering to an IR, optional optimizations, a pass that frees each tensor after its last use, an interpreter, and CUDA source output. |
| **MLIR back end** | The `nova` dialect, SSA construction from the checked tree, conversion to LLVM, a C runtime, and differential testing against the interpreter ([docs/DESIGN.md](docs/DESIGN.md)). |
| **Quantum** | Circuits in Nova, the `qnova` dialect, decomposition into neutral-atom gates, optimization, routing by moving atoms, scheduling, the `atom` dialect of timed instructions, and a simulator ([docs/QUANTUM.md](docs/QUANTUM.md)). |
| **GPU kernels** | Kernels written in Nova and compiled through Triton ([docs/KERNELS.md](docs/KERNELS.md)), and hand-written CUDA and Triton matmuls: 82% of cuBLAS in CUDA, 95% in Triton FP32 ([compiler/kernels](compiler/kernels/)). |
| **IDE** | A React and Monaco editor with files, a terminal, a REPL, a step debugger, sharing, and NovaBot, an assistant (Claude through AWS Bedrock) that can read, write and run code. |
| **Execution** | Each run gets its own container with no network, a read-only filesystem, and limits on CPU, memory, time and processes. |
| **GPU training** | `sol.finetune(...)` sends Hugging Face training jobs to ASU's SOL cluster through SLURM. |

## Quick start

You need `make`, a C++17 compiler (g++ or clang++) and Node.js 22.12 or newer.

```bash
git clone https://github.com/parhitmtech/NovaQuantum.git && cd NovaQuantum
make -C compiler                      # builds compiler/build/nova
make -C compiler test                 # the language tests
make -C compiler lsp                  # builds compiler/build/nova-lsp, the language server

export NOVA_HOME=$PWD/compiler        # where `orbit` finds the standard library
compiler/build/nova examples/xor.nova # trains a 2-layer network on XOR
```

<details>
<summary><b>Compiler flags</b></summary>

| Flag | What it does |
|---|---|
| `--check` | Check the file without running it, reporting every error and warning |
| `--warnings` | Also report warnings when running |
| `--diagnostics=json` | Errors and warnings as one JSON document, for tools ([format](docs/ERRORS.md#the-json-format)) |
| `--error-limit=N` | Stop after N errors (default 20; 0 means no limit) |
| `--color=auto\|always\|never` | Colors in error messages (`auto` uses color in a terminal unless `NO_COLOR` is set) |
| `--optimize` | Constant folding, copy propagation, dead-code elimination, loop-invariant code motion, inlining |
| `--dump-tree` | Print the parse tree |
| `--dump-ir` | Print the IR |
| `--debug` | Step debugger |
| `--repl` | Interactive session |
| `--emit-cuda` | Write CUDA source |

</details>

To run the whole IDE locally (server, frontend and Docker workers), follow [docs/SETUP.md](docs/SETUP.md).

## Architecture

```mermaid
flowchart LR
    browser["<b>Browser</b><br/>React 19 · TypeScript<br/>Vite · Monaco"]

    subgraph ec2["AWS EC2"]
        direction TB
        server["<b>Server container</b><br/>Node.js · Express · JWT"]
        workers["<b>Worker containers</b>, one per job<br/>Nova's interpreter, or nova-compile --run<br/>(MLIR + LLVM JIT) for quantum and OpenQASM<br/>no network · read-only<br/>CPU / memory / time limits"]
        server -- "docker run" --> workers
    end

    subgraph cloud["AWS services"]
        direction TB
        bedrock["<b>Bedrock</b><br/>Claude, for NovaBot"]
        ddb[("<b>DynamoDB</b><br/>users · files · NovaBot")]
        s3[("<b>S3</b><br/>files")]
    end

    sol["<b>ASU SOL</b><br/>SLURM → A100 GPU nodes"]

    browser -- "REST · SSE · WebSocket" --> server
    server --> cloud
    server -- "SSH tunnel" --> sol

    classDef ui fill:#1b2033,stroke:#a5a2ff,color:#e6eaf2
    classDef core fill:#111725,stroke:#76dac4,color:#e6eaf2
    classDef ext fill:#111725,stroke:#7cb8f2,color:#e6eaf2
    classDef gpu fill:#111725,stroke:#f5a6b1,color:#e6eaf2
    class browser ui
    class server,workers core
    class s3,ddb,bedrock ext
    class sol gpu
    style ec2 fill:#0c101b,stroke:#242e43,color:#99a6be
    style cloud fill:#0c101b,stroke:#242e43,color:#99a6be
```

CI builds the server and worker images from the same commit and pushes them to GHCR. The EC2 host runs them with
Docker Compose. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the full picture.

<details>
<summary><b>The interpreter's pipeline</b></summary>

```mermaid
flowchart LR
    src["Nova source"] --> mods["Modules<br/><code>orbit a.b</code>"]
    mods --> lex["Lexer<br/>INDENT / DEDENT"]
    lex --> tree["Parse tree<br/>flat, postorder"]
    tree --> check["Check pass<br/>names · scopes · types"]
    check --> lower["Lowering<br/>to the IR"]
    lower --> opt["Passes<br/>--optimize · tensor-free"]
    opt --> interp["Interpreter"]
    opt --> cuda["CUDA source<br/>--emit-cuda"]

    classDef fe fill:#1b2033,stroke:#a5a2ff,color:#e6eaf2
    classDef be fill:#111725,stroke:#76dac4,color:#e6eaf2
    class src,mods,lex,tree,check fe
    class lower,opt,interp,cuda be
```

Generic functions and classes are checked once for each copy. The tensor-free pass frees each tensor after its last
use, and pure recursive functions are cached automatically.

</details>

<details>
<summary><b>How NovaBot works</b></summary>

```mermaid
sequenceDiagram
    autonumber
    participant U as You (IDE)
    participant S as Server
    participant D as DynamoDB
    participant C as Claude (Bedrock)
    participant W as Worker container

    U->>S: POST /agent/chat
    S->>D: load history and memory
    S->>C: system prompt + history + message
    loop up to 5 tool rounds
        C-->>S: tool_use (run_nova_code, read/write file, ...)
        S->>W: compile and run in a sandbox
        W-->>S: output
        S->>C: tool_result
    end
    C-->>S: answer
    S->>D: save the turn, update memory
    S-->>U: streamed over SSE
```

</details>

## Sandboxed execution

Every run gets its own container. The time limit is enforced inside the container, so a job stops even if the
server goes down.

| Limit | Value |
|---|---|
| Network | none (`--network=none`) |
| Filesystem | read-only, all capabilities dropped, `no-new-privileges` |
| CPU, memory, processes | 1 CPU, 256 MB, 32 processes |
| Concurrency | 5 jobs at a time, at most 2 per user (the REPL has its own pool of 2) |

## How Nova compares

| | Nova | Python + PyTorch | JAX | Mojo | Julia |
|---|---|---|---|---|---|
| Typing | Static, checked before running | Dynamic | Dynamic (traced) | Static where declared | Dynamic, inferred |
| Tensors | Built into the language | Library | Library | Library | Library (arrays built in) |
| Gradients | Built in | Library (autograd) | Library (`grad`) | Library | Library (Zygote, Enzyme) |
| Execution | Native code through MLIR and LLVM, or an interpreter | Interpreter + C++/CUDA kernels | XLA compiler | MLIR to native code | LLVM JIT |
| Comes with an IDE, sandbox and GPU cluster | Yes | No | No | No | No |

Nova's strength is that everything fits together: one language, editor, sandbox and path to the GPU. It is a young
language and does not compete on ecosystem size. [docs/COMPARISON.md](docs/COMPARISON.md) covers where it fits and
what it should borrow from these projects.

## Performance

Compiled through MLIR and LLVM, Nova programs run 2–215 times faster than the interpreter and on par with C (see
[the table above](#nova-to-native-code) and [BENCHMARKS.md](docs/BENCHMARKS.md#native-code-through-mlir-and-llvm)).
The charts below measure the interpreter.

### CPU (interpreter)

<img src="docs/assets/cpu-benchmarks.svg" alt="CPU benchmarks, wall-clock ms: calls (naive fib(30)): Nova 1,004, CPython 134, Node 56, C 17. int_loop: Nova 134 (wrong answer from 32-bit overflow), CPython 486, Node 54, C 17. vector_sum: Nova 93, CPython 192, Node 64, C 17." width="100%">

The same program in each language, printing the same result; best of 7 runs including start-up, on an Intel Core
Ultra 7 155H (Windows 11). Nova's interpreter is 2 to 3.5 times faster than CPython on loops and vectors, but about
7.5 times slower on function calls. Note that `int_loop` gives the wrong answer in Nova, because Nova's `int` is
32-bit and overflows without warning.

<details>
<summary><b>The numbers, and how to reproduce them</b></summary>

| Benchmark | Nova | CPython 3.13 | Node 22 | C (gcc -O2) |
|---|---|---|---|---|
| `calls`: naive `fib(30)`, 2.7M calls | 1,004 ms | 134 ms | 56 ms | 17 ms |
| `int_loop`: 3M-iteration arithmetic loop | 134 ms (wrong answer) | 486 ms | 54 ms | 17 ms |
| `vector_sum`: fill and sum a 1M-element vector | 93 ms | 192 ms | 64 ms | 17 ms |

```bash
python3 compiler/benchmarks/compare/run.py --optimize
```

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the method, the caveats, and the bugs the benchmarks found.

</details>

### GPU matmul

<img src="docs/assets/gpu-matmul-ladder.svg" alt="Share of cuBLAS on a 4096 cubed matmul on an A100: naive 13%, tiled 27%, blocked 50%, pipelined 82%, Triton FP32 95%." width="100%">

<img src="docs/assets/gpu-matmul-cases.svg" alt="Share of cuBLAS across five matmul sizes for the pipelined CUDA kernel, Triton FP32 and Triton TF32: 4096 cubed 82, 95, 84; 32 by 512 cubed 79, 99, 89; 64 by 256 cubed batched 77, 112, 98; 1024 cubed 48, 82, 90; 1000 by 999 by 1001 43, 67, 100." width="100%">

<details>
<summary><b>The numbers</b></summary>

Speed as a share of cuBLAS on an NVIDIA A100 (every result matches cuBLAS):

| Case | Best hand-written CUDA kernel | Triton FP32 | Triton TF32 (tensor cores) |
|---|---|---|---|
| 4096 x 4096 x 4096 | 82% | 95% | 84% (111 TFLOP/s) |
| 64 batched 256³ products | 77% | 112% | 98% |
| 1024 x 1024 x 1024 | 48% | 82% | 90% |

The kernels, what limits each one, and how to run them on SOL are in
[compiler/kernels/README.md](compiler/kernels/README.md).

</details>

## Roadmap

```mermaid
flowchart TB
    subgraph done["Done"]
        direction LR
        d1["Front end<br/>lexer · tree · check · lowering"] --> A["A · GPU kernels<br/>CUDA by hand, then Triton"] --> C["C · MLIR dialect in SSA<br/>to native code via LLVM"] --> Q["Q · qnova<br/>to neutral-atom hardware"] --> M["M · Memory budgets<br/>autodiff in the compiler"] --> L["NovaLM · NovaDB<br/>KV cache · vector search"] --> QM["QM · Machine file, zones,<br/>fidelity, gradients"] --> D12["D1–D4 · Nova kernels<br/>to Triton IR · matmul<br/>· FlashAttention · paged decode"] --> L7["L7 · NovaLM on the GPU<br/>742 tokens/s, 1.64x<br/>torch.compile"] --> L8["L8 · Batched serving<br/>7,294 tokens/s, prefill<br/>CPU's tokens exactly"]
    end
    subgraph now["Now"]
        direction LR
        P["P1–P5 · Distributed:<br/>collectives, DDP, ZeRO,<br/>tensor parallelism"]
    end
    subgraph next["Next"]
        direction LR
        E["E · Triton backend for a<br/>simulated accelerator"]
    end
    done --> now --> next

    classDef done fill:#12261f,stroke:#76dac4,color:#e6eaf2
    classDef now fill:#1b2033,stroke:#a5a2ff,color:#e6eaf2
    classDef next fill:#111725,stroke:#34415e,color:#99a6be
    class d1,A,C,Q,M,L,QM,D12,L7,L8 done
    class P now
    class E next
    style done fill:#0c101b,stroke:#242e43,color:#76dac4
    style now fill:#0c101b,stroke:#242e43,color:#a5a2ff
    style next fill:#0c101b,stroke:#242e43,color:#99a6be
```

**Done**

- **Front end and GPU kernels (A).** A production front end, and matmul kernels in CUDA and Triton measured on
  A100s. The decisions are recorded in [docs/DESIGN.md](docs/DESIGN.md).
- **C.** Nova as an MLIR dialect in SSA form, compiled through LLVM and checked against the interpreter in CI.
- **Q.** Quantum circuits compiled for a neutral-atom machine and checked on a simulator.
- **M.** Peak memory and `@memory` budgets at compile time, gradients in the compiler, recomputation and
  micro-batching ([MEMORY_BUDGETS.md](docs/MEMORY_BUDGETS.md)).
- **NovaLM and NovaDB.** Language models and vector search for Nova, with a paged KV cache, serving within a memory
  budget, and reinforcement-learning rollouts.
- **QM.** Machine files, grouped atom moves, zones as register allocation, fidelity budgets, and exact gradients
  ([QUANTUM_MACHINE.md](docs/QUANTUM_MACHINE.md)).
- **D1–D4.** GPU kernels written in Nova and compiled to Triton: matmul, FlashAttention, and decoding from a paged
  KV cache ([KERNELS.md](docs/KERNELS.md)).

- **L7.** NovaLM on the GPU with Nova's kernels alone: SmolLM2-135M on an A100 at 742 tokens per second (750 with
  bf16 weights), the CPU's tokens exactly, 1.64 times the fastest PyTorch path on the same GPU. The goal of 1,000
  tokens per second was not reached; the profiles show that at this model's size it needs fewer, larger kernels
  ([KERNELS.md](docs/KERNELS.md)).

- **L8.** Serving many requests at once on the GPU: the step's kernels take a batch of rows (each one token of one
  sequence) over one shared paged cache, requests join and leave between steps, and a prompt goes in whole in one
  step. On an A100, 32 requests of different lengths are served at 7,294 tokens per second, 9.8 times the
  single-sequence kernels, with the first token 11 times sooner than feeding prompts a token a step, and every
  request gets exactly the tokens it gets alone on the CPU. The projections are matrix products on tensor cores in a
  precision close to f32 (three TF32 products), split along their columns when they have few rows
  ([KERNELS.md](docs/KERNELS.md)).

**Now: distributed training and inference (P1–P5).** Collectives of our own, data parallelism in the language,
memory budgets that choose ZeRO-style sharding, tensor parallelism as a compiler pass, then several nodes
([DISTRIBUTED.md](docs/DISTRIBUTED.md)).

- **P1 is done.** All-reduce, reduce-scatter and all-gather by a ring of our own, exact at every size. On two A100s
  joined by NVLink it matches NCCL (68.5 against 73.9 GB/s for all-reduce at 1 GB, and faster from 1 to 4 MB). On
  four it reaches 75 GB/s against NCCL's 221: one ring uses 4 of each GPU's 12 NVLinks, and NCCL runs several rings
  over different links. That is the next step for the collectives.
- **P2 is done.** `nova-compile --data-parallel=4` runs a training program as 4 ranks, each on a quarter of every
  step's rows, with the gradients summed over the ranks. The compiler proves the step can be split (the analysis
  micro-batching uses), and places each bucket of gradients where its last gradient is final, so its sum runs while
  the backward pass goes on: PyTorch DDP's schedule, read off the IR instead of found by hooks. The weights equal one
  rank's on the whole batch, and each rank needs half the memory. The ranks are threads for now, since compiled
  tensor code runs on the CPU.
- **P3 is done.** Nova gets `adam_step`, Adam with PyTorch's defaults, the same compiled as interpreted. With a memory
  budget for each rank, the compiler picks ZeRO's stage: each rank keeps a quarter of Adam's state (stage 1), of the
  gradients too (stage 2, both with the same communication), and of the weights too (stage 3). At stage 3 each weight
  is gathered just before each op that reads it and freed just after, ZeRO-3's schedule falling out of SSA and
  reference counting. On 4 ranks the measured peaks equal the predicted ones (40,840 bytes per rank, then 34,312,
  31,048 and 27,784), with one rank's weights to the last digit.
- **P4a is done.** `--tensor-parallel=N` gives each rank a block of the weights. A pass on the `nova` dialect works
  out every value's layout (whole, split, or a partial sum), puts in the collectives where layouts disagree, and
  chooses between splitting a weight and gathering an activation by the bytes each moves. Given the first layer split
  by columns it splits the second by rows, Megatron-LM's split; given no annotation at all, it tries each weight's
  split and finds the same one. Autodiff treats the collectives as each other's adjoints, so the weight gradients need
  no communication. On 2, 4 and 8 ranks, one rank's weights to the last digit. Next, P4b: NovaLM's decoder split
  across GPUs.

**Next.** A Triton backend for a simulated AI accelerator (E).

The full plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

<details>
<summary><b>Known gaps</b></summary>

- `int` is 32-bit and overflows without warning ([BENCHMARKS.md](docs/BENCHMARKS.md#issues-found), issue 2).
  Compiled code wraps around exactly as the interpreter does.
- Parts of [docs/SYNTAX.md](docs/SYNTAX.md) describe planned features that are not built yet: `10_000` literals,
  `t.grad`, and `\n` / `\t` escapes.
- `nova-compile` does not resolve `orbit` imports yet, and classes and containers do not compile to native code yet.
  60 test programs compile natively and match the interpreter; the rest run in the interpreter.
- `lm_*` works only in the interpreter so far.

</details>

## Documentation

| Document | What it covers |
|---|---|
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Installing the VS Code extensions, a first program, its errors, the REPL, a first quantum circuit |
| [docs/QUANTUM.md](docs/QUANTUM.md) | Compiling quantum circuits for a neutral-atom machine, and the physics behind each step |
| [docs/QUANTUM_MACHINE.md](docs/QUANTUM_MACHINE.md) | Machine files, atom moves, zones, fidelity budgets, gradients |
| [docs/KERNELS.md](docs/KERNELS.md) | GPU kernels in Nova, the tile dialect, Triton IR, and NovaLM on the GPU |
| [docs/MEMORY_BUDGETS.md](docs/MEMORY_BUDGETS.md) | Peak memory at compile time, `@memory` budgets, gradients, recomputation and micro-batching |
| [docs/SYNTAX.md](docs/SYNTAX.md) | The Nova language |
| [docs/PYTHON.md](docs/PYTHON.md) | How Nova differs from Python |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the IDE, server, sandbox, NovaBot, SOL and compiler fit together |
| [docs/SETUP.md](docs/SETUP.md) | Running and testing everything locally |
| [docs/DEPLOY.md](docs/DEPLOY.md) | Deploying to EC2 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What comes next |
| [docs/DESIGN.md](docs/DESIGN.md) | The compiler's design decisions, with the alternatives and trade-offs |
| [compiler/kernels/README.md](compiler/kernels/README.md) | The hand-written GPU matmul kernels and their A100 results |
| [compiler/kernels/triton/IR_WALKTHROUGH.md](compiler/kernels/triton/IR_WALKTHROUGH.md) | How Triton compiles the matmul, stage by stage |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Performance numbers, the method, and the bugs they found |
| [docs/COMPARISON.md](docs/COMPARISON.md) | Nova next to Python and PyTorch, JAX, Mojo, Julia and others |
| [docs/paper/NovaQuantum_Research_Paper.pdf](docs/paper/NovaQuantum_Research_Paper.pdf) | The technical report |
| [docs/GRAMMAR.md](docs/GRAMMAR.md) | The full grammar of Nova |
| [docs/ERRORS.md](docs/ERRORS.md) | Every error and warning, by code, with how to fix it |
| [docs/RELEASING.md](docs/RELEASING.md) | Publishing the VS Code extensions |

## Repository layout

```
compiler/       the Nova language: C++17 compiler, runtime, standard library, tests, benchmarks
  mlir/         the MLIR back end: the nova, qnova, atom and tile dialects, the tools (nova-compile, nova-opt,
                nova-translate), the C runtime and quantum simulator, machine files, and the lit tests
  kernels/      hand-written CUDA and Triton matmuls, and nova/: Nova's kernels compiled through Triton
  third_party/  NovaDB and NovaLM (git submodules), built into the runtime as one Rust library
  lsp/          nova-lsp, the language server
server/         Node.js and Express backend: login, running code, files, NovaBot
frontend/       React and Vite IDE
examples/       example Nova programs
docs/           the documents above, and the README's graphics
editors/        the VS Code extensions
deploy/         Docker Compose and the deploy script for the EC2 host
tools/          SOL tunnel scripts, migration scripts, the README graphics generator
```

## Contributing

Every pull request runs the required checks in [.github/workflows/ci.yml](.github/workflows/ci.yml). Before you
push, run the language tests with and without the optimizer:

```bash
make -C compiler test
NOVA_TEST_ARGS=--optimize make -C compiler test
```

A change to the language comes with a test in `compiler/tests/` (`name.nova` plus `name.expected`, or `name.error`
for a compile error) and an update to [docs/SYNTAX.md](docs/SYNTAX.md).

When benchmark numbers change, update them in `tools/readme/make_assets.py` and run
`python3 tools/readme/make_assets.py docs/assets` to redraw the charts.

## License

NovaQuantum is licensed under the [Apache License 2.0](LICENSE). To report a security issue, see
[SECURITY.md](SECURITY.md).
