<div align="center">

<img src="docs/assets/hero.svg" alt="Nova: a statically typed language for machine learning, and NovaComp, the cloud IDE that runs it. The compiler runs source through the lexer, parse tree, check pass, IR and passes, to the interpreter or CUDA." width="100%">

[![CI](https://github.com/parhitmtech/Nova/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/parhitmtech/Nova/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/compiler-C%2B%2B17-a5a2ff?style=flat-square)
![Node 22](https://img.shields.io/badge/backend-Node%2022-76dac4?style=flat-square)
![React](https://img.shields.io/badge/IDE-React%20%2B%20Monaco-7cb8f2?style=flat-square)
![CUDA and Triton](https://img.shields.io/badge/GPU-CUDA%20%C2%B7%20Triton-f5a6b1?style=flat-square)
![MLIR](https://img.shields.io/badge/next-MLIR%20dialect-f2c879?style=flat-square)
[![VS Code Marketplace](https://img.shields.io/badge/VS%20Code%20Marketplace-Nova%20Compiler-007acc?style=flat-square&logo=visualstudiocode)](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-programming-language)
[![Open VSX](https://img.shields.io/open-vsx/v/parhitmathur/nova-programming-language?label=Open%20VSX&style=flat-square&include_prereleases)](https://open-vsx.org/extension/parhitmathur/nova-programming-language)

**[Install](#-install)** · **[Showcase](docs/showcase/index.html)** · [Quick start](#-quick-start) · [Architecture](#-architecture) ·
[Performance](#-performance) · [Roadmap](#-roadmap) · [Docs](#-documentation)

</div>

**Nova** is a statically typed programming language for machine learning, with Python-style layout and
tensors, autograd and GPU-cluster training built into the language. **NovaComp** is the cloud IDE around
it: a browser editor that compiles and runs Nova in sandboxed containers, streams the output back, and
includes an AI coding assistant.

> **Where development continues:** [NovaQuantum](https://github.com/parhitmtech/NovaQuantum) carries this
> repository's full history and goes further. Its additions:
> - the MLIR compiler: Nova as an SSA dialect, compiled through LLVM to native code and checked against the
>   interpreter in CI;
> - quantum circuits compiled for neutral-atom hardware;
> - memory budgets known at compile time, with autodiff in the compiler;
> - GPU kernels written in Nova and compiled through Triton;
> - language models and vector search ([NovaLM](https://github.com/parhitmtech/NovaLM),
>   [NovaDB](https://github.com/parhitmtech/NovaDB)).
>
> This repository is the language, its interpreter and the NovaComp IDE, and the
> [Nova Compiler](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-programming-language) extension
> is released from here.

> **Interactive showcase:** [`docs/showcase/index.html`](docs/showcase/index.html) is a single-file page with a
> live compiler walkthrough, a clickable architecture map and the benchmark charts. Open it in a browser, or
> serve it with GitHub Pages (Settings → Pages → `main` / `docs`) at `https://parhitmtech.github.io/Nova/showcase/`.

```python
orbit novatorch.nn

def scale(x, k):                  # no types written: compiled once per argument-type combination
    return x * k

ignite:                           # the entry point
    Linear layer = Linear(2, 3)
    Tensor h = relu(layer.forward(randn(4, 2)))
    print(h.rows)                 # 4

    Tensor W = randn(3, 2)
    requires_grad(W)
    Tensor loss = mse_loss(ones(4, 3) @ W, zeros(4, 2))
    backward(loss)                # reverse-mode autograd
    print(tensor_grad(W).rows)    # 3

    print(scale(1.5, 2.0))        # 3.000000
```

## 📦 Install

Nova comes as a VS Code extension, **Nova Compiler**, with the compiler, its language server and the standard
library inside: nothing else to install, on Linux (x64) and Windows (x64).

- In VS Code: Extensions (**Ctrl+Shift+X**) → search **Nova Compiler** → **Install**
- From a terminal: `code --install-extension parhitmathur.nova-programming-language --pre-release`
- [VS Code Marketplace](https://marketplace.visualstudio.com/items?itemName=parhitmathur.nova-programming-language) ·
  [Open VSX](https://open-vsx.org/extension/parhitmathur/nova-programming-language) (VSCodium, Cursor and others)

You get errors as you type (each with a code that links to its explanation), quick fixes, hover, go to definition,
completion, Run File (**Ctrl+F5**), a step debugger (**F5**: breakpoints, stepping, the call stack and every
variable) and a REPL. **[Getting started](docs/GETTING_STARTED.md)** goes from installing to a first program, its
errors, debugging it and the REPL in five minutes. To build everything from source instead, see the
[Quick start](#-quick-start).

## 💡 Why Nova

Python is the language of machine learning, but it's dynamically typed and slow, so the heavy lifting
happens in C++/CUDA libraries the language can't see into. Nova makes tensors a built-in type that the compiler
understands, which leaves room for what a library can't do: type-check tensor code before it runs, fuse
and compile tensor ops, and run the same program on a laptop or a GPU cluster.

<table>
<tr>
<td width="33%" valign="top">

**🧮 Tensors in the language**<br>
1–6-dimensional tensors with `+ - * / @`, indexing, slicing and broadcasting, checked by the compiler
before the program runs.

</td>
<td width="33%" valign="top">

**🔁 Autograd built in**<br>
`requires_grad`, `backward` and `tensor_grad`, with `novatorch.nn` / `optim` / `data` in the
standard library.

</td>
<td width="33%" valign="top">

**☁️ One path to the GPU**<br>
Write in the browser, run in a sandbox, train on ASU's SOL A100s with `sol.finetune(...)`.

</td>
</tr>
</table>

## 🧰 What's in the box

| Part | What it does |
|---|---|
| **Language** | Indentation-based syntax; static types (`int`, `float`, `double`, `bool`, `string`, `Tensor`); functions with several return values; generic functions and classes; structs, classes and inheritance; `vector<T>` and `map<K, V>`; modules via `orbit` |
| **Tensors and ML** | 1–6-dimensional tensors with `+ - * / @`, indexing and slicing, activations, losses, reverse-mode autograd, and `novatorch.nn` / `optim` / `data` in the standard library |
| **Compiler** | C++17; a lexer, a flat parse tree, a check pass for names and types, and lowering to an IR; optional optimizations (constant folding, copy propagation, dead-code elimination, loop-invariant code motion, inlining); a compiler pass that frees each tensor after its last use; an interpreter, and CUDA source output |
| **GPU kernels** | Matmul and batched matmul in CUDA, by hand in four steps up to `cp.async` double buffering (82% of cuBLAS on an A100), and the same in Triton (95% of cuBLAS in FP32, up to 100% with tensor cores), with Triton's IR traced stage by stage: [compiler/kernels](compiler/kernels/) |
| **IDE** | React + Monaco editor, file workspace, terminal, REPL, step debugger, sharing, and NovaBot (Claude via AWS Bedrock), which can read, write and run code |
| **Execution** | Each run gets its own network-less, read-only container with CPU, memory, time and process limits |
| **GPU training** | `sol.finetune(...)` submits HuggingFace training jobs to ASU's SOL cluster over SLURM |

## 🚀 Quick start

You need `make`, a C++17 compiler (g++ or clang++) and Node.js 22.12+.

```bash
git clone https://github.com/parhitmtech/Nova.git && cd Nova
make -C compiler                      # builds compiler/build/nova
make -C compiler test                 # the golden language tests
make -C compiler lsp                  # builds compiler/build/nova-lsp, the language server editors run

export NOVA_HOME=$PWD/compiler        # where `orbit` finds the standard library
compiler/build/nova examples/xor.nova # trains a 2-layer network on XOR
```

<details>
<summary><b>Compiler flags</b></summary>

| Flag | Does |
|---|---|
| `--check` | Check the file without running it: every error, and the warnings |
| `--warnings` | Report warnings when running too |
| `--diagnostics=json` | Errors and warnings as one JSON document, for tools ([format](docs/ERRORS.md#the-json-format)) |
| `--error-limit=N` | Stop after N errors (default 20; 0: no limit) |
| `--color=auto\|always\|never` | Colors in error messages (`auto`: in a terminal, unless `NO_COLOR` is set) |
| `--optimize` | Constant folding, copy propagation, dead-code elimination, LICM, inlining |
| `--dump-tree` | Print the parse tree |
| `--dump-ir` | Print the IR |
| `--debug` | Step debugger |
| `--repl` | Interactive session |
| `--emit-cuda` | Write CUDA source |

</details>

To run the whole IDE locally (backend, frontend, Docker workers), follow [docs/SETUP.md](docs/SETUP.md).

## 🏗️ Architecture

```mermaid
flowchart LR
    browser["🖥️ <b>Browser</b><br/>React 19 · TypeScript<br/>Vite · Monaco"]

    subgraph ec2["AWS EC2"]
        direction TB
        server["<b>Server container</b><br/>Node.js · Express · JWT"]
        workers["<b>Worker containers</b><br/>the Nova compiler, one per job<br/>no network · read-only<br/>CPU / memory / time caps"]
        server -- "docker run" --> workers
    end

    subgraph cloud["AWS services"]
        direction TB
        bedrock["<b>Bedrock</b><br/>Claude, for NovaBot"]
        ddb[("<b>DynamoDB</b><br/>users · files · NovaBot")]
        s3[("<b>S3</b><br/>files")]
    end

    sol["⚡ <b>ASU SOL</b><br/>SLURM → A100 GPU nodes"]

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

The server and worker images are built from the same commit by CI, pushed to GHCR, and run on the EC2 host
with Docker Compose. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the full picture.

<details>
<summary><b>The compiler pipeline</b></summary>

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

Generic functions and classes are checked once per copy; the tensor-free pass frees each tensor after its
last use; pure recursive functions are memoized automatically.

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

## 🛡️ Sandboxed execution

Every run gets its own container, and the deadline is enforced inside it, so a job stops even if the
server dies.

| Limit | Value |
|---|---|
| Network | none (`--network=none`) |
| Filesystem | read-only, all capabilities dropped, `no-new-privileges` |
| CPU / memory / processes | 1 CPU · 256 MB · 32 PIDs |
| Concurrency | 5 batch slots, at most 2 per user (REPL: a separate pool of 2) |

## ⚖️ How Nova compares

| | Nova | Python + PyTorch | JAX | Mojo | Julia |
|---|---|---|---|---|---|
| Typing | Static, checked before running | Dynamic | Dynamic (traced) | Static where declared | Dynamic, inferred |
| Tensors | Built-in type | Library | Library | Library | Library (arrays built in) |
| Autodiff | Built in | Library (autograd) | Library (`grad`) | Library | Library (Zygote, Enzyme) |
| Execution | Interpreter (LLVM and IREE planned) | Interpreter + C++/CUDA kernels | XLA compiler | MLIR → native | LLVM JIT |
| Comes with an IDE, sandbox and GPU cluster | ✅ | ❌ | ❌ | ❌ | ❌ |

Nova's lead is integration: one language, editor, sandbox and GPU path. It's a young, single-backend
language and doesn't compete on ecosystem or raw speed yet. [docs/COMPARISON.md](docs/COMPARISON.md) covers
where it fits and which ideas from these projects it should borrow.

## 📊 Performance

### CPU

<img src="docs/assets/cpu-benchmarks.svg" alt="CPU benchmarks, wall-clock ms: calls (naive fib(30)): Nova 1,004, CPython 134, Node 56, C 17. int_loop: Nova 134 (wrong answer from 32-bit overflow), CPython 486, Node 54, C 17. vector_sum: Nova 93, CPython 192, Node 64, C 17." width="100%">

Like-for-like programs that print the same result in every language; best of 7 runs including process
startup, on an Intel Core Ultra 7 155H (Windows 11). Nova's interpreter is 2–3.5× faster than CPython on
loops and vectors, but about 7.5× slower on function calls. ⚠️ `int_loop` gives the wrong answer because
Nova's `int` is 32-bit and overflows silently.

<details>
<summary><b>The numbers, and how to reproduce them</b></summary>

| Benchmark | Nova | CPython 3.13 | Node 22 | C (gcc -O2) |
|---|---|---|---|---|
| `calls`: naive `fib(30)`, 2.7M calls | 1,004 ms | 134 ms | 56 ms | 17 ms |
| `int_loop`: 3M-iteration arithmetic loop | 134 ms ⚠️ | 486 ms | 54 ms | 17 ms |
| `vector_sum`: fill and sum 1M-element vector | 93 ms | 192 ms | 64 ms | 17 ms |

```bash
python3 compiler/benchmarks/compare/run.py --optimize
```

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the method, caveats such as automatic memoization, and the issues
the benchmarks found.

</details>

### GPU matmul

<img src="docs/assets/gpu-matmul-ladder.svg" alt="Share of cuBLAS on a 4096 cubed matmul on an A100: naive 13%, tiled 27%, blocked 50%, pipelined 82%, Triton FP32 95%." width="100%">

<img src="docs/assets/gpu-matmul-cases.svg" alt="Share of cuBLAS across five matmul sizes for the pipelined CUDA kernel, Triton FP32 and Triton TF32: 4096 cubed 82, 95, 84; 32 by 512 cubed 79, 99, 89; 64 by 256 cubed batched 77, 112, 98; 1024 cubed 48, 82, 90; 1000 by 999 by 1001 43, 67, 100." width="100%">

<details>
<summary><b>The numbers</b></summary>

On SOL's NVIDIA A100, share of cuBLAS's speed (all results match cuBLAS):

| Case | Best hand-written CUDA kernel | Triton FP32 | Triton TF32 (tensor cores) |
|---|---|---|---|
| 4096 x 4096 x 4096 | 82% | 95% | 84% (111 TFLOP/s) |
| 64 batched 256³ products | 77% | 112% | 98% |
| 1024 x 1024 x 1024 | 48% | 82% | 90% |

The kernels, what limits each step, and how to run them on SOL are in
[compiler/kernels/README.md](compiler/kernels/README.md).

</details>

## 🗺️ Roadmap

```mermaid
flowchart TB
    subgraph done["✅ Done"]
        direction LR
        d1["Syntax redesign,<br/>objects as references"] --> d2["Production front end<br/>lexer · tree · check · lowering"] --> d3["Batched matmul<br/>with broadcasting"] --> A["A · GPU kernels<br/>CUDA by hand, then Triton"] --> B["B · Design record"]
    end
    subgraph now["🚧 Now"]
        direction LR
        C["Continued in NovaQuantum:<br/>MLIR · quantum · kernels · LLMs"]
    end
    subgraph next["Next"]
        direction LR
        D["D · Tile-level<br/>kernel language → Triton"] --> E["E · Triton backend for a<br/>simulated accelerator"] --> F["F · Refcounted strings,<br/>weak fields"]
    end
    done --> now --> next

    classDef done fill:#12261f,stroke:#76dac4,color:#e6eaf2
    classDef now fill:#1b2033,stroke:#a5a2ff,color:#e6eaf2
    classDef next fill:#111725,stroke:#34415e,color:#99a6be
    class d1,d2,d3,A,B done
    class C now
    class D,E,F next
    style done fill:#0c101b,stroke:#242e43,color:#76dac4
    style now fill:#0c101b,stroke:#242e43,color:#a5a2ff
    style next fill:#0c101b,stroke:#242e43,color:#99a6be
```

**Done:** the syntax redesign and objects as references, with reference counting; a production front end (a
new lexer, a flat parse tree, a separate check pass, and lowering to the IR); batched matmul with NumPy-style
broadcasting, forward and backward; GPU matmul kernels in CUDA and Triton, measured on A100s; and a
[design record](docs/DESIGN.md) of the decisions so far.

**Since then, in [NovaQuantum](https://github.com/parhitmtech/NovaQuantum):**
- **C:** Nova IR as an MLIR dialect in SSA form, compiled through LLVM to native code, every compiled program checked
  against the interpreter;
- **Q:** quantum circuits compiled for a neutral-atom machine, with a machine description, zones, fidelity budgets and
  gradients;
- **M:** peak memory and `@memory` budgets at compile time, autodiff in the compiler, recomputation and
  micro-batching;
- **D1–D2:** `@kernel` functions lowered to Triton IR; the matmul written in Nova, software-pipelined and on tensor
  cores;
- **NovaLM and NovaDB:** language models (a paged KV cache) and vector search for Nova.

**Next, there:** FlashAttention's forward pass and paged decode attention written in Nova, NovaLM on the GPU, then a
Triton backend for a simulated AI accelerator. The full plan is in NovaQuantum's
[docs/ROADMAP.md](https://github.com/parhitmtech/NovaQuantum/blob/main/docs/ROADMAP.md).

<details>
<summary><b>Known gaps today</b></summary>

- `int` is 32-bit and overflows silently ([BENCHMARKS.md](docs/BENCHMARKS.md#issues-found), issue 2).
- Some of [docs/SYNTAX.md](docs/SYNTAX.md) is still the *target* design. Not yet implemented: `10_000`
  literals, `t.grad`, `\n` / `\t` escapes, and `print(t)` for tensors. Use `tensor_print(t)` for now.

</details>

## 📚 Documentation

| Doc | For |
|---|---|
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Installing the VS Code extension, a first program, its errors, the REPL |
| [docs/SYNTAX.md](docs/SYNTAX.md) | The Nova language |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the IDE, backend, sandbox, NovaBot, SOL and compiler fit together |
| [docs/SETUP.md](docs/SETUP.md) | Running and testing everything locally |
| [docs/DEPLOY.md](docs/DEPLOY.md) | Production deployment on EC2 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What comes next |
| [docs/DESIGN.md](docs/DESIGN.md) | The compiler's design decisions, with the alternatives and trade-offs |
| [compiler/kernels/README.md](compiler/kernels/README.md) | The GPU matmul kernels and their A100 results |
| [compiler/kernels/triton/IR_WALKTHROUGH.md](compiler/kernels/triton/IR_WALKTHROUGH.md) | Triton's compilation of the matmul, stage by stage |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Performance numbers, method, and the issues they found |
| [docs/COMPARISON.md](docs/COMPARISON.md) | Nova next to Python/PyTorch, JAX, Mojo, Julia and others |
| [docs/GRAMMAR.md](docs/GRAMMAR.md) | The complete grammar of Nova, in EBNF: tokens, layout, statements, expressions |
| [docs/ERRORS.md](docs/ERRORS.md) | Every error and warning, by code, with how to fix it |
| [docs/RELEASING.md](docs/RELEASING.md) | Publishing the VS Code extension to the Marketplace and Open VSX |

## 📁 Repository layout

```
compiler/    the Nova language: C++17 compiler, runtime, stdlib, tests, benchmarks, GPU kernels (kernels/)
             and the language server (compiler/lsp/)
server/      Node.js + Express backend: auth, execution, workspace, NovaBot
frontend/    React + Vite IDE
examples/    Nova example programs
docs/        the documents above; docs/assets holds the README's graphics
editors/     the VS Code extension (editors/vscode/nova)
deploy/      Docker Compose and deploy script for the EC2 host
tools/       SOL tunnel scripts, syntax migration scripts, the README graphics generator
```

## 🤝 Contributing

Every pull request runs the 8 required CI checks in [.github/workflows/ci.yml](.github/workflows/ci.yml).
Before you push, run the language tests with and without the optimizer:

```bash
make -C compiler test
NOVA_TEST_ARGS=--optimize make -C compiler test
```

A language change ships with a golden test in `compiler/tests/` (`name.nova` plus `name.expected`, or
`name.error` for a compile error) and an update to [docs/SYNTAX.md](docs/SYNTAX.md).

When benchmark numbers change, update them in `tools/readme/make_assets.py` and run
`python3 tools/readme/make_assets.py docs/assets` to redraw the charts.

## 📄 License

Nova is licensed under the [Apache License 2.0](LICENSE). To report a security issue, see
[SECURITY.md](SECURITY.md).
