# Changelog

All notable changes to the Nova Quantum Compiler extension. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).
Odd minor versions (0.1, 0.3) are pre-releases.

## [0.5.0] (pre-release)

The compilers inside the extension (`nova-compile`, `nova-translate`) gain the quantum machine work and GPU kernels.

### Added

- **Machine descriptions.** `nova-compile --machine=m.json` compiles for a machine described in a JSON file: its grid,
  zones, interaction and blockade radii, AOD limits, timings and error rates
  ([QUANTUM_MACHINE.md](https://github.com/parhitmtech/NovaQuantum/blob/main/docs/QUANTUM_MACHINE.md)).
- **AOD sweeps.** A layer's atom moves run as sweeps of the tweezers, several atoms at once (`atom.sweep` in the
  hardware view).
- **Zones.** On a machine with storage and entangling zones, atoms come to the entangling zone for their gates.
  The one used furthest in the future leaves first.
- **Fidelity budgets.** `@fidelity(0.95)` before a function, or `--fidelity-budget=0.95`, gives an error when the
  circuit's estimated fidelity on the machine is lower, with notes on where the fidelity goes.
- **Gradients.** `qpu.expect(q)` (the expectation of Z) and `qpu.gradient(f(theta))` (exact, by the
  parameter-shift rule), highlighted in Nova files.
- **GPU kernels.** `@kernel` functions compile to Triton IR with `nova-compile --emit=ttir`
  ([KERNELS.md](https://github.com/parhitmtech/NovaQuantum/blob/main/docs/KERNELS.md)).

### Changed

- Compiled hardware programs are shorter in time: moves that can share a sweep do.

## [0.3.1] (pre-release)

### Fixed

- The extension's page said `nova-compile` and `nova-translate` had to be built from source: the extension ships
  them, for Linux and Windows. Its requirements, settings and messages now say so.
- `print` in a program run through `nova-compile` works as Python's: every value, with a space between them, and
  `print()` prints an empty line (it stopped the compiler).

### Added

- [Getting started](https://github.com/parhitmtech/NovaQuantum/blob/main/docs/GETTING_STARTED.md#7-a-first-quantum-program)
  with a first circuit, and a Troubleshooting section, on the extension's page.

## [0.3.0] (pre-release)

### Added

- Each circuit's compiled numbers above it (native gates, depth, atom moves, time on the machine), updated as you
  type, for Nova programs with qubits and OpenQASM circuits.
- Commands: Run on Simulator, Run on Simulator as Written, Compile for Hardware and Run, Show the Compiled Circuit
  (as written, native gates, hardware instructions), Export as OpenQASM.
- OpenQASM 3 highlighting, and its errors as you type, from nova-compile.
- `qubit`, `qpu` and the gates highlighted in Nova files.
- Settings for the paths of nova-compile and nova-translate; Workspace Trust (no program runs in an untrusted
  folder).

### Changed

- Needs VS Code 1.91 or later.

## [0.1.0] (pre-release)

### Added

- `.qasm` files, and files whose first line is `OPENQASM`, are recognized as OpenQASM.
- Language configuration for OpenQASM: `//` and `/* */` comments, bracket matching and auto-closing, and indentation
  inside `{ }`.
- Depends on the Nova Compiler extension, which installs with it.
