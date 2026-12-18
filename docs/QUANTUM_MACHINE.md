# A richer neutral-atom machine: description, sweeps, zones, fidelity, gradients

A design for the quantum phase of the roadmap, after the memory-budgets work (MEMORY_BUDGETS.md) and the LLM
infrastructure (NovaLM, NovaDB). It builds on the pipeline QUANTUM.md describes: `qnova` logical gates, native gates,
`--qnova-schedule` (placement, routing by moves, layers), and `--qnova-to-atom` (timed instructions). Status: QM1 to QM5 built, milestone by milestone below.

## 1. Where the model is simple today

- **Timings are pass options** with illustrative defaults, and there are no error rates at all.
- **Moves are free to overlap.** Every move of a layer starts together, as if the hardware had one tweezer per atom.
  A real machine moves atoms with an acousto-optic deflector (AOD): it selects a set of rows and a set of columns, picks
  up every atom at their crossings, and moves rows and columns as wholes. Two rows cannot cross, nor two columns. So
  the moves of a layer split into *sweeps*, each one legal set of rows and columns, run one after another.
- **No zones.** Recent machines (Bluvstein et al., Nature 2024) keep atoms in a storage zone, bring them to an
  entangling zone for the global Rydberg pulse, and read them out in a third. The pulse reaches only the entangling
  zone, so the blockade rule between pairs applies there only.
- **No notion of how good a circuit is.** Every gate, move and microsecond of waiting loses fidelity; a compiler that
  knows the machine can estimate how much, as it estimates bytes, and refuse a circuit that cannot meet a target.

## 2. Milestones

| | What | Tested by |
|---|---|---|
| **QM1** | A machine description file (JSON): grid, zones, radii, AOD limits, timings, error rates; `--machine=` on the passes, the current numbers as the default | The default machine gives today's programs exactly; FileCheck tests of a zoned machine |
| **QM2** | AOD sweeps: a layer's moves split into legal sweeps (order-preserving rows and columns), as few as a greedy coloring of their conflicts gives; `atom.sweep` instructions, verified legal | A verifier test per AOD rule; the simulator runs swept programs to the logical circuit's probabilities; time against the free-move model |
| **QM3** | Zones as register allocation: entangling-zone slots are registers, the storage zone memory; an atom stays while it is used again soon (liveness), and the one used furthest in the future leaves first (Belady) | Moves and time against moving every atom back after each gate, on the benchmark circuits |
| **QM4** | `@fidelity` budgets: a circuit's estimated fidelity from the machine's error rates (gates, moves, idle time against T2, readout), as a sum of logarithms like bytes; an error with the largest losses noted when it is under budget | Golden diagnostics; the estimate against a noisy simulation |
| **QM5** | Gradients of circuits by the parameter-shift rule, through M2's autodiff; the shifted copies run side by side on the array | Gradients against finite differences; copies per run from the array's size |

## 3. The machine description (QM1)

```json
{
  "name": "example-zoned",
  "grid": {"width": 16, "height": 12},
  "zones": [
    {"name": "storage", "rows": [0, 5]},
    {"name": "entangling", "rows": [7, 9], "rydberg": true},
    {"name": "readout", "rows": [11, 11]}
  ],
  "interaction_radius": 1,
  "blockade_radius": 2,
  "aod": {"max_rows": 16, "max_cols": 16, "move_site_ns": 7300, "pickup_ns": 15000},
  "time_ns": {"raman_pi": 1000, "shift_pi": 500, "rydberg": 400, "measure": 1000000},
  "fidelity": {"one_qubit": 0.9995, "cz": 0.995, "move": 0.999, "measure": 0.99, "t2_s": 1.0}
}
```

(`compiler/mlir/machines/example-zoned.json`. 7.3 us a site is a 4 um spacing at 0.55 um/us.) Every field is
optional; a missing one keeps its default, and a wrong one is an error naming it (`fidelity.cz must be between 0 and
1`, `zones[1] overlaps zone 'storage'`). `--machine=` on `--qnova-schedule`, `--qnova-to-atom` and `nova-compile`
reads one; an option of `--qnova-to-atom` (`raman-pi-ns`, ...) given explicitly still wins over the file.

Distances are in sites, times in nanoseconds. The default machine (no `--machine`) is
today's model exactly: one zone, a grid sized to the circuit, unlimited AOD rows and columns, today's timings. Its
error rates are illustrative, of the orders published for neutral atoms (two-qubit gates at 99.5%: Evered et al.,
Nature 2023), not one machine's numbers; a machine file is where real numbers go.

## 4. AOD sweeps (QM2)

Two moves (x1, y1) → (x2, y2) and (x1', y1') → (x2', y2') can share a sweep when the AOD can make both at once:
their columns keep their order (x1 < x1' exactly when x2 < x2', and x1 = x1' exactly when x2 = x2'), and their rows
likewise. A sweep picks up every atom at the crossing of its rows and columns, so it may also not cross an atom
that is not moving. Moves that cannot share a sweep conflict; a layer's moves are split by a greedy coloring of their
conflict graph (largest degree first), one sweep per color, each as long as its longest move plus the pick-up time.

## 5. Zones as register allocation (QM3)

The entangling zone has few slots and the Rydberg pulse reaches only there: like a register file, with the storage
zone as memory. Before a cz both atoms must be in the entangling zone; after it they may stay or leave. Keeping an
atom that is used again soon saves two moves; the zone fills, and something must leave. The classical answer is
Belady's: evict the atom whose next use is furthest away. The scheduler computes each qubit's next use (the
circuit is SSA, so it is the next op on the qubit's chain) and allocates slots greedily in program order.

As built (`--qnova-schedule` on a machine with a Rydberg zone and a zone it does not reach): each atom has a home
site in storage (the zone named `storage`, row by row). A slot is two neighbouring sites in the entangling zone,
slots farther apart than the blockade radius. Between gates a slot holds at most one atom, its resident: the pulse
is global, so two atoms left side by side would get a cz nobody asked for. A cz's partner joins a resident; if
neither atom is resident, a free slot is taken, or the resident whose next cz is furthest away goes home (Belady).
After the cz the atom used sooner stays and the other goes home. `zone-policy=return` sends both home, the baseline.
`--qnova-to-atom` rejects a cz outside the Rydberg zone.

On `machines/example-zoned.json` (four slots), after `--qnova-decompose`:

| Circuit | Moves, Belady | Moves, return | Time, Belady | Time, return |
|---|---|---|---|---|
| QFT, 8 qubits | 118 | 224 | 8.86 ms | 9.18 ms |
| GHZ, 12 (one control) | 23 | 44 | 2.79 ms | 2.79 ms |
| CX chain, 12 | 23 | 44 | 2.79 ms | 2.48 ms |
| 40 random CX, 10 | 58 | 100 | 4.85 ms | 6.25 ms |

Moves roughly halve, and each move is an error chance (QM4). Time follows less closely: moves run in sweeps, so two
moves in one sweep cost one; and a joiner must wait for the slot site the last partner leaves (the two cannot share a
sweep, their rows cross), where the baseline takes a fresh slot. On the chain that makes Belady slower. A slot with a
site on each side of the resident, the partners alternating, would remove the wait; it is not built. On the default
machine (one zone the pulse reaches everywhere) the same circuits need 7 to 16 moves: zones cost moves, and buy
storage that the pulse and its crosstalk do not reach, which QM4's fidelity estimate will price.

## 6. Fidelity budgets (QM4)

The probability a run has no error is about the product of every operation's fidelity and every qubit's survival
while it waits: F = prod f_op x prod exp(-t_idle / T2). Its logarithm is a sum, exactly as a program's bytes are, so
it fits the budget machinery of MEMORY_BUDGETS.md: `@fidelity(0.9)` on a circuit, an error when the estimate is
below it, and notes naming where the fidelity goes (so many cz, so much idle time on which qubits, so many moves).

As built: `--atom-fidelity` estimates each hardware program, from its instructions and the machine's error rates:
one-qubit gates and cz per atom pair, moves per atom carried (a sweep of five atoms is five), readout per atom, and
every atom's survival over the whole run, exp(-atoms x duration / T2) (an atom dephases while gates act on others and
while it is carried, not only in idle gaps). Each function gets `atom.fidelity`. `@fidelity(0.95)` on a def (the
attribute `nova.fidelity`) or `nova-compile --fidelity-budget=0.95` is checked on a copy compiled down to the machine,
whatever the compile is for; under it is an error at the function, one note per kind of instruction, largest loss
first:

```
fidelity.nova:28:5: error: 'ghz' has an estimated fidelity of 0.8918 on the machine 'example-zoned', under its budget of 0.95
note: 6 atoms measured at 0.99 each: x0.9415
note: 5 cz at 0.995 each: x0.9752
note: 11 atoms moved at 0.999 each: x0.9891
note: 6 atoms for 1.7 ms against a T2 of 1 s: x0.9899
note: 16 one-qubit gates at 0.9995 each: x0.9920
```

The same circuit on the default machine is 0.9024 (3 moves, 1.06 ms): the zoned machine's trips to the entangling
zone cost it 1% here. The estimate leaves out what the error rates do not describe (crosstalk, leakage, atoms lost
in transport), so it is an upper bound of the kind a budget wants: a circuit under it will not do better. A budget
on a circuit the scheduler cannot place (control flow, qubits from the caller) is an error, not a pass. Not built:
comparing the estimate with a noisy simulation.

## 7. Gradients (QM5)

For a gate exp(-i theta P / 2) with P a Pauli, the gradient of an expectation is the difference of two runs with
theta shifted by +- pi/2 (the parameter-shift rule): exact, unlike finite differences. Through M2's autodiff, a
circuit's parameters get gradients as tensors do. A neutral-atom array has room for several copies of a small
circuit: the shifted circuits are placed side by side and run in one shot, the array's spare sites used as SIMD
lanes.

As built: `qpu.expect(q)` is the expectation of Z on q, exactly, from the simulator's state, and
`qpu.gradient(energy(theta))` the derivative of a circuit function's double in its first argument:

```
def energy(double theta) -> double:
    qubit q = qpu.alloc()
    qpu.ry(q, theta)
    return qpu.expect(q)

ignite:
    double theta = 0.5
    for (int i = 0; i < 60; i += 1):
        theta = theta - 0.4 * qpu.gradient(energy(theta))
    print(theta)   # 3.141593: the ground state, <Z> = -1
```

`--qnova-parameter-shift` (first in nova-compile) writes each gradient out. The function gets a copy, `f.shift`,
that adds a shift to its gate k's angle and returns, beside its result, that angle's derivative in x. The derivatives
are tangents through + - * / written forward as ops, M2's way of writing derivatives out rather than taping them.
The gradient is then 2K calls of the copy, K the gates whose angles x reaches, summed with the chain rule. Its
generators' eigenvalues make the rule exact for rx, ry, rz and cp. Each run is bracketed by `nova_q_mark` and
`nova_q_rewind`. The function is given numbers only, so its qubits are a product with the rest of the state, and the
runtime traces them out after each run: a gradient uses a circuit's qubits once, not 2K times (the qubit count knows
this: the runs are marked `qnova.rewound`). The test checks a function whose x reaches three gates (2x, x/2 + phi
and -x, through cx and cp) against a central difference: both -1.465764.

**Prefix states, cached** (as a KV cache keeps a shared prompt). Every gate before gate k is the same in every run
k' >= k, so the runs need not all start from |0>. When nothing before the last shiftable gate measures, prints,
calls or takes an expectation, `f.shift` gets a `qnova.point j` before each shiftable gate j. It is a barrier with
every live qubit through it, so no rewrite moves a gate, the shifted one above all, across it. The runs are
bracketed by `nova_q_cache_begin`/`_end`, and each by `nova_q_run(k)`. In the runtime, a run keeps the state at
points j <= k (still unshifted there). A later run restores the deepest kept point at or before its own k, skips the
gates before it (allocations still count qubits) and applies only the rest.

The rule for keeping or recomputing: a point is kept when more than one gate was applied since the last one, since
restoring copies the state, about one gate's work. It is kept only within `NOVA_Q_CACHE_BYTES` (1 GiB by default),
two states at a time: the runs come in order of k, so the deepest point is the one the next run wants.

On an 8-qubit, 3-layer ansatz with 24 shiftable gates (`test/Run/gradient-cache.nova`), the gradient's gate
applications fall from 6,446 to 4,330. At 16 qubits (48 gates, 96 runs, one thread) they fall from 26,208 to 16,996,
and the time from 9.5 s to 6.1 s. The gradient is identical, and `NOVA_Q_CACHE=0` turns the cache off. The saving
is at most about half: each run's suffix after its shifted gate is its own and cannot be shared. On a machine a
state cannot be kept (no-cloning), so this is the simulator's saving only, and the runtime's points do nothing on
the GPU.

Errors, never a wrong number: x reaching anything but gate angles (the result itself, a comparison, a loop or an if
whose gates would all shift at once), or a function that does not return one double. Not built: the copies side by
side on the array (the simulator runs them one after another; on hardware, qpu.expect is an error, as the machine
only measures); gradients flowing on into M2's tensor backward pass (the gradient is a double the program uses as it
likes); the GPU runtime's rewind (its runs keep their qubits).

## 8. Prior work

| Work | What | Here |
|---|---|---|
| Bluvstein et al., Nature 2024 | A zoned processor with AOD transport, logical qubits | The zoned model of QM1 and QM3 |
| Evered et al., Nature 2023 | Parallel CZ gates at 99.5% | The order of the default error rates |
| OLSQ-DPQA, Enola, ZAC, Atomique | Compilers for reconfigurable atom arrays: placement, AOD scheduling, zone movement | QM2 and QM3's problem; here inside an MLIR pipeline with Nova's budgets |
| Belady (1966) | Optimal replacement: evict what is used furthest in the future | QM3's eviction |
| Mitarai et al. 2018; Schuld et al. 2019 | The parameter-shift rule | QM5 |

What is Nova's own: one framework of budgets (bytes, then fidelity) and one autodiff across tensors and circuits,
from the language down to timed hardware instructions.
