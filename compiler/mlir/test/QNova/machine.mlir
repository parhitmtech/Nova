// RUN: nova-opt %s --qnova-schedule=machine=%S/Inputs/wide.json | FileCheck %s
// RUN: nova-opt %s --qnova-schedule=machine=%S/Inputs/wide.json --qnova-to-atom=machine=%S/Inputs/wide.json | FileCheck %s --check-prefix=ATOM
// RUN: nova-opt %s --qnova-schedule=width=4 | FileCheck %s --check-prefix=DEFAULT
// RUN: not nova-opt %s --qnova-schedule=machine=%S/Inputs/overlap.json 2>&1 | FileCheck %s --check-prefix=OVERLAP
// RUN: not nova-opt %s --qnova-schedule=machine=%S/Inputs/bad-fidelity.json 2>&1 | FileCheck %s --check-prefix=FIDELITY
// RUN: not nova-opt %s --qnova-schedule=machine=%S/Inputs/missing.json 2>&1 | FileCheck %s --check-prefix=MISSING

// A machine description (docs/QUANTUM_MACHINE.md) changes what the passes do: on a 4-wide grid with an interaction
// radius of 2, the atoms at (0,0) and (2,0) can run a cz where they are, which the default machine (radius 1) moves an
// atom for. Its timings are the instructions' durations.

// CHECK-LABEL: func.func @main()
// CHECK-SAME: qnova.moves = 0 : i64
// DEFAULT-LABEL: func.func @main()
// DEFAULT-SAME: qnova.moves = 1 : i64
func.func @main() {
  // CHECK: qnova.alloc {site = array<i64: 0, 0>}
  // CHECK: qnova.alloc {site = array<i64: 2, 0>}
  %a = qnova.alloc
  %b = qnova.alloc
  %pi = arith.constant 3.141592653589793 : f64
  %a1 = qnova.r %a, %pi, %pi
  // CHECK: qnova.cz %{{.*}}, %{{.*}} {layer = 1 : i64}
  %a2, %b1 = qnova.cz %a1, %b
  qnova.probs %a2, %b1
  return
}

// The machine's times: a Raman rotation by pi is 800 ns, the Rydberg pulse 300 ns, the readout 500 us
// ATOM: atom.raman [0, 0] theta {{.*}} at 0 for 800
// ATOM: atom.rydberg [0, 0, 2, 0] at 800 for 300 {radius = 2 : i64}
// ATOM: atom.readout [0, 0, 2, 0] at 1100 for 500000

// OVERLAP: overlap.json: zones[1] overlaps zone 'storage'
// FIDELITY: bad-fidelity.json: fidelity.cz must be between 0 and 1
// MISSING: cannot read the machine description '{{.*}}missing.json'
