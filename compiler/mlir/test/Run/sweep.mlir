// RUN: nova-compile %s --run | FileCheck %s
//
// A sweep of the tweezers on the simulator (docs/QUANTUM_MACHINE.md, QM2): a row shifted one site right, each atom
// into the site the next one leaves. Every atom is picked up before any is set down, so the sweep is legal; as two
// moves one after another, the first would land on the second atom. Atom a, flipped to |1> first, ends at (1, 0).

// CHECK: |10>: 1.0000
func.func @main() {
  atom.load [0, 0]
  atom.load [1, 0]
  atom.raman [0, 0] theta 3.141592653589793 phi 0.0 at 0 for 1000
  atom.sweep [0, 0, 1, 0] to [1, 0, 2, 0] at 1000 for 25000
  atom.readout [1, 0, 2, 0] at 26000 for 1000000
  return
}
