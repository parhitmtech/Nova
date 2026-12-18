// RUN: nova-opt %s --atom-fidelity | FileCheck %s
// RUN: nova-opt %s --atom-fidelity=print --mlir-disable-threading -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRINT
// RUN: not nova-opt %s --atom-fidelity=budget=0.99 --mlir-print-op-on-diagnostic=false -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET
//
// A program's estimated fidelity on the default machine (docs/QUANTUM_MACHINE.md, QM4): a product of each
// instruction's fidelity per atom and each atom's survival over the run, exp(-t / T2). Here one Raman gate (0.9995),
// one cz (0.995), two atoms read (0.99 each) and two atoms for 1.0014 ms against a T2 of 1 s: 0.9728.

// CHECK-LABEL: func.func @bell()
// CHECK-SAME: atom.fidelity = 0.97276170
// PRINT: atom-fidelity @bell: 0.9728 (2 atoms measured at 0.99 each: x0.9801, 1 cz at 0.995 each: x0.9950, 2 atoms for 1 ms against a T2 of 1 s: x0.9980, 1 one-qubit gate at 0.9995 each: x0.9995)
// BUDGET: error: 'bell' has an estimated fidelity of 0.9728 on the machine 'default', under its budget of 0.99
// BUDGET: note: 2 atoms measured at 0.99 each: x0.9801
// BUDGET: note: 1 cz at 0.995 each: x0.9950
// BUDGET: note: 2 atoms for 1 ms against a T2 of 1 s: x0.9980
// BUDGET: note: 1 one-qubit gate at 0.9995 each: x0.9995
func.func @bell() {
  atom.load [0, 0]
  atom.load [1, 0]
  atom.raman [0, 0] theta 1.5707963267948966 phi 0.0 at 0 for 1000
  atom.rydberg [0, 0, 1, 0] at 1000 for 400
  atom.readout [0, 0, 1, 0] at 1400 for 1000000
  return
}

// A function's own budget, @fidelity(0.95) in Nova, wins over --budget: this one is met
// CHECK-LABEL: func.func @own()
// CHECK-SAME: atom.fidelity = 0.97276170
// BUDGET-NOT: 'own'
func.func @own() attributes {nova.fidelity = 0.95 : f64} {
  atom.load [0, 0]
  atom.load [1, 0]
  atom.raman [0, 0] theta 1.5707963267948966 phi 0.0 at 0 for 1000
  atom.rydberg [0, 0, 1, 0] at 1000 for 400
  atom.readout [0, 0, 1, 0] at 1400 for 1000000
  return
}
