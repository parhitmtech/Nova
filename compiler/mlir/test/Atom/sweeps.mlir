// RUN: nova-opt %s -split-input-file --qnova-to-atom | FileCheck %s
// RUN: nova-opt %s -split-input-file --qnova-to-atom=machine=%S/Inputs/two-columns.json | FileCheck %s --check-prefix=LIMIT

// A layer's moves as sweeps of the tweezers (docs/QUANTUM_MACHINE.md, QM2). The AOD moves rows and columns as wholes:
// two moves share a sweep when their rows keep their order and their columns theirs, and when no atom that stays sits
// where their rows and columns cross. The sweeps run one after another; a sweep of one move is an atom.move.

// A row shifted right (one sweep: each atom into the site the next leaves), and a move that would cross its columns
// (its own sweep, after)
// CHECK-LABEL: func.func @shift
// CHECK-SAME: atom.sweeps = 2 : i64
// CHECK: atom.sweep [0, 0, 1, 0] to [1, 0, 2, 0] at 0 for 25000
// CHECK-NEXT: atom.move [0, 2] to [0, 1] at 25000 for 25000
// LIMIT-LABEL: func.func @shift
// LIMIT-SAME: atom.sweeps = 2 : i64
func.func @shift() attributes {qnova.depth = 1 : i64} {
  %a = qnova.alloc {site = array<i64: 0, 0>}
  %b = qnova.alloc {site = array<i64: 1, 0>}
  %c = qnova.alloc {site = array<i64: 0, 2>}
  %a1 = qnova.move %a to [1, 0] {layer = 0 : i64}
  %b1 = qnova.move %b to [2, 0] {layer = 0 : i64}
  %c1 = qnova.move %c to [0, 1] {layer = 0 : i64}
  qnova.probs %a1, %b1, %c1
  return
}

// -----

// Two moves whose order is kept, (0, 0) -> (0, 1) and (2, 2) -> (2, 3), but whose rows and columns cross at (2, 0),
// where an atom stays: one sweep would pick it up too. Two sweeps.
// CHECK-LABEL: func.func @ghost
// CHECK-SAME: atom.sweeps = 2 : i64
// CHECK: atom.move
// CHECK: atom.move
// CHECK-NOT: atom.sweep
func.func @ghost() attributes {qnova.depth = 1 : i64} {
  %a = qnova.alloc {site = array<i64: 0, 0>}
  %b = qnova.alloc {site = array<i64: 2, 2>}
  %still = qnova.alloc {site = array<i64: 2, 0>}
  %a1 = qnova.move %a to [0, 1] {layer = 0 : i64}
  %b1 = qnova.move %b to [2, 3] {layer = 0 : i64}
  qnova.probs %a1, %b1, %still
  return
}

// -----

// Three atoms in a row moved down together: one sweep, as long as one move. A machine whose AOD selects at most two
// columns needs two.
// CHECK-LABEL: func.func @row
// CHECK-SAME: atom.sweeps = 1 : i64
// CHECK: atom.sweep [0, 0, 2, 0, 4, 0] to [0, 1, 2, 1, 4, 1] at 0 for 25000
// LIMIT-LABEL: func.func @row
// LIMIT-SAME: atom.sweeps = 2 : i64
func.func @row() attributes {qnova.depth = 1 : i64} {
  %a = qnova.alloc {site = array<i64: 0, 0>}
  %b = qnova.alloc {site = array<i64: 2, 0>}
  %c = qnova.alloc {site = array<i64: 4, 0>}
  %a1 = qnova.move %a to [0, 1] {layer = 0 : i64}
  %b1 = qnova.move %b to [2, 1] {layer = 0 : i64}
  %c1 = qnova.move %c to [4, 1] {layer = 0 : i64}
  qnova.probs %a1, %b1, %c1
  return
}
