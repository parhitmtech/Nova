// RUN: nova-opt %s --qnova-schedule=machine=%S/Inputs/zoned.json | FileCheck %s
// RUN: nova-opt %s --qnova-schedule="machine=%S/Inputs/zoned.json zone-policy=return" | FileCheck %s --check-prefix=RETURN
// RUN: nova-opt %s --qnova-schedule=machine=%S/Inputs/zoned.json --qnova-to-atom=machine=%S/Inputs/zoned.json | FileCheck %s --check-prefix=ATOM
// RUN: not nova-opt %s --qnova-schedule="machine=%S/Inputs/zoned.json zone-policy=lru" 2>&1 | FileCheck %s --check-prefix=POLICY
// RUN: not nova-opt %s --qnova-schedule=width=2 --qnova-to-atom=machine=%S/Inputs/zoned.json 2>&1 | FileCheck %s --check-prefix=OUTSIDE

// A zoned machine (Inputs/zoned.json: storage in rows 0-1, the entangling zone in row 3, slots at x = 0 and 4) as
// register allocation (docs/QUANTUM_MACHINE.md, QM3). Atoms live at home sites in storage; a cz brings both into a
// slot; afterwards the one whose next cz is sooner stays and the other goes home.

// a meets b, c and d in turn: a stays in the slot, its partners come and go: 7 moves; sending both home after each
// cz (the baseline) takes 12.
// CHECK-LABEL: func.func @hub()
// CHECK-SAME: qnova.moves = 7 : i64
// RETURN-LABEL: func.func @hub()
// RETURN-SAME: qnova.moves = 12 : i64
// CHECK: qnova.alloc {site = array<i64: 0, 0>}
// CHECK: qnova.alloc {site = array<i64: 1, 0>}
// CHECK: qnova.move %{{.*}} to [0, 3]
// CHECK: qnova.move %{{.*}} to [1, 3]
// CHECK: qnova.cz
// b goes home; c joins a
// CHECK: qnova.move %{{.*}} to [1, 0]
// CHECK: qnova.move %{{.*}} to [1, 3]
// CHECK: qnova.cz
// The pulse reaches only the zone: every pair is in row 3
// ATOM-LABEL: func.func @hub()
// ATOM: atom.rydberg [0, 3, 1, 3]
// ATOM: atom.rydberg [0, 3, 1, 3]
// ATOM: atom.rydberg [0, 3, 1, 3]
// POLICY: --zone-policy is belady or return, not 'lru'
// A circuit scheduled without the zones pairs atoms the pulse does not reach
// OUTSIDE: error: a cz pairs atoms outside the machine's entangling zone (rows 0 and 0)
func.func @hub() {
  %a = qnova.alloc
  %b = qnova.alloc
  %c = qnova.alloc
  %d = qnova.alloc
  %a1, %b1 = qnova.cz %a, %b
  %a2, %c1 = qnova.cz %a1, %c
  %a3, %d1 = qnova.cz %a2, %d
  qnova.probs %a3, %b1, %c1, %d1
  return
}

// Two slots, three pairs. After cz(a, c) and cz(b, d), a and b are resident. For cz(e, f) both slots are taken:
// b's next cz (the last op) is further away than a's, so b goes home (Belady), and a keeps its slot for cz(a, c).
// CHECK-LABEL: func.func @evict()
// CHECK-SAME: qnova.moves = 16 : i64
// CHECK: qnova.cz
// CHECK: qnova.cz
// b home, to (1, 0); e and f into its slot
// CHECK: qnova.move %{{.*}} to [1, 0]
// CHECK-NEXT: qnova.move %{{.*}} to [4, 3]
// CHECK-NEXT: qnova.move %{{.*}} to [5, 3]
// CHECK: qnova.cz
// CHECK: qnova.move %{{.*}} to [5, 0]
// only c moves for cz(a, c): a is still in the slot
// CHECK-NEXT: %[[C:.*]] = qnova.move %{{.*}} to [1, 3]
// CHECK-NEXT: qnova.cz %{{.*}}, %[[C]]
func.func @evict() {
  %a = qnova.alloc
  %b = qnova.alloc
  %c = qnova.alloc
  %d = qnova.alloc
  %e = qnova.alloc
  %f = qnova.alloc
  %a1, %c1 = qnova.cz %a, %c
  %b1, %d1 = qnova.cz %b, %d
  %e1, %f1 = qnova.cz %e, %f
  %a2, %c2 = qnova.cz %a1, %c1
  %b2, %d2 = qnova.cz %b1, %d1
  qnova.probs %a2, %b2, %c2, %d2, %e1, %f1
  return
}
