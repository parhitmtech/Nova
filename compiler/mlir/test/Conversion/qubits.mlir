// RUN: nova-opt %s --split-input-file --convert-nova-to-runtime | FileCheck %s
//
// When the qubits main allocates are known exactly, main starts by reserving them, so the runtime allocates the state
// once instead of growing it a qubit at a time: here 1 + 2 * 2, with a loop of 2 and a function called in it.

// CHECK: func.func private @nova_q_reserve(i32)
// CHECK-LABEL: func.func @main()
// CHECK-NEXT: %[[N:.*]] = arith.constant 5 : i32
// CHECK-NEXT: call @nova_q_reserve(%[[N]]) : (i32) -> ()
func.func @pair() {
    %a = qnova.alloc
    %b = qnova.alloc
    qnova.probs %a, %b
    return
}
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %q = qnova.alloc
    qnova.probs %q
    scf.for %i = %c0 to %c2 step %c1 {
        func.call @pair() : () -> ()
    }
    return
}

// -----

// An if whose branches allocate different numbers: the count is only the most, so nothing is reserved, which could
// need more memory than the branch that runs
// CHECK-LABEL: func.func @main(
// CHECK-NOT: nova_q_reserve
func.func @main(%c: i1) {
    %a = qnova.alloc
    scf.if %c {
        %b = qnova.alloc
        qnova.probs %a, %b
    }
    return
}
