// RUN: nova-opt %s --split-input-file --qnova-qubit-limit=limit=3 -verify-diagnostics

// The runtime keeps every qubit, so a loop's are counted once per iteration: 2 iterations of 2 are 4, over 3
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    // expected-error @+1 {{the program can use 4 qubits, more than the simulator holds (3, a state of 128 bytes): their state would be 256 bytes}}
    scf.for %i = %c0 to %c2 step %c1 {
        %a = qnova.alloc
        %b = qnova.alloc
        qnova.probs %a, %b
    }
    return
}

// -----

// An if uses the most either branch does: 3, within the limit
func.func @main(%c: i1) {
    %a = qnova.alloc
    scf.if %c {
        %b = qnova.alloc
        %d = qnova.alloc
        qnova.probs %a, %b, %d
    } else {
        %b = qnova.alloc
        qnova.probs %a, %b
    }
    return
}

// -----

// A function's qubits count at each call: the error is at the alloc that is the fourth
func.func @pair() {
    %a = qnova.alloc
    // expected-error @+1 {{the program can use 4 qubits}}
    %b = qnova.alloc
    qnova.probs %a, %b
    return
}
func.func @main() {
    func.call @pair() : () -> ()
    func.call @pair() : () -> ()
    return
}

// -----

// Recursion cannot be counted: no error, and the runtime's own check is left to stop it
func.func @main() {
    %a = qnova.alloc
    qnova.probs %a
    func.call @main() : () -> ()
    return
}
