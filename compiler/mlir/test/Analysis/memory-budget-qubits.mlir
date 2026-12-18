// RUN: nova-compile %s --memory-budget=1GiB -o %t.exe 2>&1 | FileCheck %s
//
// A loop that allocates qubits, whose trip count the compiler cannot tell: whether the state fits cannot be told
// either, a warning

// CHECK: warning: cannot tell whether the program fits its budget of 1073741824 bytes (1.0 GiB): the qubits it allocates are not known
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %t = nova.ones %c4, %c4 : !nova.tensor<f64>
    %x = nova.get %t[%c0, %c0] : !nova.tensor<f64>
    nova.print %t : !nova.tensor<f64>
    %i = arith.fptosi %x : f64 to i32
    %n = arith.index_cast %i : i32 to index
    scf.for %k = %c0 to %n step %c1 {
        %q = qnova.alloc
        qnova.probs %q
    }
    return
}
