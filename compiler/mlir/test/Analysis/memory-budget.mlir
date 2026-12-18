// RUN: nova-compile %s --memory-report --memory-budget=1GiB -o %t.exe 2>&1 | FileCheck %s
// RUN: not nova-compile %s --memory-budget=8 -o %t.exe 2>&1 | FileCheck %s --check-prefix=OVER

// A size known only when the program runs is a warning, not an error, unless a size that is known is already over. A
// function with no body is not reported.

// CHECK-NOT: @outside
// CHECK: warning: cannot tell whether the program fits its budget of 1073741824 bytes (1.0 GiB)
// OVER: error: the program can need 72 bytes here, over its budget of 8 bytes
func.func private @outside(index)

func.func @main() {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %a = nova.zeros %c3, %c3 : !nova.tensor<f64>
    %x = nova.get %a[%c0, %c0] : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    %i = arith.fptosi %x : f64 to i32
    %n = arith.index_cast %i : i32 to index
    %b = nova.zeros %n, %n : !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return
}
