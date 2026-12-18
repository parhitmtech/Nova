// RUN: not nova-opt %s --nova-function-budgets -o /dev/null 2>&1 | FileCheck %s
//
// A function's own budget (@memory(80 GiB) in Nova): what it makes while it runs, its tensor arguments being its
// caller's. It is checked at each call from main, in that call's sizes, and on its own if main never calls it.

// Two calls fit: two tensors of 8*m^2 bytes, 144 bytes at m = 3, the budget exactly
// CHECK-NOT: 'fits'
func.func @fits(%t: !nova.tensor<f64>, %m: index) -> !nova.tensor<f64> attributes {nova.memory = 144 : i64} {
    %a = nova.zeros %m, %m : !nova.tensor<f64>
    %b = nova.add %a, %t : !nova.tensor<f64>
    return %b : !nova.tensor<f64>
}

// The first call fits (64 bytes) and the second does not
// CHECK: function-budgets.mlir:[[@LINE+5]]:{{.*}}: error: 'over' can need 144 bytes here, over its budget of 100 bytes
// CHECK: function-budgets.mlir:[[@LINE+41]]:{{.*}}: note: in this call of 'over'
// CHECK: note: 72 bytes of it is this tensor
func.func @over(%t: !nova.tensor<f64>, %m: index) -> !nova.tensor<f64> attributes {nova.memory = 100 : i64} {
    %a = nova.zeros %m, %m : !nova.tensor<f64>
    %b = nova.add %a, %t : !nova.tensor<f64>
    return %b : !nova.tensor<f64>
}

// A size main knows only when it runs
// CHECK: function-budgets.mlir:[[@LINE+36]]:{{.*}}: warning: cannot tell whether 'unknown' fits its budget of 1024 bytes (1.0 KiB) in this call: the memory needed depends on sizes known only when it runs
func.func @unknown(%m: index) attributes {nova.memory = 1024 : i64} {
    %a = nova.zeros %m, %m : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    return
}

// main never calls these: each is checked on its own
// CHECK: function-budgets.mlir:[[@LINE+4]]:{{.*}}: error: 'alone' can need 32 bytes here, over its budget of 8 bytes
// CHECK-NOT: in this call
func.func @alone() attributes {nova.memory = 8 : i64} {
    %c2 = arith.constant 2 : index
    %a = nova.zeros %c2, %c2 : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    return
}
// CHECK: function-budgets.mlir:[[@LINE+2]]:{{.*}}: warning: cannot tell whether 'symbolic' fits its budget of 8 bytes: the memory needed depends on sizes known only when it runs
func.func @symbolic(%m: index) attributes {nova.memory = 8 : i64} {
    %a = nova.zeros %m, %m : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    return
}

func.func @main() {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %s = nova.zeros %c2, %c2 : !nova.tensor<f64>
    %t = nova.zeros %c3, %c3 : !nova.tensor<f64>
    %f1 = func.call @fits(%s, %c2) : (!nova.tensor<f64>, index) -> !nova.tensor<f64>
    %f2 = func.call @fits(%t, %c3) : (!nova.tensor<f64>, index) -> !nova.tensor<f64>
    %o1 = func.call @over(%s, %c2) : (!nova.tensor<f64>, index) -> !nova.tensor<f64>
    %o2 = func.call @over(%t, %c3) : (!nova.tensor<f64>, index) -> !nova.tensor<f64>
    %x = nova.get %t[%c0, %c0] : !nova.tensor<f64>
    %i = arith.fptosi %x : f64 to i32
    %n = arith.index_cast %i : i32 to index
    func.call @unknown(%n) : (index) -> ()
    nova.print %f1 : !nova.tensor<f64>
    nova.print %f2 : !nova.tensor<f64>
    nova.print %o1 : !nova.tensor<f64>
    nova.print %o2 : !nova.tensor<f64>
    return
}
