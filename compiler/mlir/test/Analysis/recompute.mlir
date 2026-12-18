// RUN: nova-opt %s -split-input-file --nova-free-tensors --nova-recompute=budget=1600 2>/dev/null | FileCheck %s
// RUN: nova-opt %s -split-input-file --nova-free-tensors --nova-recompute=budget=1600 -o /dev/null 2>&1 | FileCheck %s --check-prefix=REMARK

// --nova-recompute makes a program fit its budget where it can: a tensor held across a point over the budget, and not
// used there, is made again where it is next used, or its op moves down to its first use. Every tensor here is 10 x 10,
// 800 bytes, and the budget holds two.

// REMARK: remark: the tensor of line {{[0-9]+}}, 800 bytes, is made here, where it is first used, so it is not held at line {{[0-9]+}}
// REMARK: remark: the tensor of line {{[0-9]+}}, 800 bytes, is made again here, so it is not held at line {{[0-9]+}}
// REMARK-NOT: remark

// Made only to be used after the peak: the op moves down, and costs nothing.
// CHECK-LABEL: func.func @main
// CHECK: nova.mul
// CHECK: %[[LATE:.*]] = nova.ones
// CHECK-NEXT: nova.get %[[LATE]]
func.func @main() {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %a = nova.ones %c10, %c10 : !nova.tensor<f64>
    %late = nova.ones %c10, %c10 : !nova.tensor<f64>
    %sq = nova.mul %a, %a : !nova.tensor<f64>
    %x = nova.get %sq[%c0, %c0] : !nova.tensor<f64>
    nova.print %x : f64
    %y = nova.get %late[%c0, %c0] : !nova.tensor<f64>
    nova.print %y : f64
    return
}

// -----

// Used before and after the peak: released after its first use, and made again from %a, still held, before the second.
// CHECK-LABEL: func.func @main
// CHECK: %[[A:.*]] = nova.ones
// CHECK: %[[S:.*]] = nova.scale %[[A]]
// CHECK: nova.get %[[S]]
// CHECK-NEXT: nova.release %[[S]]
// CHECK: %[[AGAIN:.*]] = nova.scale %[[A]]
// CHECK-NEXT: nova.add %[[AGAIN]], %[[A]]
// CHECK: nova.release %[[AGAIN]]
func.func @main() {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %two = arith.constant 2.0 : f64
    %a = nova.ones %c10, %c10 : !nova.tensor<f64>
    %s = nova.scale %a, %two : !nova.tensor<f64>
    %x = nova.get %s[%c0, %c0] : !nova.tensor<f64>
    nova.print %x : f64
    %t = nova.zeros %c10, %c10 : !nova.tensor<f64>
    %u = nova.add %t, %a : !nova.tensor<f64>
    nova.print %u : !nova.tensor<f64>
    %v = nova.add %s, %a : !nova.tensor<f64>
    nova.print %v : !nova.tensor<f64>
    return
}

// -----

// Not made again: what it was made from is freed before its next use, so keeping it is the only way to have it.
// CHECK-LABEL: func.func @main
// CHECK: nova.scale
// CHECK-NOT: nova.scale
// CHECK: return
func.func @main() {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %two = arith.constant 2.0 : f64
    %a = nova.ones %c10, %c10 : !nova.tensor<f64>
    %s = nova.scale %a, %two : !nova.tensor<f64>
    %x = nova.get %s[%c0, %c0] : !nova.tensor<f64>
    nova.print %x : f64
    %t = nova.add_scalar %a, %two : !nova.tensor<f64>
    %u = nova.mul %t, %t : !nova.tensor<f64>
    nova.print %u : !nova.tensor<f64>
    nova.print %s : !nova.tensor<f64>
    return
}

// -----

// Not made again: it was written to, and a new ones would not have the write.
// CHECK-LABEL: func.func @main
// CHECK: nova.ones
// CHECK-NOT: nova.ones
// CHECK: return
func.func @main() {
    %c0 = arith.constant 0 : index
    %c10 = arith.constant 10 : index
    %two = arith.constant 2.0 : f64
    %w = nova.ones %c10, %c10 : !nova.tensor<f64>
    nova.set %two, %w[%c0, %c0] : !nova.tensor<f64>
    %t = nova.zeros %c10, %c10 : !nova.tensor<f64>
    %u = nova.add %t, %t : !nova.tensor<f64>
    nova.print %u : !nova.tensor<f64>
    nova.print %w : !nova.tensor<f64>
    return
}
