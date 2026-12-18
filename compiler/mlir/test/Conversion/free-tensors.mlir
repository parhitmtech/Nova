// RUN: nova-opt %s --nova-free-tensors | FileCheck %s
// RUN: nova-opt %s --nova-free-tensors --nova-free-tensors | FileCheck %s

// --nova-free-tensors releases each tensor after its last use, and retains it where it is handed over but used again

// CHECK-LABEL: func.func @chain
func.func @chain(%n: index, %k: f64) {
    // CHECK: %[[A:.*]] = nova.zeros
    // CHECK-NEXT: %[[B:.*]] = nova.scale %[[A]]
    // CHECK-NEXT: nova.release %[[A]]
    // CHECK-NEXT: nova.print %[[B]]
    // CHECK-NEXT: nova.release %[[B]]
    // CHECK-NEXT: return
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %b = nova.scale %a, %k : !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return
}

// w = w + g in a loop: each iteration releases the old w. The first w goes to the loop, and the last one is returned, so
// neither is counted at all.
// CHECK-LABEL: func.func @train
func.func @train(%g: !nova.tensor<f64>, %n: index) -> !nova.tensor<f64> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    // CHECK: %[[W:.*]] = nova.zeros
    // CHECK-NEXT: scf.for {{.*}} iter_args(%[[OLD:.*]] = %[[W]])
    // CHECK-NEXT: %[[NEW:.*]] = nova.add %[[OLD]]
    // CHECK-NEXT: nova.release %[[OLD]]
    // CHECK-NEXT: scf.yield %[[NEW]]
    // CHECK-NEXT: }
    // CHECK-NEXT: return
    %w = nova.zeros %n, %n : !nova.tensor<f64>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%old = %w) -> (!nova.tensor<f64>) {
        %new = nova.add %old, %g : !nova.tensor<f64>
        scf.yield %new : !nova.tensor<f64>
    }
    return %r : !nova.tensor<f64>
}

// An argument is the caller's, so returning it needs one more reference. The caller releases what it gets back, and its
// own tensor after the call.
// CHECK-LABEL: func.func @same
// CHECK-NEXT: nova.retain %arg0
// CHECK-NEXT: return %arg0
func.func @same(%t: !nova.tensor<f64>) -> !nova.tensor<f64> {
    return %t : !nova.tensor<f64>
}

// CHECK-LABEL: func.func @caller
func.func @caller(%n: index) {
    // CHECK: %[[A:.*]] = nova.zeros
    // CHECK-NEXT: %[[B:.*]] = call @same(%[[A]])
    // CHECK-NEXT: nova.release %[[A]]
    // CHECK-NEXT: nova.print %[[B]]
    // CHECK-NEXT: nova.release %[[B]]
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %b = func.call @same(%a) : (!nova.tensor<f64>) -> !nova.tensor<f64>
    nova.print %b : !nova.tensor<f64>
    return
}

// A select's result is one of its operands again: retained before they are released
// CHECK-LABEL: func.func @either
func.func @either(%n: index, %c: i1) {
    // CHECK: %[[S:.*]] = arith.select
    // CHECK-NEXT: nova.retain %[[S]]
    // CHECK-NEXT: nova.release
    // CHECK-NEXT: nova.release
    // CHECK-NEXT: nova.print %[[S]]
    // CHECK-NEXT: nova.release %[[S]]
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    %b = nova.ones %n, %n : !nova.tensor<f64>
    %s = arith.select %c, %a, %b : !nova.tensor<f64>
    nova.print %s : !nova.tensor<f64>
    return
}

// Several blocks: not covered, so nothing is released
// CHECK-LABEL: func.func @blocks
// CHECK-NOT: nova.release
func.func @blocks(%n: index) {
    %a = nova.zeros %n, %n : !nova.tensor<f64>
    nova.print %a : !nova.tensor<f64>
    return
^other:
    return
}
