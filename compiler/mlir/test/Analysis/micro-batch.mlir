// RUN: nova-opt %s -split-input-file --nova-micro-batch=budget=10000 2>/dev/null | FileCheck %s
// RUN: nova-opt %s -split-input-file --nova-micro-batch=budget=10000 -o /dev/null 2>&1 | FileCheck %s --check-prefix=REMARK

// --nova-micro-batch makes a program fit its budget where it can by running a training step on a few of its rows at
// a time: each micro-batch forward and backward, its gradients added to those before. The peak is a formula in the
// micro-batch's rows, b, and b is the largest that fits. Each step here has 100 rows of 10 features (x, 8000 bytes)
// and a target y; a step on all of them needs more than the budget.

// REMARK: remark: backward runs on micro-batches of 9 of the batch's 100 rows, one after another, adding up their gradients, so the program can need 9920 bytes (9.7 KiB)
// REMARK-NOT: remark

// A mean loss, used after backward: a loop over the micro-batches of b rows, then the last, smaller one; each loss is
// weighted by its share of the rows, and the loss printed is their sum.
// CHECK-LABEL: func.func @main
// CHECK: %[[X:.*]] = nova.ones
// CHECK: %[[Y:.*]] = nova.zeros
// CHECK: %[[W:.*]] = nova.ones
// CHECK: %[[TOTAL:.*]] = nova.zeros
// CHECK: scf.for %[[I:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-DAG: nova.slice_rows %[[X]], %[[I]]
// CHECK-DAG: nova.slice_rows %[[Y]], %[[I]]
// CHECK: nova.matmul %{{.*}}, %[[W]]
// CHECK: nova.mse_loss
// CHECK: %[[PART:.*]] = nova.scale
// CHECK-NEXT: nova.backward %[[PART]]
// CHECK: nova.set %{{.*}}, %[[TOTAL]]
// CHECK: }
// CHECK: nova.slice_rows %[[X]]
// CHECK: nova.backward
// CHECK: nova.get %[[TOTAL]]
// CHECK-NOT: nova.backward
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c100 = arith.constant 100 : index
    %x = nova.ones %c100, %c10 : !nova.tensor<f64>
    %y = nova.zeros %c100, %c1 : !nova.tensor<f64>
    %w = nova.ones %c10, %c1 : !nova.tensor<f64>
    nova.requires_grad %w : !nova.tensor<f64>
    %p = nova.matmul %x, %w : !nova.tensor<f64>
    %s = nova.sigmoid %p : !nova.tensor<f64>
    %l = nova.mse_loss %s, %y : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    %v = nova.get %l[%c0, %c0] : !nova.tensor<f64>
    nova.print %v : f64
    return
}

// -----

// Not split: subtracting the batch's mean row mixes the rows, so a micro-batch's gradient is not its share.
// CHECK-LABEL: func.func @main
// CHECK-NOT: scf.for
// CHECK: nova.sum_rows
// CHECK: nova.backward
func.func @main() {
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c100 = arith.constant 100 : index
    %x = nova.ones %c100, %c10 : !nova.tensor<f64>
    %y = nova.zeros %c100, %c1 : !nova.tensor<f64>
    %w = nova.ones %c10, %c1 : !nova.tensor<f64>
    nova.requires_grad %w : !nova.tensor<f64>
    %m = nova.sum_rows %x : !nova.tensor<f64>
    %d = nova.sub %x, %m : !nova.tensor<f64>
    %p = nova.matmul %d, %w : !nova.tensor<f64>
    %s = nova.sigmoid %p : !nova.tensor<f64>
    %l = nova.mse_loss %s, %y : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    return
}

// -----

// Not split: a loss of one number per row is used after backward, and only a mean is rebuilt from the micro-batches.
// CHECK-LABEL: func.func @main
// CHECK-NOT: scf.for
// CHECK: nova.backward
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c100 = arith.constant 100 : index
    %x = nova.ones %c100, %c10 : !nova.tensor<f64>
    %w = nova.ones %c10, %c1 : !nova.tensor<f64>
    nova.requires_grad %w : !nova.tensor<f64>
    %p = nova.matmul %x, %w : !nova.tensor<f64>
    %s = nova.sigmoid %p : !nova.tensor<f64>
    %l = nova.mul %s, %s : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    %v = nova.get %l[%c0, %c0] : !nova.tensor<f64>
    nova.print %v : f64
    return
}
