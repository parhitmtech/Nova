// RUN: not nova-opt %s -split-input-file --nova-data-parallel=ranks=4 2>/dev/null | FileCheck %s
// RUN: not nova-opt %s -split-input-file --nova-data-parallel=ranks=4 2>&1 >/dev/null | FileCheck %s --check-prefix=ERROR
// RUN: not nova-opt %s -split-input-file --nova-data-parallel=ranks=4 --nova-autodiff --nova-grad-buckets=bytes=128 2>&1 | FileCheck %s --check-prefix=BUCKETS
// RUN: not nova-opt %s -split-input-file --nova-data-parallel=ranks=4 --nova-autodiff --nova-grad-buckets 2>&1 | FileCheck %s --check-prefix=ONE

// --nova-data-parallel splits a training step's rows across ranks (docs/DISTRIBUTED.md, P2): rank r takes rows
// 16r to 16r + 16 of the step's 64, the loss (a mean) is scaled by its share, 16/64, and after the backward the
// weights' gradients are summed over the ranks (nova.sync_grads), the loss too, since it is printed. Only rank 0
// prints. --nova-grad-buckets then writes the sum as buckets, each started where its gradients are final.
// CHECK-LABEL: func.func @main
// CHECK-SAME: nova.ranks = 4
// CHECK: %[[X:.*]] = nova.ones
// CHECK: %[[Y:.*]] = nova.zeros
// CHECK: %[[W1:.*]] = nova.ones
// CHECK: %[[W2:.*]] = nova.ones
// CHECK: %[[RANK:.*]] = nova.rank
// CHECK: %[[FROM:.*]] = arith.muli %[[RANK]], %[[SIXTEEN:.*]] : index
// CHECK: %[[TO:.*]] = arith.addi %[[FROM]], %[[SIXTEEN]]
// CHECK-DAG: nova.slice_rows %[[X]], %[[FROM]], %[[TO]]
// CHECK-DAG: nova.slice_rows %[[Y]], %[[FROM]], %[[TO]]
// CHECK: nova.mse_loss
// CHECK: %[[PART:.*]] = nova.scale %{{.*}}, %cst
// CHECK-NEXT: nova.backward %[[PART]]
// CHECK-NEXT: nova.sync_grads %[[W1]], %[[W2]]
// CHECK-NEXT: nova.all_reduce %[[PART]]
// CHECK: nova.get %[[PART]]
// CHECK: scf.if
// CHECK-NEXT: nova.print

// The last layer's gradient (w2, 128 bytes) is final first: its bucket starts at once, while the backward pass goes on
// to w1's; w1's (1 KiB) is summed at the end, and the program waits for both where nova.sync_grads was.
// BUCKETS: remark: gradient bucket 0: 1 tensor, 128 bytes, summed over the ranks from here, while the backward pass goes on
// BUCKETS: remark: gradient bucket 1: 1 tensor, 1024 bytes (1.0 KiB), summed over the ranks after the backward pass
// BUCKETS-LABEL: func.func @main
// BUCKETS: nova.accumulate_grad %[[W2:[^,]*]],
// BUCKETS-NEXT: nova.grads_all_reduce %[[W2]] {bucket = 0 : i64}
// BUCKETS: nova.matmul_grad_rhs
// BUCKETS: nova.accumulate_grad %[[W1:[^,]*]],
// BUCKETS-NEXT: nova.grads_all_reduce %[[W1]] {bucket = 1 : i64}
// BUCKETS-NEXT: nova.grads_wait %[[W1]], %[[W2]]
// BUCKETS-NEXT: nova.all_reduce

// With the default bucket (25 MiB), one bucket after the backward pass.
// ONE: remark: gradient bucket 0: 2 tensors, 1152 bytes (1.1 KiB), summed over the ranks after the backward pass
// ONE-NOT: remark
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %x = nova.ones %c64, %c8 : !nova.tensor<f64>
    %y = nova.zeros %c64, %c1 : !nova.tensor<f64>
    %w1 = nova.ones %c8, %c16 : !nova.tensor<f64>
    %w2 = nova.ones %c16, %c1 : !nova.tensor<f64>
    nova.requires_grad %w1 : !nova.tensor<f64>
    nova.requires_grad %w2 : !nova.tensor<f64>
    %h = nova.matmul %x, %w1 : !nova.tensor<f64>
    %a = nova.relu %h : !nova.tensor<f64>
    %p = nova.matmul %a, %w2 : !nova.tensor<f64>
    %l = nova.mse_loss %p, %y : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    %v = nova.get %l[%c0, %c0] : !nova.tensor<f64>
    nova.print %v : f64
    return
}

// -----

// A step whose rows mix (the batch's mean row subtracted) cannot be split: an error, never a wrong gradient.
// ERROR: error: this training step cannot be split across ranks
func.func @main() {
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %c100 = arith.constant 100 : index
    %x = nova.ones %c100, %c10 : !nova.tensor<f64>
    %w = nova.ones %c10, %c1 : !nova.tensor<f64>
    nova.requires_grad %w : !nova.tensor<f64>
    %m = nova.sum_rows %x : !nova.tensor<f64>
    %c = nova.sub %x, %m : !nova.tensor<f64>
    %p = nova.matmul %c, %w : !nova.tensor<f64>
    %l = nova.sum_rows %p : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    return
}

// -----

// Nor can rows that do not split evenly over the ranks.
// ERROR: error: the batch's 10 rows do not split evenly over 4 ranks
func.func @main() {
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c10 = arith.constant 10 : index
    %x = nova.ones %c10, %c3 : !nova.tensor<f64>
    %w = nova.ones %c3, %c1 : !nova.tensor<f64>
    nova.requires_grad %w : !nova.tensor<f64>
    %p = nova.matmul %x, %w : !nova.tensor<f64>
    %l = nova.sum_rows %p : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    return
}
