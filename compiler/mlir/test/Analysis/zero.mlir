// RUN: not nova-opt %s -split-input-file --nova-data-parallel=ranks=4 --nova-zero=stage=1 --nova-autodiff --nova-grad-buckets 2>/dev/null | FileCheck %s
// RUN: not nova-opt %s -split-input-file --nova-data-parallel=ranks=4 --nova-zero=stage=1 2>&1 >/dev/null | FileCheck %s --check-prefix=ERROR

// --nova-zero (docs/DISTRIBUTED.md, P3): at stage 1, main is marked nova.zero = 1, and after the wait for the
// gradients' buckets (each rank's sum of its shares) and the optimizer's steps on each rank's shares, the weights are
// gathered to every rank.
// CHECK-LABEL: func.func @main
// CHECK-SAME: nova.zero = 1
// CHECK: nova.grads_wait %[[W1:[^,]*]], %[[W2:[^ ]*]] :
// CHECK: nova.adam_step %[[W1]]
// CHECK-NEXT: nova.adam_step %[[W2]]
// CHECK-NEXT: nova.params_all_gather %[[W1]], %[[W2]]
func.func @main() {
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %lr = arith.constant 0.01 : f64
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
    nova.adam_step %w1, %lr : !nova.tensor<f64>
    nova.adam_step %w2, %lr : !nova.tensor<f64>
    return
}

// -----

// Not shardable: a weight's gradient is read, and each rank holds only a share of it.
// ERROR: error: ZeRO cannot shard this program's training: it reads a weight's gradient (tensor_grad or zero_grad)
func.func @main() {
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %lr = arith.constant 0.01 : f64
    %x = nova.ones %c64, %c8 : !nova.tensor<f64>
    %w = nova.ones %c8, %c1 : !nova.tensor<f64>
    nova.requires_grad %w : !nova.tensor<f64>
    %p = nova.matmul %x, %w : !nova.tensor<f64>
    %l = nova.sum_rows %p : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    %g = nova.grad %w : !nova.tensor<f64>
    nova.adam_step %w, %lr : !nova.tensor<f64>
    return
}

// -----

// Nor when a weight is read between the optimizer's steps: on each rank it is new only in its share until gathered.
// ERROR: error: ZeRO cannot shard this program's training: a weight is read between the optimizer's steps
func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c64 = arith.constant 64 : index
    %lr = arith.constant 0.01 : f64
    %x = nova.ones %c64, %c8 : !nova.tensor<f64>
    %w1 = nova.ones %c8, %c8 : !nova.tensor<f64>
    %w2 = nova.ones %c8, %c1 : !nova.tensor<f64>
    nova.requires_grad %w1 : !nova.tensor<f64>
    nova.requires_grad %w2 : !nova.tensor<f64>
    %h = nova.matmul %x, %w1 : !nova.tensor<f64>
    %p = nova.matmul %h, %w2 : !nova.tensor<f64>
    %l = nova.sum_rows %p : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    nova.adam_step %w1, %lr : !nova.tensor<f64>
    %v = nova.get %w1[%c0, %c0] : !nova.tensor<f64>
    nova.adam_step %w2, %lr : !nova.tensor<f64>
    return
}
