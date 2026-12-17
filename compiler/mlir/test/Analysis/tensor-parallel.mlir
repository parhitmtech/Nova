// RUN: nova-opt %s -split-input-file --nova-tensor-parallel=ranks=4 2>&1 | FileCheck %s
// RUN: nova-opt %s -split-input-file --nova-tensor-parallel=ranks=4 --nova-autodiff 2>/dev/null | FileCheck %s --check-prefix=GRAD
// RUN: nova-opt %s -split-input-file --nova-tensor-parallel=ranks=4 2>&1 | FileCheck %s --check-prefix=AUTO

// --nova-tensor-parallel (docs/DISTRIBUTED.md, P4): w1's columns are split (shard_hint, dim 1), so x @ w1 is split
// along its columns too, and so is relu of it. For w2, not split, the pass weighs splitting it along its rows (the
// ranks' products are then partial: an all-reduce of the 64 x 1 product, 512 bytes) against gathering the left side
// (16 KiB), and splits it: Megatron-LM's column-then-row split. The partial product is summed once, before the first
// op that needs it whole (sigmoid); reading w2 after needs it whole, so it is gathered there.
// CHECK: remark: the weight of line {{[0-9]+}} is split along its rows, to match the left side, split along its columns: the ranks sum this product (an all-reduce of 512 bytes) instead of gathering the left side (16384 bytes (16.0 KiB))
// (the second function's remark, printed before both functions:)
// CHECK: remark: the left side, split along its columns, is gathered (16384 bytes (16.0 KiB)) rather than the weight of line {{[0-9]+}} split along its rows: the ranks would sum this product, an all-reduce of 32768 bytes (32.0 KiB)
// CHECK-LABEL: func.func @main
// CHECK-SAME: nova.ranks = 4
// CHECK: %[[W1:.*]] = nova.tp_slice %{{.*}} {dim = 1 : i64}
// CHECK-NEXT: nova.requires_grad %[[W1]]
// CHECK-NEXT: %[[W2:.*]] = nova.tp_slice %{{.*}} {dim = 0 : i64}
// CHECK-NEXT: nova.requires_grad %[[W2]]
// CHECK-NEXT: %[[H:.*]] = nova.matmul %{{.*}}, %[[W1]]
// CHECK-NEXT: %[[A:.*]] = nova.relu %[[H]]
// CHECK-NEXT: %[[P:.*]] = nova.matmul %[[A]], %[[W2]]
// CHECK-NEXT: %[[S:.*]] = nova.tp_all_reduce %[[P]]
// CHECK-NEXT: nova.sigmoid %[[S]]
// CHECK: nova.backward
// CHECK: %[[G:.*]] = nova.tp_all_gather %[[W2]] {dim = 0 : i64}
// CHECK-NEXT: nova.get %[[G]]

// After autodiff each rank's weight gradients are those of its blocks, with no collective: the all-reduce's gradient
// is its result's, whole on every rank.
// GRAD-LABEL: func.func @main
// GRAD: nova.tp_all_reduce
// GRAD-NOT: nova.tp_
// GRAD: nova.accumulate_grad
// GRAD-NOT: nova.tp_
// GRAD: nova.accumulate_grad
// GRAD: nova.tp_all_gather

func.func @main() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %x = nova.ones %c64, %c16 : !nova.tensor<f64>
    %y = nova.zeros %c64, %c1 : !nova.tensor<f64>
    %w1 = nova.ones %c16, %c32 : !nova.tensor<f64>
    %w2 = nova.ones %c32, %c1 : !nova.tensor<f64>
    %s1 = nova.shard_hint %w1 {dim = 1 : i64} : !nova.tensor<f64>
    nova.requires_grad %s1 : !nova.tensor<f64>
    nova.requires_grad %w2 : !nova.tensor<f64>
    %h = nova.matmul %x, %s1 : !nova.tensor<f64>
    %a = nova.relu %h : !nova.tensor<f64>
    %p = nova.matmul %a, %w2 : !nova.tensor<f64>
    %o = nova.sigmoid %p : !nova.tensor<f64>
    %l = nova.mse_loss %o, %y : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    %v = nova.get %w2[%c0, %c0] : !nova.tensor<f64>
    nova.print %v : f64
    return
}

// -----

// With a wide w2 (32 x 64) the product is 32 KiB, and gathering the 16 KiB left side costs less than summing it: the
// pass gathers. In the backward pass the gather's gradient is this rank's block of its result's, a slice: no
// communication either.
// CHECK-LABEL: func.func @main
// CHECK: %[[A2:.*]] = nova.relu
// CHECK-NEXT: %[[G2:.*]] = nova.tp_all_gather %[[A2]] {dim = 1 : i64}
// CHECK-NEXT: nova.matmul %[[G2]], %{{.*}}
// GRAD-LABEL: func.func @main
// GRAD: nova.tp_all_gather
// GRAD: nova.tp_slice %{{.*}} {dim = 1 : i64}

func.func @main() {
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %x = nova.ones %c64, %c16 : !nova.tensor<f64>
    %w1 = nova.ones %c16, %c32 : !nova.tensor<f64>
    %w2 = nova.ones %c32, %c64 : !nova.tensor<f64>
    %s1 = nova.shard_hint %w1 {dim = 1 : i64} : !nova.tensor<f64>
    nova.requires_grad %s1 : !nova.tensor<f64>
    nova.requires_grad %w2 : !nova.tensor<f64>
    %h = nova.matmul %x, %s1 : !nova.tensor<f64>
    %a = nova.relu %h : !nova.tensor<f64>
    %p = nova.matmul %a, %w2 : !nova.tensor<f64>
    %l = nova.sum_rows %p : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    return
}

// -----

// No shard_hint: the pass tries each weight split along its rows and its columns, and takes w1 along its columns,
// which leaves each rank the least of the weights; the cost model then splits w2 along its rows, as in the first case.
// AUTO: remark: no tensor is named by shard(), so the compiler splits the weight of line {{[0-9]+}} along its columns
// AUTO-LABEL: func.func @main
// AUTO: nova.tp_slice %{{.*}} {dim = 1 : i64}
// AUTO: nova.tp_slice %{{.*}} {dim = 0 : i64}
// AUTO: nova.tp_all_reduce
func.func @main() {
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %x = nova.ones %c64, %c16 : !nova.tensor<f64>
    %y = nova.zeros %c64, %c1 : !nova.tensor<f64>
    %w1 = nova.ones %c16, %c32 : !nova.tensor<f64>
    %w2 = nova.ones %c32, %c1 : !nova.tensor<f64>
    nova.requires_grad %w1 : !nova.tensor<f64>
    nova.requires_grad %w2 : !nova.tensor<f64>
    %h = nova.matmul %x, %w1 : !nova.tensor<f64>
    %a = nova.relu %h : !nova.tensor<f64>
    %p = nova.matmul %a, %w2 : !nova.tensor<f64>
    %o = nova.sigmoid %p : !nova.tensor<f64>
    %l = nova.mse_loss %o, %y : !nova.tensor<f64>
    nova.backward %l : !nova.tensor<f64>
    return
}
